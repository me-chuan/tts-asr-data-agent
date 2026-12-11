"""Quota-driven delivery. SQLite, not the latest batch summary, owns slot state."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from .audio import file_hash
from .errors import MockBackendPublishError
from .ledger import SQLiteCommitLedger
from .models import BatchPlan, ConditionProfile, SampleSpec, content_hash
from .pipeline import PipelineRunner, SampleResult, clean_gen_key
from .split_registry import GlobalSplitRegistry


@dataclass
class CellDeliverySummary:
    planned: int = 0
    attempted: int = 0  # dispatches, including infrastructure failures
    uniquely_committed: int = 0
    review_pending: int = 0
    circuit_broken: int = 0
    deficit_unmet: int = 0
    deficit: int = 0
    surplus_verified: int = 0
    attempts_quality: int = 0
    attempts_infra: int = 0


@dataclass
class EscalationMemo:
    cell_key: str
    planned: int
    uniquely_committed: int
    deficit: int
    attempts_quality: int
    top_failure_codes: dict[str, int]
    recommended_action: str


@dataclass
class DeliveryReport:
    dataset_id: str
    plan_id: str
    cells: dict[str, CellDeliverySummary]
    totals: CellDeliverySummary
    escalations: list[EscalationMemo]


@dataclass
class AdjudicationOutcome:
    review_id: str
    adjudication_id: str
    quota_slot_id: str | None
    disposition: str
    applied_status: str


def _phenomenon_type(sample: SampleSpec) -> str:
    if sample.target_phenomenon is not None:
        return sample.target_phenomenon.phenomenon_type
    return sample.semantic_spec.entity_type if sample.semantic_spec else 'plain_utterance'


def _cell_key(profile_id, speaker_id, phenomenon_type) -> str:
    return f'{profile_id}|{speaker_id}|{phenomenon_type}'


def _coordinates(sample):
    return sample.condition_profile_id, sample.speaker_id, _phenomenon_type(sample)


class BatchDeliveryController:
    def __init__(self, runner: PipelineRunner, *, ledger: SQLiteCommitLedger | None = None,
                 split_registry: GlobalSplitRegistry | None = None):
        self.runner = runner
        self.ledger = ledger if ledger is not None else runner.committer.ledger
        self.split_registry = split_registry if split_registry is not None else runner.split_registry
        self.dataset_id = runner.policy.dataset_id

    def initialize_plan_slots(self, plan: BatchPlan, *, max_attempts_per_slot: int = 3) -> str:
        if max_attempts_per_slot < 1:
            raise ValueError('quality budget must be positive')
        plan_id = content_hash(plan)
        if len({s.variant_id for s in plan.sample_specs}) != len(plan.sample_specs):
            raise ValueError('duplicate planned variant')
        self.ledger.init_quota_slots([
            dict(dataset_id=self.dataset_id, plan_id=plan_id, quota_slot_id=s.variant_id,
                 cell_key=_cell_key(*_coordinates(s)), condition_profile_id=s.condition_profile_id,
                 speaker_id=s.speaker_id, phenomenon_type=_phenomenon_type(s), max_attempts_budget=max_attempts_per_slot)
            for s in plan.sample_specs])
        return plan_id

    def delivery_report(self, plan_id: str, *, escalations: list[EscalationMemo] | None = None) -> DeliveryReport:
        cells = defaultdict(CellDeliverySummary)
        slot_cells = {}
        key = self.dataset_id, plan_id
        for slot in self.ledger.list_quota_slots(*key):
            cell = cells[slot['cell_key']]
            slot_cells[slot['quota_slot_id']] = cell
            status = slot['status']
            cell.planned += 1
            cell.uniquely_committed += status == 'committed'
            cell.deficit += status != 'committed'
            cell.deficit_unmet += status == 'deficit_unmet'
            cell.circuit_broken += status == 'circuit_broken'
            cell.attempts_quality += slot['attempts_quality']
            cell.attempts_infra += slot['attempts_infra']
            cell.attempted += slot['attempts_quality'] + slot['attempts_infra']
        for review in self.ledger.list_pending_reviews(*key):
            slot_cells[review['quota_slot_id']].review_pending += 1
        for adj in self.ledger.list_adjudications(*key):
            if adj['applied_status'] == 'surplus_verified':
                slot_cells[adj['quota_slot_id']].surplus_verified += 1
        totals = CellDeliverySummary(**{f.name: sum(getattr(c, f.name) for c in cells.values())
                                        for f in fields(CellDeliverySummary)})
        return DeliveryReport(*key, dict(cells), totals, escalations or [])

    def _eligible(self, plan_id, min_attempts, min_rate, escalations):
        key = self.dataset_id, plan_id
        groups = defaultdict(list)
        for slot in self.ledger.list_quota_slots(*key):
            groups[slot['cell_key']].append(slot)
        for cell_key, group in groups.items():
            eligible = []
            for slot in group:
                if slot['status'] != 'open':
                    continue
                if slot['attempts_quality'] >= slot['max_attempts_budget']:
                    self.ledger.mark_slots_status(*key, [slot['quota_slot_id']], 'deficit_unmet', slot['last_failure_code'])
                else:
                    eligible.append(slot)
            attempts = sum(s['attempts_quality'] for s in group)
            commits = sum(s['status'] == 'committed' for s in group)
            underfilled = eligible or any(s['status'] == 'deficit_unmet' for s in group)
            if underfilled and attempts >= min_attempts and commits / attempts < min_rate:
                if any(m.cell_key == cell_key for m in escalations):
                    continue
                failures = Counter(s['last_failure_code'] for s in group if s['last_failure_code'])
                escalations.append(EscalationMemo(cell_key, len(group), commits, len(group) - commits, attempts,
                                                  dict(failures.most_common(5)), 'Inspect failing gates before retrying this cell.'))
                self.ledger.mark_slots_status(*key, [s['quota_slot_id'] for s in eligible], 'circuit_broken')
            else:
                yield from eligible

    def _record(self, plan_id, slot, spec, result: SampleResult):
        if (result.sample_id, result.variant_id) != (spec.sample_id, spec.variant_id):
            raise ValueError('runner result does not match dispatched variant')
        if result.status in ('committed', 'surplus_verified'):
            return  # commit_variant already settled this slot under the write lock.
        info = dict(last_failure_code=result.error)
        if result.status == 'infra_failed':
            status = 'open'
            info['attempts_infra'] = 1
        else:
            info['attempts_quality'] = 1
            if result.status == 'review_required':
                status = 'review_pending'
                record = result.review_record or {}
                stage = 'final_asr' if record else 'clean_asr'
                metrics = next(a.report.metrics for a in reversed(result.attempts) if a.stage == stage)
                info['review_entry'] = dict(review_id=uuid4().hex, run_id=result.run_id, stage=stage,
                    sample_id=result.sample_id, variant_id=result.variant_id, spec_hash=content_hash(spec),
                    clean_audio_path=result.clean_audio_path, audio_path=result.augmented_audio_path or result.clean_audio_path,
                    training_transcript=spec.training_transcript, verifier_transcript=metrics['auxiliary_asr_transcript'],
                    record_json=record)
            elif result.status in ('quarantined', 'rejected', 'commit_conflict'):
                status = 'deficit_unmet' if slot['attempts_quality'] + 1 >= slot['max_attempts_budget'] else 'open'
            else:
                raise ValueError(f'unexpected delivery result: {result.status}')
        if result.clean_audio_sha256 and any(a.stage == 'clean_asr' and a.status == 'accepted' for a in result.attempts):
            info.update(clean_gen_key=clean_gen_key(spec), last_clean_audio_path=result.clean_audio_path, last_clean_audio_sha256=result.clean_audio_sha256,
                        clean_source_sample_id=result.sample_id, clean_source_variant_id=result.variant_id)
        self.ledger.record_slot_outcome(self.dataset_id, plan_id, slot['quota_slot_id'], status, **info)

    def run_delivery(self, plan: BatchPlan, *, condition_profiles: dict[str, ConditionProfile] | None = None,
                     max_rounds: int = 3, max_attempts_per_slot: int = 3, cell_yield_min_attempts: int = 4,
                     cell_yield_min_rate: float = 0.2,
                     replenishment_factory: Callable[[SampleSpec, int, dict[str, Any]], SampleSpec] | None = None) -> DeliveryReport:
        if cell_yield_min_attempts < 1 or not 0 <= cell_yield_min_rate <= 1:
            raise ValueError('invalid cell yield thresholds')
        plan_id = self.initialize_plan_slots(plan, max_attempts_per_slot=max_attempts_per_slot)
        templates = {s.variant_id: s for s in plan.sample_specs}
        escalations = []
        for _ in range(max_rounds):
            slots = list(self._eligible(plan_id, cell_yield_min_attempts, cell_yield_min_rate, escalations))
            if not slots:
                break
            batch = []
            for slot in slots:
                orig = templates[slot['quota_slot_id']]
                idx = slot['attempts_quality']
                spec = orig
                if idx or slot['last_failure_code'] == 'regen_aug':
                    idx = max(1, idx)
                    spec = (replenishment_factory(orig, idx, dict(slot)) if replenishment_factory else
                            replace(orig, sample_variant_id=f'{orig.variant_id}-r{idx}', augmentation_seed=orig.augmentation_seed + idx))
                    if (_coordinates(spec) != _coordinates(orig) or spec.split != orig.split or
                            spec.variant_id in templates or spec.batch_id != plan.batch_id):
                        raise ValueError('replenishment must preserve the cell and split and use a fresh variant')
                    path, digest = slot['last_clean_audio_path'], slot['last_clean_audio_sha256']
                    if (path and digest and clean_gen_key(spec) == slot['clean_gen_key']
                            and Path(path).is_file() and file_hash(path) == digest):
                        self.runner.committer.ledger.derive_clean_artifact_binding(digest,
                            source_sample_id=slot['clean_source_sample_id'], source_variant_id=slot['clean_source_variant_id'],
                            target_sample_id=spec.sample_id, target_variant_id=spec.variant_id, run_id=plan_id)
                        result = self.runner.resume_from_clean(spec, path, condition_profiles=condition_profiles,
                             quota_slot_map={(spec.sample_id, spec.variant_id): (plan_id, slot['quota_slot_id'])})
                        self._record(plan_id, slot, spec, result)
                        continue
                batch.append((slot, spec))
            if batch:
                round_plan = replace(plan, sample_specs=tuple(spec for _, spec in batch))
                results = self.runner.run_batch(round_plan, condition_profiles=condition_profiles,
                    quota_slot_map={(spec.sample_id, spec.variant_id): (plan_id, slot['quota_slot_id'])
                                    for slot, spec in batch})
                for (slot, spec), result in zip(batch, results, strict=True):
                    self._record(plan_id, slot, spec, result)
        else:
            # Evaluate the final dispatch even when there is no next round.
            list(self._eligible(plan_id, cell_yield_min_attempts, cell_yield_min_rate, escalations))
        return self.delivery_report(plan_id, escalations=escalations)

    def apply_adjudication(self, review_id: str, *, reviewer_type: str, blind_transcript: str,
                           critical_span_recoverable: bool, disposition: str, notes: str = '') -> AdjudicationOutcome:
        review = next((r for r in self.ledger.list_pending_reviews(self.dataset_id) if r['review_id'] == review_id), None)
        if review is None:
            raise ValueError('unknown or resolved review')
        if disposition == 'accepted_hard' and not self.runner.allow_mock_commit and self.ledger.allow_mock_commit:
            raise MockBackendPublishError('production runner cannot publish from a mock ledger')
        evidence = self.ledger.apply_adjudication(review_id, reviewer_type=reviewer_type, blind_transcript=blind_transcript,
            critical_span_recoverable=critical_span_recoverable, disposition=disposition, notes=notes,
            split_registry_path=self.split_registry.db_path, manifest_path=self.runner.committer.manifest_path, approved_verifier_digests=self.runner.policy.approved_verifier_digests)
        return AdjudicationOutcome(**{f.name: evidence[f.name] for f in fields(AdjudicationOutcome)})
