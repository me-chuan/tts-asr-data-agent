"""Human- and machine-readable evidence at experiment tier boundaries."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Protocol, runtime_checkable

from uuid import uuid4

HANDOFF_STAGES = ('tier1_to_tier2', 'tier2_to_training', 'training_to_eval', 'round_summary')
HOOK_MODES = ('observe', 'gate')
HOOK_ACTIONS = ('approve', 'reject')
_LOG = logging.getLogger(__name__)


class HandoffRejectedError(RuntimeError):
    def __init__(self, stage, reason, report):
        self.stage, self.reason, self.report = stage, reason, report
        super().__init__(f'{stage}: {reason}')


@dataclass(frozen=True)
class HandoffDecision:
    action: str
    reason: str = ''
    reviewer: str = ''
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.action, str) or self.action not in HOOK_ACTIONS:
            raise ValueError('invalid handoff action')
        if not isinstance(self.reason, str) or not isinstance(self.reviewer, str):
            raise ValueError('expected string reason and reviewer')
        if self.action == 'reject' and not self.reason.strip():
            object.__setattr__(self, 'reason', 'handoff_rejected')
        if not isinstance(self.metadata, dict):
            raise ValueError('expected metadata object')
        metadata = deepcopy(self.metadata)
        json.dumps(metadata, allow_nan=False)
        object.__setattr__(self, 'metadata', metadata)

    def to_dict(self):
        return asdict(self)


def _validate(stage, mode):
    if stage not in HANDOFF_STAGES or mode not in HOOK_MODES:
        raise ValueError(f'invalid handoff stage/mode: {stage}/{mode}')
    if stage == 'round_summary' and mode == 'gate':
        raise ValueError('round_summary cannot gate a committed decision')


@dataclass(frozen=True)
class HandoffPolicy:
    stage_modes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        modes = dict.fromkeys(HANDOFF_STAGES, 'observe')
        for stage, mode in self.stage_modes.items():
            _validate(stage, mode)
            modes[stage] = mode
        object.__setattr__(self, 'stage_modes', MappingProxyType(modes))

    def mode_for(self, stage):
        if stage not in HANDOFF_STAGES:
            raise ValueError(f'unknown stage: {stage}')
        return self.stage_modes[stage]

    @classmethod
    def observe_all(cls):
        return cls()

    @classmethod
    def round1_default(cls):
        return cls({'tier1_to_tier2': 'gate', 'tier2_to_training': 'gate'})


@dataclass(frozen=True)
class HandoffReport:
    round_id: str
    stage: str
    mode: str
    created_at: str
    summary: dict[str, Any]
    markdown: str
    json_path: str | None = None
    markdown_path: str | None = None
    decision: HandoffDecision | None = None

    def __post_init__(self):
        object.__setattr__(self, 'summary', deepcopy(_sanitize_json(self.summary)))
        object.__setattr__(self, 'decision', deepcopy(self.decision))

    def to_dict(self):
        return asdict(self)


@runtime_checkable
class TierHandoffHook(Protocol):
    def on_handoff(self, report: HandoffReport) -> HandoffDecision | None: ...


def _planning(snapshot, hypothesis, verdict, state, policy):
    h = hypothesis
    q = h.quota_plan
    slices = sorted(snapshot.slices, key=lambda s: (s.wer is not None, s.wer, s.sample_count), reverse=True)
    return dict(baseline_checkpoint=snapshot.target_asr_checkpoint_id, snapshot_id=snapshot.snapshot_id,
                has_acoustic_clusters=snapshot.has_acoustic_clusters,
                top_diagnostic_slices=[dict(slice_id=s.slice_id, dataset=s.dataset, samples=s.sample_count,
                                            wer=s.wer, cause=s.suspected_root_cause) for s in slices[:10]],
                hypothesis=dict(hypothesis_id=h.hypothesis_id, target_slice_ids=list(h.target_slice_ids),
                                primary_cause=h.suspected_root_cause, competing_causes=list(h.competing_causes_checked),
                                intervention_axis=h.single_intervention_axis, target_sample_count=q.get('target_sample_count'),
                                min_real_anchor_share=policy.min_real_anchor_share,
                                estimated_gpu_hours=q.get('projected_gpu_hours'),
                                max_general_regression_abs=h.max_general_regression_abs),
                guardrail_verdict=verdict.to_dict(), ledger_budget=state)


def _cell(cell):
    return dict(requested=cell.planned, committed=cell.uniquely_committed, deficit=cell.deficit,
                surplus=cell.surplus_verified, review_queue=cell.review_pending, infra_failed=cell.attempts_infra)


def _delivery(batch, delivery_ok):
    d = batch.delivery_report
    path = Path(batch.train_jsonl_path) if batch.train_jsonl_path else None
    receipt = (Path(batch.export_receipt_path) if batch.export_receipt_path else
               path.with_suffix('.export_receipt.json') if path else None)
    proof = None
    try:
        if receipt and receipt.is_file():
            obj = json.loads(receipt.read_text(encoding='utf-8'))
            if isinstance(obj, dict):
                proof = {k: obj[k] for k in ('total_rows', 'manifest_sha256', 'split', 'mode', 'split_checked',
                                             'real_rows', 'synth_rows') if k in obj}
                json.dumps(proof, allow_nan=False)
    except (OSError, ValueError, TypeError, RecursionError):
        proof = None
    return dict(plan_id=d.plan_id, delivery_ok=delivery_ok, totals=_cell(d.totals),
                per_slot=[dict(slot=k, **_cell(v)) for k, v in sorted(d.cells.items())],
                escalations=[asdict(e) for e in d.escalations], gpu_hours_synth=batch.gpu_hours_synth,
                human_review_count=batch.human_review_count, blind_audit_far=batch.blind_audit_far,
                train_jsonl_path=str(path) if path else None, export_receipt_path=str(receipt) if receipt else None,
                receipt_summary=proof)


def _training(trained):
    return {f.name: getattr(trained, f.name) for f in fields(trained)}


def _round_summary(record, state, batch, baseline, candidate, promotion, targets, reports):
    base = baseline.domain_wer_map() if baseline else {}
    cand = candidate.domain_wer_map() if candidate else {}
    rows = [dict(domain=d, scope='target' if d in targets else 'general', baseline=base.get(d),
                 candidate=cand.get(d), delta=cand[d]-base[d] if d in cand and d in base else None)
            for d in sorted(base.keys() | cand.keys())]
    return dict(state=record.state, decision=record.decision, stop_reason=record.stop_reason,
                should_stop=promotion.should_stop if promotion else None,
                baseline_checkpoint=record.parent_promoted_checkpoint, **state,
                paired_cluster_bootstrap=promotion.to_dict() if promotion else None, domain_wer=rows,
                blind_audit_far=batch.blind_audit_far if batch else None,
                round_gpu_hours=record.gpu_hours_synth + record.gpu_hours_train,
                round_human_reviews=record.human_review_count,
                prior_handoff_decisions=[dict(stage=r.stage, **r.decision.to_dict()) for r in reports])


def _sanitize_json(value):
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _inline(text):
    text = ' '.join(text.splitlines()).lstrip().lstrip('#').replace('<', '&lt;').replace('>', '&gt;')
    return text.replace('\\', r'\\').replace('|', r'\|')


def _display(value):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:.6g}'
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _section(lines, key, value, depth=2):
    title = _inline(key.replace('_', ' ').capitalize())
    if isinstance(value, dict):
        lines.extend(['', f'{"#" * depth} {title}', ''])
        for k, v in value.items():
            _section(lines, k, v, depth + 1)
    elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        keys = list(dict.fromkeys(k for row in value for k in row))
        def row(cells):
            return '| ' + ' | '.join(_inline(c) for c in cells) + ' |'
        lines.extend(['', f'{"#" * depth} {title}', '', row(keys), row(['---'] * len(keys))])
        lines.extend(row(_display(item.get(k)) for k in keys) for item in value)
        lines.append('')
    else:
        lines.append(f'- **{title}:** {_inline(_display(value))}')


def build_handoff_report(*, round_id, stage, mode, **evidence) -> HandoffReport:
    _validate(stage, mode)
    builder = dict(zip(HANDOFF_STAGES, (_planning, _delivery, _training, _round_summary)))[stage]
    summary = _sanitize_json(dict(round_id=round_id, **builder(**evidence)))
    created = datetime.now(timezone.utc).isoformat()
    lines = [f'# {stage.replace("_", " ").title()}', '', f'Mode: {mode} · {created}', '']
    for key, value in summary.items():
        _section(lines, key, value)
    return HandoffReport(round_id, stage, mode, created, summary, '\n'.join(lines) + '\n')


def _decision(mode, value):
    if mode == 'observe':
        return HandoffDecision('approve', 'observe_auto_approve', 'system')
    if isinstance(value, HandoffDecision):
        return value
    return HandoffDecision('reject', 'gate_missing_or_invalid_decision', 'system')


class ReportWriterHandoffHook:
    def __init__(self, base_dir: str | Path, *, approver: Callable[[HandoffReport], HandoffDecision | None] | None = None,
                 observer: Callable[[HandoffReport], Any] | None = None):
        self.base_dir = Path(base_dir).absolute()
        self.approver = approver
        self.observer = observer

    def last_written_paths(self, round_id, stage):
        _validate(stage, 'observe')
        if (not isinstance(round_id, str) or not round_id.strip() or round_id in ('.', '..') or
                any(c in round_id for c in ':/\\\0')):
            raise ValueError('unsafe round_id')
        directory = self.base_dir / round_id
        stem = f'{HANDOFF_STAGES.index(stage)+1:02}_{stage}'
        return str(directory / (stem + '.json')), str(directory / (stem + '.md'))

    @contextmanager
    def _round_directory(self, round_id):
        self.base_dir.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        base_fd = os.open(self.base_dir, flags)
        try:
            try:
                os.mkdir(round_id, dir_fd=base_fd)
            except FileExistsError:
                pass
            else:
                os.fsync(base_fd)
            round_fd = os.open(round_id, flags, dir_fd=base_fd)
            try:
                yield round_fd
            finally:
                os.close(round_fd)
        finally:
            os.close(base_fd)

    @staticmethod
    def _write(round_fd, name, text):
        tmp = f'.{uuid4().hex}.tmp'
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=round_fd)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as out:
                out.write(text)
                out.flush()
                os.fsync(fd)
            os.replace(tmp, name, src_dir_fd=round_fd, dst_dir_fd=round_fd)
        except BaseException:
            os.unlink(tmp, dir_fd=round_fd)
            raise
        os.fsync(round_fd)

    def on_handoff(self, report: HandoffReport) -> HandoffDecision:
        _validate(report.stage, report.mode)
        jp, mp = self.last_written_paths(report.round_id, report.stage)
        report = replace(report, json_path=jp, markdown_path=mp, decision=None)
        with self._round_directory(report.round_id) as round_fd:
            def write_json(snapshot):
                text = json.dumps(snapshot.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
                self._write(round_fd, Path(jp).name, text + '\n')

            self._write(round_fd, Path(mp).name, report.markdown)
            write_json(report)
            callback = self.observer if report.mode == 'observe' else self.approver
            try:
                value = callback(deepcopy(report)) if callback is not None else None
            except Exception as exc:
                _LOG.exception('Handoff callback failed for %s', report.stage)
                if report.mode == 'observe':
                    error = f'{type(exc).__name__}: {exc}'
                    decision = HandoffDecision('approve', f'observe_callback_error: {error}', 'system',
                                               metadata={'observer_error': error})
                else:
                    decision = _decision(report.mode, None)
            else:
                decision = deepcopy(_decision(report.mode, value))
            write_json(replace(report, decision=decision))
            return decision
