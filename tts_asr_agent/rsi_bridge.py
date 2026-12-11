"""Command adapters and round control at the Tier 1 / RSI boundary."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, replace
from functools import partial
from inspect import getattr_static
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from typing import Any

from ._json_io import atomic_text, read_jsonl
from .audio import file_hash
from .backends import _is_inline_command
from .controller import DeliveryReport
from .diagnostics import _is_pinned_dev, _normalize_dev_pin
from .errors import BackendInfraError, SplitLeakageError
from .experiment import ExperimentLedger, HypothesisSpec, PromotionOutcome, RoundRecord
from .experiment import evaluate_promotion
from .exporters import PREFIX
from .handoffs import (HandoffDecision, HandoffPolicy, HandoffRejectedError, HandoffReport, ReportWriterHandoffHook,
                       TierHandoffHook, _decision, build_handoff_report)
from .models import content_hash
from .split_registry import GlobalSplitRegistry, _manifest_keys, canonicalize_path


OFFICIAL_SURE_DEV74K_SHA256 = "abc223cdad3a0a10f9853895b511e1d5c52c67f71272af43dcb91b0a07f27690"
_WRONG_SPLITS = {'dev.jsonl', 'dev_small.jsonl', 'audit_manifest.jsonl', 'audit_small.jsonl'}
_EARNINGS = 'earnings22_cleaned_aa_chunked'


def assert_eval_manifest_allowed(manifest_path, *, purpose, confirm_sealed_final_report=False,
                                 split_registry: GlobalSplitRegistry | None = None, allow_unverified_split: bool = False,
                                 approved_dev_manifest_sha256: str | None = None) -> Path:
    pin = _normalize_dev_pin(approved_dev_manifest_sha256)
    if purpose not in ('diag', 'dev_select', 'final_sealed_report'):
        raise ValueError(f'unknown eval purpose: {purpose}')
    raw = Path(manifest_path)
    canonical = Path(canonicalize_path(str(raw)))
    if purpose in ('diag', 'dev_select') and _is_pinned_dev(raw, canonical, pin):
        return canonical
    names = {raw.name.lower(), canonical.name.lower()}
    if names & _WRONG_SPLITS or (purpose == 'final_sealed_report' and not (
            canonical.name.lower() == 'test_all.jsonl' and confirm_sealed_final_report is True)) or (
            purpose != 'final_sealed_report' and 'test_all.jsonl' in names):
        raise SplitLeakageError(f'{raw}: manifest not allowed for {purpose}')
    if purpose in ('diag', 'dev_select') and split_registry is None and allow_unverified_split is not True:
        raise SplitLeakageError('split registry required for diagnostic or dev evaluation')
    if split_registry is not None and purpose != 'final_sealed_report':
        for row in read_jsonl(canonical):
            if not isinstance(row, dict):
                raise SplitLeakageError('invalid evaluation manifest row')
            keys = _manifest_keys(row, canonical.parent)
            if not any(keys.values()):
                raise SplitLeakageError('no verifiable evaluation identity')
            sealed = [hit for hit in split_registry.check_identities(keys, purpose)
                      if hit.existing_split in ('test', 'audit')]
            if sealed:
                raise SplitLeakageError(sealed)
    return canonical


@dataclass(frozen=True)
class OpenASREvalReport:
    checkpoint: str
    manifest_path: str
    purpose: str
    micro_wer: float
    macro_wer: float
    per_domain: dict[str, dict[str, Any]]
    cluster_records: tuple[dict[str, Any], ...]
    empty_reference_unit_count: int

    def bootstrap_records(self):
        return tuple(r for r in self.cluster_records if r['reference_words'] > 0)

    def domain_wer_map(self) -> dict[str, float]:
        return {d: v['wer'] for d, v in self.per_domain.items()}

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        with atomic_text(Path(path)) as out:
            json.dump(self.to_dict(), out, sort_keys=True, allow_nan=False)


def _text(row, *keys):
    for key in keys:
        if key in row and isinstance(row[key], str):
            return row[key].removeprefix(PREFIX)
    raise ValueError(f'missing transcript: expected one of {keys}')


def score_openasr_predictions(rows, *, checkpoint='', manifest_path='', purpose='dev_select') -> OpenASREvalReport:
    """Insertion errors are never clipped; a zero-word denominator uses one."""
    import kaldialign
    from .asr_normalizer import normalize_for_asr_scoring

    groups = defaultdict(list)
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('expected prediction object')
        domain = row.get('domain')
        utt = row.get('uttid') or row.get('id')
        if not isinstance(domain, str) or not domain.strip() or utt is None or not str(utt).strip():
            raise ValueError('prediction missing domain or utterance ID')
        utt = str(utt)
        if (domain, utt) in seen:
            raise ValueError(f'duplicate utterance: {domain}/{utt}')
        seen.add((domain, utt))
        parent = str(row.get('parent_id') or utt)
        earnings = domain == _EARNINGS
        key = (domain, parent if earnings else utt)
        index = row.get('chunk_index') if earnings else None
        if earnings and 'chunk_index' in row and (type(index) is not int or index < 0):
            raise ValueError('invalid Earnings22 chunk_index')
        groups[key].append((index, utt,
                            _text(row, 'reference', 'gt_text', 'text'), _text(row, 'hypothesis', 'pred_text'),
                            parent if earnings else str(row.get('speaker_id') or parent)))
    if not groups:
        raise ValueError('empty predictions')
    domains, records = {}, []
    for (domain, unit), chunks in sorted(groups.items()):
        if domain == _EARNINGS and len(chunks) > 1:
            indices = {chunk[0] for chunk in chunks}
            if None in indices or len(indices) != len(chunks):
                raise ValueError('missing or duplicate Earnings22 chunk_index')
        chunks.sort()
        # Official Earnings22 repeats the full parent GT; older inputs have chunk GT.
        if domain == _EARNINGS and chunks[0][2].strip() and len({c[2] for c in chunks}) == 1:
            ref_text = chunks[0][2]
        else:
            ref_text = ' '.join(c[2] for c in chunks)
        ref = normalize_for_asr_scoring(ref_text).split()
        hyp = normalize_for_asr_scoring(' '.join(c[3] for c in chunks)).split()
        edits = (kaldialign.edit_distance(ref, hyp, merge_compounds=True)['total'] if ref and hyp
                 else len(ref) + len(hyp))
        counts = domains.setdefault(domain, dict(items=0, units=0, edits=0, reference_words=0))
        counts['items'] += len(chunks)
        counts['units'] += 1
        counts['edits'] += edits
        counts['reference_words'] += len(ref)
        records.append(dict(sample_id=json.dumps([domain, unit]), cluster_group=json.dumps([domain, chunks[0][4]]),
                            domain=domain, reference_words=len(ref), edits=edits, reference_digest=content_hash(ref)))
    for counts in domains.values():
        counts['wer'] = counts['edits'] / max(1, counts['reference_words'])
    micro = sum(v['edits'] for v in domains.values()) / max(1, sum(v['reference_words'] for v in domains.values()))
    return OpenASREvalReport(str(checkpoint), str(manifest_path), purpose, micro,
                             sum(v['wer'] for v in domains.values()) / len(domains), domains, tuple(records),
                             sum(r['reference_words'] == 0 for r in records))


def _positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


class _CommandRunner:
    forbidden = frozenset()

    def __init__(self, command, timeout_sec, approved, allow_mock, is_mock, extra_env):
        if not isinstance(command, (tuple, list)) or not command or not all(isinstance(t, str) and t for t in command):
            raise ValueError('expected a nonempty command token sequence')
        if not _positive(timeout_sec):
            raise ValueError('timeout_sec must be finite and positive')
        if type(is_mock) is not bool or (is_mock and allow_mock is not True):
            raise ValueError('mock command requires explicit opt-in')
        self.allow_mock = allow_mock is True
        self.is_mock = is_mock
        self.timeout_sec = timeout_sec
        self.command = tuple(command)
        self.extra_env = dict(extra_env or {})
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in self.extra_env.items()):
            raise ValueError('expected string environment overrides')
        self.approved = frozenset(approved)
        self._identity()

    def _check_probe_paths(self, tokens):
        for token in tokens:
            path = Path(token.partition('=')[2] if '=' in token else token).expanduser()
            if path.name in self.forbidden or path.resolve().name in self.forbidden:
                raise ValueError(f'forbidden in-sample probe: {token}')

    def _check_tokens(self, tokens):
        self._check_probe_paths(tokens)
        if _is_inline_command(list(tokens)):
            raise ValueError('inline command not allowed')

    def _identity(self):
        if any(c in self.command[0] for c in '{}'):
            raise ValueError('placeholder in executable path')
        self._check_tokens(self.command)
        env_path = self.extra_env.get('PATH', os.environ.get('PATH'))
        exe = shutil.which(self.command[0], path=env_path)
        if exe is None:
            raise BackendInfraError(f'executable not found: {self.command[0]}')
        resolved = str(Path(exe).resolve())
        self._check_tokens((resolved, *self.command[1:]))
        names = (Path(exe).name, Path(resolved).name)
        launcher = (r'(?:python|pypy|node|perl|ruby|lua|php).*|(?:ba|da|z|k|c|tc|a)?sh|fish|'
                    r'awk|gawk|Rscript|env|uv|poetry|conda|micromamba')
        interpreter = any(re.fullmatch(launcher, name) for name in names)
        # Templated interpreter commands must pin a direct script before any data arguments.
        if interpreter and any(c in t for t in self.command[1:] for c in '{}') and (
                'env' in names or self.command[1].startswith('-') or
                any(c in self.command[1] for c in '{}') or not Path(self.command[1]).is_file()):
            raise ValueError('placeholders require a pinned direct script path')
        files = {'0': file_hash(resolved)}
        for i, token in enumerate(self.command[1:], 1):
            if Path(token).is_file():
                files[str(i)] = file_hash(token)
        digest = content_hash([list(self.command), files, self.extra_env])
        if self.approved:
            # An interpreter hash alone must never authorize arbitrary scripts.
            if interpreter:
                if '1' not in files or 'env' in names:
                    raise ValueError('approved interpreter commands require a direct script path')
            if digest not in self.approved:
                raise ValueError('command digest not approved')
        return resolved, digest

    def _run(self, fields, env, extra_args=()):
        exe, digest = self._identity()
        pattern = re.compile(r'\{(' + '|'.join(fields) + r')\}')
        args = list(self.command[1:])
        if any(pattern.search(t) for t in args):
            args = [pattern.sub(lambda m: fields[m[1]], t) for t in args]
        else:
            for name, value in fields.items():
                args.extend(['--' + name.replace('_', '-'), value])
        argv = [exe, *args, *extra_args]
        self._check_tokens(argv)
        blocked = {'BASH_ENV', 'ENV', 'NODE_OPTIONS', 'PERL5OPT', 'RUBYOPT', 'LUA_INIT', 'CDPATH', 'IFS',
                   'GCONV_PATH', 'LD_AUDIT', 'LD_PRELOAD', 'LD_LIBRARY_PATH',
                   'DYLD_INSERT_LIBRARIES', 'DYLD_LIBRARY_PATH', 'DYLD_FRAMEWORK_PATH',
                   'PYTHONPATH', 'PYTHONSTARTUP', 'PYTHONHOME'}
        inherited = {k: v for k, v in os.environ.items() if k not in blocked}
        try:
            subprocess.run(argv, check=True, timeout=self.timeout_sec, env={**inherited, **self.extra_env, **env})
        except (OSError, subprocess.SubprocessError) as exc:
            raise BackendInfraError(f'command failed: {exc}') from exc
        return digest


class OpenASREvalRunner(_CommandRunner):
    def __init__(self, command, timeout_sec=3600.0, approved_eval_digests=(), allow_mock=False, is_mock=False,
                 extra_env=None, split_registry: GlobalSplitRegistry | None = None, allow_unverified_split: bool = False,
                 approved_dev_manifest_sha256: str | None = None):
        self.approved_dev_manifest_sha256 = _normalize_dev_pin(approved_dev_manifest_sha256)
        self.allow_unverified_split = allow_unverified_split
        self.split_registry = split_registry
        super().__init__(command, timeout_sec, approved_eval_digests, allow_mock, is_mock, extra_env)

    def evaluate(self, *, checkpoint, manifest_path, purpose='dev_select', confirm_sealed_final_report=False,
                 split_registry: GlobalSplitRegistry | None = None, allow_unverified_split: bool | None = None,
                 approved_dev_manifest_sha256: str | None = None):
        pin = self.approved_dev_manifest_sha256 if approved_dev_manifest_sha256 is None else approved_dev_manifest_sha256
        path = assert_eval_manifest_allowed(manifest_path, purpose=purpose, approved_dev_manifest_sha256=pin,
                                            split_registry=self.split_registry if split_registry is None else split_registry,
                                            allow_unverified_split=(self.allow_unverified_split if allow_unverified_split is None
                                                                    else allow_unverified_split),
                                            confirm_sealed_final_report=confirm_sealed_final_report)
        if not path.is_file():
            raise BackendInfraError(f'missing eval manifest: {path}')
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'predictions.jsonl'
            fields = dict(checkpoint=str(checkpoint), manifest=str(path), output_jsonl=str(output))
            self._run(fields, {'EVAL_' + k.upper(): v for k, v in fields.items()})
            try:
                return score_openasr_predictions(read_jsonl(output), checkpoint=checkpoint, manifest_path=path,
                                                 purpose=purpose)
            except (ValueError, TypeError, OSError, ImportError, OverflowError) as exc:
                raise BackendInfraError(f'invalid evaluation output: {exc}') from exc


@dataclass(frozen=True)
class TrainRunResult:
    run_id: str
    base_checkpoint: str
    output_checkpoint: str
    train_jsonl_path: str
    export_receipt_path: str
    training_complete_path: str
    wall_time_sec: float
    gpu_hours: float
    num_gpus: int
    trainer_digest: str
    metadata: dict[str, Any]


class Qwen3TrainRunner(_CommandRunner):
    forbidden = frozenset({'run_qwen3_full_gt_8dcu.sh', 'qwen3_full_gt_sft.py', 'qwen3_full_gt_eval.py'})

    def __init__(self, command, num_gpus=1, timeout_sec=14400.0, approved_trainer_digests=(), allow_mock=False,
                 is_mock=False, extra_env=None):
        if type(num_gpus) is not int or num_gpus < 1:
            raise ValueError('num_gpus must be a positive integer')
        super().__init__(command, timeout_sec, approved_trainer_digests, allow_mock, is_mock, extra_env)
        self.num_gpus = num_gpus

    def train(self, *, run_id, base_checkpoint, train_jsonl_path, output_dir, export_receipt_path=None, extra_args=()):
        if not isinstance(extra_args, (list, tuple)) or not all(isinstance(arg, str) for arg in extra_args):
            raise ValueError('expected string extra_args sequence')
        if self.approved and extra_args:
            raise ValueError('extra_args not allowed for approved trainer')
        self._check_probe_paths((*extra_args, *self.extra_env.values()))
        manifest = Path(train_jsonl_path).absolute()
        receipt = Path(export_receipt_path) if export_receipt_path else manifest.with_suffix('.export_receipt.json')
        output = Path(output_dir).resolve()
        marker = output / 'TRAINING_COMPLETE.json'
        try:
            proof = json.loads(receipt.read_text(encoding='utf-8'))
            if not isinstance(proof, dict) or type(proof.get('total_rows')) is not int or (
                    proof.get('manifest_sha256') != file_hash(str(manifest))):
                raise ValueError('invalid export receipt or digest mismatch')
            if proof.get('split') != 'train' or proof.get('split_checked') is not True:
                raise ValueError('expected split-checked train receipt')
            if proof.get('mode') not in (('production', 'test_mock') if self.allow_mock else ('production',)):
                raise ValueError('unapproved export mode')
            count = 0
            for row in read_jsonl(manifest):
                if not isinstance(row, dict):
                    raise ValueError('expected training record object')
                count += 1
            if proof['total_rows'] != count:
                raise ValueError('export receipt row count mismatch')
            if not self.is_mock and not Path(base_checkpoint).exists():
                raise ValueError('missing base checkpoint')
            output.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(marker):
                raise ValueError('stale training completion marker')
        except (ValueError, OSError) as exc:
            raise BackendInfraError(f'invalid training inputs: {exc}') from exc
        fields = dict(base_checkpoint=str(base_checkpoint), train_jsonl=str(manifest), output_dir=str(output),
                      run_id=str(run_id))
        env = dict(TRAIN_BASE_CHECKPOINT=fields['base_checkpoint'], TRAIN_JSONL=str(manifest),
                   TRAIN_OUTPUT_DIR=str(output), TRAIN_RUN_ID=str(run_id))
        start = time.monotonic()
        digest = self._run(fields, env, extra_args)
        wall = time.monotonic() - start
        try:
            meta = json.loads(marker.read_text(encoding='utf-8'))
            if not isinstance(meta, dict) or not isinstance(meta.get('checkpoint_path'), str) or not meta['checkpoint_path'].strip():
                raise ValueError('missing checkpoint_path')
            checkpoint = (output / meta['checkpoint_path']).resolve()
            if checkpoint == output or not checkpoint.is_relative_to(output):
                raise ValueError('checkpoint outside training output directory')
            if not checkpoint.exists():
                raise ValueError(f'missing checkpoint: {checkpoint}')
            hours = meta.get('gpu_hours', wall / 3600 * self.num_gpus)
            if not _positive(hours):
                raise ValueError('invalid gpu_hours')
        except (ValueError, OSError) as exc:
            raise BackendInfraError(f'invalid training completion: {exc}') from exc
        return TrainRunResult(str(run_id), str(base_checkpoint), str(checkpoint), str(manifest), str(receipt),
                              str(marker), wall, hours, self.num_gpus, digest, meta)


@dataclass(frozen=True)
class BatchExportBundle:
    """Tier 2 delivery evidence. An escalated batch need not have an export."""
    delivery_report: DeliveryReport
    train_jsonl_path: str | Path | None = None
    export_receipt_path: str | Path | None = None
    gpu_hours_synth: float = 0.0
    human_review_count: int = 0
    blind_audit_far: float | None = None


@dataclass(frozen=True)
class OrchestratedRoundResult:
    round_record: RoundRecord
    hypothesis: HypothesisSpec | None
    batch: BatchExportBundle | None
    train_result: TrainRunResult | None
    baseline_report: OpenASREvalReport | None
    candidate_report: OpenASREvalReport | None
    promotion: PromotionOutcome | None
    handoff_reports: tuple[HandoffReport, ...] = ()


def _promotion_inputs(baseline, candidate, targets):
    # Validate the entire population, not just the positive-word target units.
    def population(report):
        return {r['sample_id']: (r['domain'], r['cluster_group'], r['reference_words'], r['reference_digest'])
                for r in report.cluster_records}

    if population(baseline) != population(candidate):
        raise ValueError('baseline and candidate evaluation populations differ')
    if not targets or not targets <= baseline.per_domain.keys():
        raise ValueError('missing target domain in evaluation')

    def records(report):
        return tuple(r for r in report.bootstrap_records() if r['domain'] in targets)

    def general(report):
        return {domain: wer for domain, wer in report.domain_wer_map().items() if domain not in targets}

    return records(baseline), records(candidate), general(baseline), general(candidate)


class ExperimentOrchestrator:
    """Run one round. The caller owns the ledger and observes promotion.should_stop."""

    def __init__(self, ledger: ExperimentLedger, scheduler, batch_executor, train_runner: Qwen3TrainRunner,
                 eval_runner: OpenASREvalRunner, guardrail=None, *, handoff_hook: TierHandoffHook | None = None,
                 handoff_policy: HandoffPolicy | None = None):
        if handoff_policy is not None and not isinstance(handoff_policy, HandoffPolicy):
            raise TypeError('handoff_policy must be a HandoffPolicy')
        if handoff_hook is not None and not callable(getattr(handoff_hook, 'on_handoff', None)):
            raise TypeError('handoff_hook must implement callable on_handoff')
        self.handoff_hook = handoff_hook
        self.handoff_policy = HandoffPolicy.observe_all() if handoff_policy is None else handoff_policy
        self.ledger = ledger
        self.scheduler = scheduler
        self.batch_executor = batch_executor
        self.train_runner = train_runner
        self.eval_runner = eval_runner
        self.guardrail = guardrail or scheduler.guardrail

    def run_round(self, *, round_id: str, snapshot, dev_manifest_path, output_dir,
                  real_pool=(), target_domains=None, n_bootstrap=1000, seed=42) -> OrchestratedRoundResult:
        """Use the selected slices' datasets unless explicit dev domains are supplied.

        output_dir is this round's training directory. Failures return a closed,
        aborted round with the reason and all costs reported before failure.
        """
        record = self.ledger.start_round(round_id, diagnostic_snapshot_id=snapshot.snapshot_id)
        base = record.parent_promoted_checkpoint
        step = partial(self.ledger.transition, round_id)
        hypothesis = batch = trained = baseline = candidate = promotion = None
        reports = []
        targets = set()

        def handoff(stage, *, diagnostic=False, **evidence):
            mode = 'observe' if diagnostic else self.handoff_policy.mode_for(stage)
            hook = self.handoff_hook
            if hook is None and mode == 'observe':
                return
            report = None
            try:
                report = build_handoff_report(round_id=round_id, stage=stage, mode=mode, **evidence)
                value = hook.on_handoff(deepcopy(report)) if hook is not None else None
                decision = _decision(mode, value)
                if isinstance(hook, ReportWriterHandoffHook):
                    # Preserve the writer's persisted approval, including observer diagnostics.
                    if mode == 'observe' and isinstance(value, HandoffDecision) and value.action == 'approve':
                        decision = value
                    jp, mp = hook.last_written_paths(round_id, stage)
                    report = replace(report, json_path=jp, markdown_path=mp)
            except Exception as exc:
                if mode == 'gate' and isinstance(exc, HandoffRejectedError) and report is not None:
                    report = exc.report if exc.report is not None else report
                    if not isinstance(report.decision, HandoffDecision) or report.decision.action != 'reject':
                        report = replace(report, decision=HandoffDecision('reject', exc.reason or str(exc), 'hook'))
                    reports.append(report)
                    raise
                reason = f'{mode}_hook_error: {type(exc).__name__}: {exc}'
                logging.getLogger(__name__).exception('Handoff failed at %s', stage)
                if mode == 'observe' or report is None:
                    report = HandoffReport(round_id, stage, mode, datetime.now(timezone.utc).isoformat(),
                                           {'error': reason}, 'Handoff evidence unavailable.\n')
                decision = (_decision(mode, None) if mode == 'observe' else
                            HandoffDecision('reject', reason, 'system'))
            report = replace(report, decision=decision)
            reports.append(report)
            if mode == 'gate' and decision.action != 'approve':
                raise HandoffRejectedError(stage, decision.reason, report)

        try:
            step('diagnosing')
            manifest = assert_eval_manifest_allowed(dev_manifest_path, purpose='dev_select',
                # Older duck-typed runners have no pin. Require an explicitly defined
                # attribute rather than treating a dynamic __getattr__ as an opt-in.
                approved_dev_manifest_sha256=(self.eval_runner.approved_dev_manifest_sha256
                    if getattr_static(self.eval_runner, 'approved_dev_manifest_sha256', None) is not None else None),
                split_registry=self.eval_runner.split_registry, allow_unverified_split=self.eval_runner.allow_unverified_split)
            if snapshot.target_asr_checkpoint_id != base:
                raise ValueError('diagnostic snapshot does not describe the active checkpoint')
            step('hypothesizing')
            # The schedulers validate internally and raise on revision exhaustion.
            hypothesis = self.scheduler.propose(snapshot, self.ledger, real_pool)
            step('plan_validating', hypothesis=hypothesis)
            verdict = self.guardrail.validate(hypothesis, snapshot, self.ledger)
            if not verdict.passed:
                raise ValueError('; '.join(verdict.violations))
            if target_domains is None:
                targets = {s.dataset for s in snapshot.slices if s.slice_id in hypothesis.target_slice_ids}
            else:
                targets = {target_domains} if isinstance(target_domains, str) else set(target_domains)
            step('plan_frozen', plan_id=hypothesis.hypothesis_id)
            handoff('tier1_to_tier2', snapshot=snapshot, hypothesis=hypothesis, verdict=verdict,
                    state=self.ledger.get_state(), policy=self.guardrail.policy)
            step('producing')
            batch = self.batch_executor(round_id, hypothesis, base)
            step('gate_auditing', plan_id=batch.delivery_report.plan_id, gpu_hours_synth=batch.gpu_hours_synth,
                 human_review_count=batch.human_review_count)
            incomplete = bool(batch.delivery_report.escalations or batch.delivery_report.totals.deficit)
            missing_export = not batch.train_jsonl_path or not Path(batch.train_jsonl_path).is_file()
            healthy = not (incomplete or missing_export)
            handoff('tier2_to_training', diagnostic=not healthy, batch=batch, delivery_ok=healthy)
            if incomplete:
                raise ValueError('Tier 2 batch escalated or incomplete')
            if missing_export:
                raise ValueError('missing batch export')
            step('training_candidate', manifest_snapshot_id=file_hash(batch.train_jsonl_path), train_job_id=round_id)
            trained = self.train_runner.train(run_id=round_id, base_checkpoint=base, output_dir=output_dir,
                                              train_jsonl_path=batch.train_jsonl_path,
                                              export_receipt_path=batch.export_receipt_path)
            step('evaluating_dev', gpu_hours_train=trained.gpu_hours)
            handoff('training_to_eval', trained=trained)
            evaluate = partial(self.eval_runner.evaluate, manifest_path=manifest, purpose='dev_select')
            baseline = evaluate(checkpoint=base)
            candidate = evaluate(checkpoint=trained.output_checkpoint)
            step('adjudicating', eval_report_id=content_hash([baseline.to_dict(), candidate.to_dict()]))
            policy = self.guardrail.policy
            policy = replace(policy, max_general_regression_abs=min(policy.max_general_regression_abs,
                                                                    hypothesis.max_general_regression_abs))
            promotion = evaluate_promotion(
                *_promotion_inputs(baseline, candidate, targets), ledger=self.ledger, policy=policy,
                blind_audit_far=batch.blind_audit_far, round_gpu_hours=batch.gpu_hours_synth + trained.gpu_hours,
                round_human_reviews=batch.human_review_count, n_bootstrap=n_bootstrap, seed=seed)
            summary = dict(target_domains=sorted(targets), baseline_domain_wer=baseline.domain_wer_map(),
                           candidate_domain_wer=candidate.domain_wer_map(), blind_audit_far=batch.blind_audit_far,
                           **promotion.to_dict())
            record = step(promotion.decision, eval_summary=summary, stop_reason=promotion.stop_reason,
                 promoted_checkpoint=trained.output_checkpoint if promotion.decision == 'promoted' else None)
        except Exception as exc:
            # Plugins may raise arbitrary exceptions. Keep the failure durable,
            # do not count it as a rollback, and let ledger write failures surface.
            record = step('round_aborted', stop_reason=f'{type(exc).__name__}: {exc}')
        # Both decisions and aborts are already durable: a summary cannot veto closure.
        try:
            handoff('round_summary', record=record, state=self.ledger.get_state(), batch=batch,
                    baseline=baseline, candidate=candidate, promotion=promotion, targets=targets, reports=reports)
        except Exception:
            logging.getLogger(__name__).exception('Could not report summary for round %s', round_id)
        closed = step('round_closed')
        return OrchestratedRoundResult(closed, hypothesis, batch, trained, baseline, candidate, promotion, tuple(reports))
