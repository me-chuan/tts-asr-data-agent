"""Tier 1 experiment control. WERs and their deltas are fractions."""
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import random
import sqlite3
from typing import Any

from .diagnostics import DiagnosticSnapshot, query_confusion_pairs, query_diagnostic_slices, query_real_pool_inventory


MAX_PLAN_REVISIONS = 3


class _Record:
    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class HypothesisSpec(_Record):
    hypothesis_id: str
    target_slice_ids: tuple[str, ...]
    suspected_root_cause: str
    competing_causes_checked: tuple[str, ...]
    single_intervention_axis: str
    expected_metric_delta: float
    max_general_regression_abs: float
    quota_plan: dict[str, Any]
    evidence_tool_calls: tuple[dict[str, Any], ...]
    planner_kind: str
    planner_version: str
    prompt_hash: str


def _now():
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class RoundRecord(_Record):
    round_id: str
    parent_promoted_checkpoint: str
    state: str
    diagnostic_snapshot_id: str | None = None
    hypothesis_id: str | None = None
    plan_id: str | None = None
    manifest_snapshot_id: str | None = None
    train_job_id: str | None = None
    eval_report_id: str | None = None
    decision: str | None = None
    stop_reason: str | None = None
    revision_count: int = 0
    gpu_hours_synth: float = 0.0
    gpu_hours_train: float = 0.0
    human_review_count: int = 0
    eval_summary: dict = field(default_factory=dict)
    created_at: str = field(default_factory=_now)
    closed_at: str | None = None


def _number(x):
    if type(x) not in (float, int):
        return False
    try:
        return 0 <= float(x) < math.inf
    except OverflowError:
        return False


def _count(x):
    return type(x) is int and x >= 0


@dataclass(frozen=True)
class GuardrailPolicy(_Record):
    min_support: int = 2
    min_speakers: int = 2
    min_real_anchor_share: float = 0.5
    max_total_gpu_hours: float = 1000.0
    max_human_reviews: int = 1000
    max_general_regression_ceiling: float = 0.01
    min_effect_size: float = 0.005
    max_general_regression_abs: float = 0.01
    max_false_accept_rate: float = 0.05
    patience: int = 2
    min_gain_per_gpu_hour: float = 0.0
    max_revisions: int = MAX_PLAN_REVISIONS
    max_top_speaker_share: float = 0.80

    min_bootstrap_clusters: int = 2

    def __post_init__(self):
        if (not all(_number(v) for v in self.to_dict().values()) or
                not all(_count(v) for v in (self.min_support, self.min_speakers, self.max_human_reviews,
                                             self.patience, self.max_revisions)) or
                self.max_revisions > MAX_PLAN_REVISIONS or not _count(self.min_bootstrap_clusters) or
                self.min_bootstrap_clusters < 2 or not self.patience or max(self.min_real_anchor_share, self.max_false_accept_rate, self.max_top_speaker_share) > 1):
            raise ValueError('invalid guardrail policy')


@dataclass(frozen=True)
class GuardrailVerdict(_Record):
    passed: bool
    violations: tuple[str, ...]


@dataclass(frozen=True)
class PromotionOutcome(_Record):
    decision: str
    target_wer_delta: float
    ci_low: float | None
    ci_high: float | None
    max_observed_general_regression: float
    reasons: tuple[str, ...]
    should_stop: bool
    stop_reason: str | None


_DECISIONS = ('promoted', 'rolled_back', 'round_aborted')
_NEXT = {
    'round_init': ('diagnosing',), 'diagnosing': ('hypothesizing',),
    'hypothesizing': ('plan_validating',), 'plan_validating': ('hypothesizing', 'plan_frozen'),
    'plan_frozen': ('producing',), 'producing': ('gate_auditing',),
    'gate_auditing': ('training_candidate',), 'training_candidate': ('evaluating_dev',),
    'evaluating_dev': ('adjudicating',), 'adjudicating': _DECISIONS,
}
_TRANSITIONS = {s: set(dest) | {'round_aborted'} for s, dest in _NEXT.items()}
_TRANSITIONS.update({s: {'round_closed'} for s in _DECISIONS})


def _dump(record):
    return json.dumps(record.to_dict(), allow_nan=False, sort_keys=True)


class ExperimentLedger:
    """One open round per experiment. Costs are booked once, at its decision."""

    def __init__(self, path, initial_checkpoint='baseline', *, max_revisions=MAX_PLAN_REVISIONS):
        if not _count(max_revisions) or max_revisions > MAX_PLAN_REVISIONS:
            raise ValueError('invalid revision limit')
        self.max_revisions = max_revisions
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute('PRAGMA journal_mode=WAL')
        with self._write() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS experiment_state (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), active_promoted_checkpoint TEXT NOT NULL,
                consecutive_non_promotions INTEGER NOT NULL, total_gpu_hours_used REAL NOT NULL,
                total_human_reviews_used INTEGER NOT NULL)''')
            db.execute('INSERT OR IGNORE INTO experiment_state VALUES (1, ?, 0, 0, 0)', (initial_checkpoint,))
            db.execute('CREATE TABLE IF NOT EXISTS hypotheses (hypothesis_id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
            db.execute('''CREATE TABLE IF NOT EXISTS experiment_rounds (
                round_id TEXT PRIMARY KEY, state TEXT NOT NULL, hypothesis_id TEXT, payload TEXT NOT NULL)''')

    @contextmanager
    def _write(self):
        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            yield self._db

    def close(self):
        self._db.close()

    def get_state(self):
        state = dict(self._db.execute('SELECT * FROM experiment_state').fetchone())
        del state['singleton']
        return state

    def get_round(self, round_id):
        row = self._db.execute('SELECT payload FROM experiment_rounds WHERE round_id=?', (round_id,)).fetchone()
        if not row:
            raise ValueError('unknown round')
        return RoundRecord(**json.loads(row[0]))

    def start_round(self, round_id, *, diagnostic_snapshot_id=None):
        with self._write() as db:
            if db.execute("SELECT 1 FROM experiment_rounds WHERE state != 'round_closed'").fetchone():
                raise ValueError('another round is open')
            record = RoundRecord(round_id, self.get_state()['active_promoted_checkpoint'], 'round_init',
                                 diagnostic_snapshot_id=diagnostic_snapshot_id)
            db.execute('INSERT INTO experiment_rounds VALUES (?, ?, NULL, ?)', (round_id, record.state, _dump(record)))
            return record

    def transition(self, round_id, state, *, promoted_checkpoint=None, hypothesis=None, **updates):
        """Advance and attach evidence atomically; costs supplied here are round totals."""
        with self._write() as db:
            old = self.get_round(round_id)
            if state not in _TRANSITIONS.get(old.state, ()):
                raise ValueError(f'illegal transition {old.state} -> {state}')
            writable = {'diagnostic_snapshot_id', 'plan_id', 'manifest_snapshot_id', 'train_job_id',
                        'eval_report_id', 'stop_reason', 'gpu_hours_synth', 'gpu_hours_train',
                        'human_review_count', 'eval_summary'}
            if updates.keys() - writable or (state == 'round_closed' and updates):
                raise ValueError('invalid round metadata update')
            record = replace(old, state=state, **updates)
            if not (_number(record.gpu_hours_train) and _number(record.gpu_hours_synth) and
                    _count(record.human_review_count)):
                raise ValueError('invalid round costs')
            if (promoted_checkpoint is not None) != (state == 'promoted') or promoted_checkpoint == '':
                raise ValueError('provide checkpoint only for promotion')
            if hypothesis is not None:
                if state != 'plan_validating':
                    raise ValueError('submit hypothesis on entering plan validation')
                payload = _dump(hypothesis)
                db.execute('INSERT OR IGNORE INTO hypotheses VALUES (?, ?)', (hypothesis.hypothesis_id, payload))
                if db.execute('SELECT payload FROM hypotheses WHERE hypothesis_id=?',
                              (hypothesis.hypothesis_id,)).fetchone()[0] != payload:
                    raise ValueError('hypothesis ID conflict')
                record = replace(record, hypothesis_id=hypothesis.hypothesis_id)
            if old.state == 'plan_validating' and state == 'hypothesizing':
                if old.revision_count >= self.max_revisions:
                    raise ValueError('revision cap exceeded')
                record = replace(record, revision_count=old.revision_count + 1)
            if state in _DECISIONS:
                record = replace(record, decision=state)
                db.execute('''UPDATE experiment_state SET
                    total_gpu_hours_used=total_gpu_hours_used+?, total_human_reviews_used=total_human_reviews_used+?,
                    active_promoted_checkpoint=coalesce(?,active_promoted_checkpoint),
                    consecutive_non_promotions=CASE ? WHEN 'promoted' THEN 0 WHEN 'rolled_back' THEN
                        consecutive_non_promotions+1 ELSE consecutive_non_promotions END''',
                           (record.gpu_hours_synth + record.gpu_hours_train, record.human_review_count,
                            promoted_checkpoint, state))
            if state == 'round_closed':
                record = replace(record, closed_at=_now())
            db.execute('UPDATE experiment_rounds SET state=?, hypothesis_id=?, payload=? WHERE round_id=?',
                       (state, record.hypothesis_id, _dump(record), round_id))
            return record


def query_experiment_ledger(ledger, *, last_n_rounds: int = 10, filter_slice: str | None = None) -> list[dict[str, Any]]:
    if not _count(last_n_rounds):
        raise ValueError('invalid history limit')
    sql = '''SELECT r.payload,h.payload FROM experiment_rounds r
             LEFT JOIN hypotheses h USING(hypothesis_id)'''
    args = []
    if filter_slice is not None:
        sql += " WHERE EXISTS (SELECT 1 FROM json_each(h.payload,'$.target_slice_ids') WHERE value=?)"
        args.append(filter_slice)
    rows = ledger._db.execute(sql + ' ORDER BY r.rowid DESC LIMIT ?', (*args, last_n_rounds))
    return [dict(json.loads(r), hypothesis=json.loads(h) if h else None) for r, h in rows]


_AXIS_BY_CAUSE = {'minimal_pair_or_numeric': 'edit_minimal_pair',
                  'unstressed_function_word_deletion': 'edit_minimal_pair',
                  'lexical_or_domain_oov': 'text_phenomenon',
                  'acoustic_degradation': 'acoustic_channel',
                  'speaker_accent': 'speaker_accent', 'mixed_or_moderate': 'mixing_ratio'}


def _valid_slice(s):
    return (isinstance(s, dict) and _labels((s.get('slice_id'), s.get('suspected_root_cause'))) and
            _count(s.get('sample_count')) and _count(s.get('speaker_count')) and
            ('top_speaker_share' not in s or (_number(s['top_speaker_share']) and s['top_speaker_share'] <= 1)))


def _eligible(s, policy):
    # Older diagnostic snapshots identify outliers by root cause only.
    if not _valid_slice(s):
        return False
    share = s.get('top_speaker_share')
    return ((share is None or (_number(share) and share <= policy.max_top_speaker_share)) and
            s['suspected_root_cause'] != 'single_speaker_outlier' and
            s['sample_count'] >= policy.min_support and s['speaker_count'] >= policy.min_speakers)


def _labels(values):
    return isinstance(values, tuple) and bool(values) and all(isinstance(v, str) and v.strip() for v in values)


class RoundPlanGuardrail:
    """Validate a proposed quota against completed costs, without mutating the ledger."""

    def __init__(self, policy=GuardrailPolicy()):
        self.policy = policy

    def validate(self, spec, snapshot, ledger):
        p = self.policy
        violations = []
        if not isinstance(spec, HypothesisSpec):
            return GuardrailVerdict(False, ('invalid hypothesis spec',))
        if not isinstance(snapshot, DiagnosticSnapshot):
            return GuardrailVerdict(False, ('invalid diagnostic snapshot',))
        slices = {}
        for summary in snapshot.slices:
            data = summary.to_dict()
            if not _valid_slice(data) or data['slice_id'] != summary.slice_id or summary.slice_id in slices:
                return GuardrailVerdict(False, ('invalid diagnostic slice',))
            slices[summary.slice_id] = data
        if not isinstance(spec.evidence_tool_calls, tuple) or not all(
                isinstance(e, dict) and _labels((e.get('tool'), e.get('result_hash'))) for e in spec.evidence_tool_calls):
            violations.append('invalid evidence_tool_calls')
        if not _labels(spec.target_slice_ids):
            violations.append('missing target slices')
        else:
            for sid in spec.target_slice_ids:
                if sid not in slices or not _eligible(slices[sid], p):
                    violations.append(f'unknown or ineligible slice: {sid}')
        if spec.single_intervention_axis not in _AXIS_BY_CAUSE.values():
            violations.append('invalid single_intervention_axis')
        if not _labels(spec.competing_causes_checked) or len(set(spec.competing_causes_checked)) < 2:
            violations.append('missing competing causes')
        if not _labels((spec.hypothesis_id, spec.suspected_root_cause, spec.planner_kind,
                        spec.planner_version, spec.prompt_hash)) or not _number(spec.expected_metric_delta):
            violations.append('invalid hypothesis metadata')
        if not _number(spec.max_general_regression_abs) or spec.max_general_regression_abs > p.max_general_regression_ceiling:
            violations.append('invalid general regression redline')
        quota = spec.quota_plan if isinstance(spec.quota_plan, dict) else {}
        share = quota.get('real_anchor_share')
        if not _number(share) or not p.min_real_anchor_share <= share <= 1:
            violations.append('invalid real_anchor_share')
        get_state = getattr(ledger, 'get_state', None)
        state = get_state() if callable(get_state) else None
        if not isinstance(state, dict) or not _number(state.get('total_gpu_hours_used')) or not _count(
                state.get('total_human_reviews_used')):
            return GuardrailVerdict(False, (*violations, 'invalid ledger budget summary'))
        gpu = quota.get('projected_gpu_hours')
        if not _number(gpu) or gpu > p.max_total_gpu_hours - state['total_gpu_hours_used']:
            violations.append('invalid or over-budget projected_gpu_hours')
        reviews = quota.get('projected_human_reviews')
        if not _count(reviews) or reviews + state['total_human_reviews_used'] > p.max_human_reviews:
            violations.append('invalid or over-budget projected_human_reviews')
        return GuardrailVerdict(not violations, tuple(violations))


def _paired_cluster_bootstrap(baseline, candidate, n_bootstrap, seed, min_clusters):
    def index(rows):
        result = {}
        for row in rows:
            sid, group, words, edits = (row[k] for k in ('sample_id', 'cluster_group', 'reference_words', 'edits'))
            if (not _labels((sid, group)) or sid in result or not _count(words) or not words or not _count(edits)):
                raise ValueError('invalid or duplicate utterance')
            result[sid] = (group, words, edits)
        return result

    b, c = index(baseline), index(candidate)
    if not b or b.keys() != c.keys() or not _count(n_bootstrap) or not n_bootstrap:
        raise ValueError('paired utterances and positive bootstrap count required')
    groups = defaultdict(lambda: [0, 0])
    for sid, (group, words, edits) in b.items():
        if c[sid][:2] != (group, words):
            raise ValueError('paired references or clusters differ')
        groups[group][0] += edits - c[sid][2]
        groups[group][1] += words

    def delta(sample):
        changes, words = zip(*sample)
        return sum(changes) / sum(words)

    population = [groups[k] for k in sorted(groups)]
    if len(population) < min_clusters:
        return delta(population), None, None
    rng = random.Random(seed)
    draws = sorted(delta(rng.choices(population, k=len(population))) for _ in range(n_bootstrap))
    # Empirical inverse CDF at the two tails of a two-sided 95% interval.
    return delta(population), draws[math.ceil(.025*n_bootstrap)-1], draws[math.ceil(.975*n_bootstrap)-1]


def evaluate_promotion(baseline, candidate, baseline_domain_wer, candidate_domain_wer, *, ledger,
                       policy=GuardrailPolicy(), blind_audit_far=None, round_gpu_hours=0.0,
                       round_human_reviews=0, n_bootstrap=1000, seed=42):
    """Adjudicate before booking this round. Domain maps cover the same non-target domains."""
    if (not baseline_domain_wer or baseline_domain_wer.keys() != candidate_domain_wer.keys() or
            not all(_number(w) for d in (baseline_domain_wer, candidate_domain_wer) for w in d.values())):
        raise ValueError('invalid or mismatched domain WERs')
    if (not _number(round_gpu_hours) or not _count(round_human_reviews) or
            blind_audit_far is not None and (not _number(blind_audit_far) or blind_audit_far > 1)):
        raise ValueError('invalid round cost or FAR')
    delta, low, high = _paired_cluster_bootstrap(baseline, candidate, n_bootstrap, seed, policy.min_bootstrap_clusters)
    regressions = [candidate_domain_wer[k] - v for k, v in baseline_domain_wer.items()]
    worst = max(0., max(regressions), sum(regressions)/len(regressions))
    reasons = []
    if delta < policy.min_effect_size:
        reasons.append('insufficient_effect')
    if low is None:
        reasons.append('insufficient_bootstrap_clusters')
    elif low <= 0:
        reasons.append('non_significant')
    if worst > policy.max_general_regression_abs and not math.isclose(worst, policy.max_general_regression_abs, rel_tol=1e-14):
        reasons.append('general_regression')
    bad_gate = blind_audit_far is not None and blind_audit_far > policy.max_false_accept_rate
    if bad_gate:
        reasons.append('blind_audit_far_exceeded')
    state = ledger.get_state()
    stop = None
    if bad_gate:
        stop = 'gate_miscalibrated'
    elif (state['total_gpu_hours_used'] + round_gpu_hours >= policy.max_total_gpu_hours or
          state['total_human_reviews_used'] + round_human_reviews >= policy.max_human_reviews):
        stop = 'budget_exhausted'
    elif reasons and state['consecutive_non_promotions'] + 1 >= policy.patience:
        stop = 'patience_exceeded'
    elif round_gpu_hours and delta / round_gpu_hours < policy.min_gain_per_gpu_hour:
        stop = 'marginal_gain_below_floor'
    return PromotionOutcome('rolled_back' if reasons else 'promoted', delta, low, high, worst,
                            tuple(reasons), stop is not None, stop)


def _context(snapshot, ledger, real_pool):
    slices = query_diagnostic_slices(snapshot)
    return {'query_diagnostic_slices': [s.to_dict() for s in slices],
            'query_confusion_pairs': {s.slice_id: [p.to_dict() for p in query_confusion_pairs(snapshot, s.slice_id)]
                                      for s in slices},
            'query_real_pool_inventory': query_real_pool_inventory(real_pool),
            'query_experiment_ledger': query_experiment_ledger(ledger)}


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _evidence(context):
    return tuple({'tool': name, 'result_hash': _digest(payload)} for name, payload in context.items())


class DeterministicRuleScheduler:
    def __init__(self, policy=GuardrailPolicy()):
        self.guardrail = RoundPlanGuardrail(policy)

    def propose(self, snapshot, ledger, real_pool=(), *, quota_plan=None):
        context = _context(snapshot, ledger, real_pool)
        p = self.guardrail.policy
        eligible = [s for s in context['query_diagnostic_slices'] if _eligible(s, p) and s['reference_words']]
        if not eligible:
            raise ValueError('no eligible slice')
        top = min(eligible, key=lambda s: (-s['word_errors']/s['reference_words'], s['slice_id']))
        cause = top['suspected_root_cause']
        axis = _AXIS_BY_CAUSE[cause]
        if quota_plan is None:
            quota_plan = dict(real_anchor_share=p.min_real_anchor_share, projected_gpu_hours=1., projected_human_reviews=1)
        fingerprint = _digest([context, quota_plan, p.to_dict()])
        alternative = 'lexical_or_domain_oov' if cause == 'acoustic_degradation' else 'acoustic_degradation'
        spec = HypothesisSpec('rule-' + fingerprint, (top['slice_id'],), cause, ('single_speaker_outlier', alternative), axis,
                              p.min_effect_size, min(p.max_general_regression_abs, p.max_general_regression_ceiling),
                              deepcopy(quota_plan), _evidence(context), 'deterministic_rule', '1', fingerprint)
        verdict = self.guardrail.validate(spec, snapshot, ledger)
        if not verdict.passed:
            raise ValueError('; '.join(verdict.violations))
        return spec


class BoundedLLMRoundScheduler:
    def __init__(self, proposer, policy=GuardrailPolicy()):
        self.proposer = proposer
        self.guardrail = RoundPlanGuardrail(policy)

    def propose(self, snapshot, ledger, real_pool=()):
        context = _context(snapshot, ledger, real_pool)
        violations = ()
        for _ in range(1 + self.guardrail.policy.max_revisions):
            result = self.proposer(deepcopy(context), violations)
            try:
                proposal, version, prompt_hash = result
                data = deepcopy(proposal)
                for key in ('target_slice_ids', 'competing_causes_checked'):
                    if not isinstance(data[key], (list, tuple)):
                        raise ValueError(f'{key} must be an array')
                    data[key] = tuple(data[key])
                data.update(planner_kind='bounded_llm', planner_version=version, prompt_hash=prompt_hash,
                            evidence_tool_calls=_evidence(context))
                spec = HypothesisSpec(**data)
            except (ValueError, TypeError, KeyError) as exc:
                violations = (f'invalid proposal: {exc}',)
                continue
            verdict = self.guardrail.validate(spec, snapshot, ledger)
            if verdict.passed:
                return spec
            violations = verdict.violations
        raise ValueError('revision limit exhausted: ' + '; '.join(violations))
