"""Regression tests for durable round control and Tier 1 adjudication."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tts_asr_agent import (
    BoundedLLMRoundScheduler, DeterministicRuleScheduler, DiagnosticSliceSummary,
    DiagnosticSnapshot, ExperimentLedger, GuardrailPolicy, GuardrailVerdict, HypothesisSpec, RoundPlanGuardrail,
    evaluate_promotion, query_confusion_pairs, query_diagnostic_slices, query_experiment_ledger,
    query_real_pool_inventory,
)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'experiment.db'
        self.ledger = ExperimentLedger(self.path, 'base')
        self.addCleanup(lambda: self.ledger.close())
        self.slice = DiagnosticSliceSummary('finance', 'dev', 'dry', None, 12, 4, 6, 100, 15,
                                            400, 25, 20, 10, 80, 5, 'minimal_pair_or_numeric', ())
        self.snapshot = DiagnosticSnapshot('base', 'diag', 'v1', 'v2', (self.slice,))
        self.spec = HypothesisSpec('h1', ('finance',), 'minimal_pair_or_numeric', ('acoustic', 'speaker'),
                                   'edit_minimal_pair', .02, .01, dict(real_anchor_share=.5,
                                   projected_gpu_hours=2, projected_human_reviews=1), (), 'rule', '1', 'hash')

    def decide(self, rid, decision, spec=None, **kwargs):
        self.ledger.start_round(rid, diagnostic_snapshot_id=self.snapshot.snapshot_id)
        for state in ('diagnosing', 'hypothesizing', 'plan_validating', 'plan_frozen', 'producing',
                      'gate_auditing', 'training_candidate', 'evaluating_dev', 'adjudicating'):
            self.ledger.transition(rid, state, hypothesis=spec if state == 'plan_validating' else None)
        self.ledger.transition(rid, decision, **kwargs)
        return self.ledger.transition(rid, 'round_closed')

    def test_lifecycle_checkpoint_counters_and_persistence(self):
        self.decide('a', 'rolled_back', self.spec)
        self.assertEqual(self.ledger.get_state()['consecutive_non_promotions'], 1)
        b = self.decide('b', 'promoted', self.spec, promoted_checkpoint='new', gpu_hours_train=3)
        self.assertEqual(b.parent_promoted_checkpoint, 'base')
        self.assertEqual(self.ledger.get_state()['consecutive_non_promotions'], 0)
        c = self.decide('c', 'rolled_back', gpu_hours_synth=1.5, human_review_count=2)
        self.assertEqual(c.parent_promoted_checkpoint, 'new')
        self.assertIsNotNone(c.closed_at)
        self.ledger.close()
        self.ledger = ExperimentLedger(self.path, 'ignored')
        self.assertEqual(self.ledger.get_round('c'), c)
        self.assertEqual(self.ledger.get_state(), dict(active_promoted_checkpoint='new', consecutive_non_promotions=1,
                                                       total_gpu_hours_used=4.5, total_human_reviews_used=2))
        self.assertEqual([r['round_id'] for r in query_experiment_ledger(self.ledger, last_n_rounds=2)], ['c', 'b'])
        match, = query_experiment_ledger(self.ledger, filter_slice='finance', last_n_rounds=1)
        self.assertEqual((match['round_id'], match['decision'], match['hypothesis']['hypothesis_id']), ('b', 'promoted', 'h1'))
        self.assertEqual(query_experiment_ledger(self.ledger, filter_slice='fin'), [])

    def test_illegal_transitions_and_revision_limit(self):
        self.ledger.start_round('r')

        def step(state):
            return self.ledger.transition('r', state)

        with self.assertRaises(ValueError):
            step('producing')
        self.assertEqual(self.ledger.get_round('r').state, 'round_init')
        step('diagnosing')
        step('hypothesizing')
        for count in range(1, 4):
            step('plan_validating')
            self.assertEqual(step('hypothesizing').revision_count, count)
        before = step('plan_validating')
        with self.assertRaises(ValueError):
            step('hypothesizing')
        self.assertEqual(self.ledger.get_round('r'), before)
        step('round_aborted')
        step('round_closed')
        self.assertEqual(self.ledger.get_state()['active_promoted_checkpoint'], 'base')
        with self.assertRaises(ValueError):
            step('round_aborted')

    def test_numeric_speaker_concentration_without_outlier_label(self):
        guard = RoundPlanGuardrail(GuardrailPolicy(max_top_speaker_share=.6))
        payload = self.slice.to_dict()
        self.assertNotEqual(payload['suspected_root_cause'], 'single_speaker_outlier')
        # Supply the optional aggregate at the diagnostic serialization boundary.
        for share, expected in ((.6, True), (.61, False)):
            with self.subTest(share=share), patch.object(
                DiagnosticSliceSummary, 'to_dict', return_value=dict(payload, top_speaker_share=share)
            ):
                verdict = guard.validate(self.spec, self.snapshot, self.ledger)
                self.assertEqual(verdict.passed, expected)

    def test_slice_and_plan_guardrails(self):
        guard = RoundPlanGuardrail()

        def verdict(spec=self.spec, **changes):
            snapshot = replace(self.snapshot, slices=(replace(self.slice, **changes),))
            return guard.validate(spec, snapshot, self.ledger)

        self.assertTrue(verdict().passed)
        for changes in [dict(sample_count=1), dict(speaker_count=1), dict(suspected_root_cause='single_speaker_outlier')]:
            with self.subTest(changes=changes):
                self.assertFalse(verdict(**changes).passed)
        for changes in [dict(target_slice_ids=('missing',)), dict(competing_causes_checked=()),
                        dict(competing_causes_checked=('speaker',)), dict(max_general_regression_abs=.1),
                        dict(single_intervention_axis='text_phenomenon+acoustic_channel')]:
            with self.subTest(changes=changes):
                self.assertFalse(verdict(replace(self.spec, **changes)).passed)
        self.ledger.start_round('aborted')
        self.ledger.transition('aborted', 'round_aborted', gpu_hours_train=999, human_review_count=999)
        for updates in [dict(real_anchor_share=.49, projected_gpu_hours=1), dict(projected_gpu_hours=2),
                        dict(projected_gpu_hours=1, projected_human_reviews=2)]:
            with self.subTest(updates=updates):
                self.assertFalse(verdict(replace(self.spec, quota_plan=self.spec.quota_plan | updates)).passed)
        self.assertTrue(verdict(replace(self.spec, quota_plan=self.spec.quota_plan | {'projected_gpu_hours': 1})).passed)

    def evaluate(self, edits=(1, 1), domain=None, **kwargs):
        # Many correlated utterances but only two independent recording groups.
        baseline = [dict(sample_id=str(i), cluster_group=str(i % 2), edits=4, reference_words=20)
                    for i in range(40)]
        candidate = [dict(row, edits=edits[int(row['cluster_group'])]) for row in reversed(baseline)]
        general = {'read': .2, 'conversation': .3}
        return evaluate_promotion(baseline, candidate, general, general if domain is None else domain,
                                  ledger=self.ledger, **kwargs)

    def test_bootstrap_significance_and_seed(self):
        good = self.evaluate(blind_audit_far=.03)
        self.assertEqual(good.decision, 'promoted')
        self.assertGreater(good.ci_low, 0)
        self.assertAlmostEqual(good.target_wer_delta, .15)
        self.assertFalse(good.should_stop)
        noisy = self.evaluate(edits=(0, 6), seed=75)
        self.assertEqual(noisy, self.evaluate(edits=(0, 6), seed=75))
        self.assertGreater(noisy.target_wer_delta, 0)
        self.assertEqual((noisy.ci_low, noisy.ci_high), (-.1, .2))
        self.assertEqual(noisy.decision, 'rolled_back')

    def test_redlines_and_stopping(self):
        regression = self.evaluate(domain={'read': .22, 'conversation': .2})
        self.assertEqual(regression.decision, 'rolled_back')
        self.assertIn('general_regression', regression.reasons)
        gate = self.evaluate(blind_audit_far=.06)
        self.assertEqual((gate.decision, gate.should_stop, gate.stop_reason), ('rolled_back', True, 'gate_miscalibrated'))
        self.decide('previous', 'rolled_back', gpu_hours_train=998, human_review_count=999)
        for options, reason in [(dict(edits=(0, 6)), 'patience_exceeded'),
                                (dict(round_gpu_hours=2), 'budget_exhausted'),
                                (dict(round_human_reviews=1), 'budget_exhausted'),
                                (dict(round_gpu_hours=1, policy=GuardrailPolicy(min_gain_per_gpu_hour=.2)),
                                 'marginal_gain_below_floor')]:
            with self.subTest(reason=reason):
                result = self.evaluate(**options)
                self.assertEqual((result.should_stop, result.stop_reason), (True, reason))

    def test_schedulers_share_evidence_and_retry(self):
        pool = [dict(speaker_id='s1', recording_id='r1')]
        snapshot = replace(self.snapshot, slices=(replace(self.slice, slice_id='outlier', word_errors=50,
                                                          suspected_root_cause='single_speaker_outlier'), self.slice))
        expected = dict(query_diagnostic_slices=[s.to_dict() for s in query_diagnostic_slices(snapshot)],
                        query_confusion_pairs={s.slice_id: list(query_confusion_pairs(snapshot, s.slice_id)) for s in snapshot.slices},
                        query_real_pool_inventory=query_real_pool_inventory(pool), query_experiment_ledger=[])
        rule = DeterministicRuleScheduler().propose(snapshot, self.ledger, pool)
        self.assertEqual((rule.planner_kind, rule.single_intervention_axis, rule.target_slice_ids),
                         ('deterministic_rule', 'edit_minimal_pair', ('finance',)))
        self.assertEqual({e['tool']: e['result_hash'] for e in rule.evidence_tool_calls},
                         {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest() for k, v in expected.items()})
        feedback = []

        def proposer(context, violations):
            self.assertEqual(context, expected)
            context.clear()  # A provider cannot mutate the next attempt's evidence.
            feedback.append(violations)
            data = self.spec.to_dict()
            if len(feedback) == 1:
                data['single_intervention_axis'] = 'all'
            return data, 'provider-v2', 'prompt-sha'

        llm = BoundedLLMRoundScheduler(proposer).propose(snapshot, self.ledger, pool)
        self.assertEqual(feedback, [(), ('invalid single_intervention_axis',)])
        self.assertEqual(llm.evidence_tool_calls, rule.evidence_tool_calls)
        self.assertEqual((llm.planner_kind, llm.planner_version, llm.prompt_hash), ('bounded_llm', 'provider-v2', 'prompt-sha'))
        self.assertEqual(query_experiment_ledger(self.ledger), [])

    def test_schedulers_fail_closed(self):
        for result in [None, ({}, 'v', 'p'), (replace(self.spec, target_slice_ids=('unknown',)).to_dict(), 'v', 'p')]:
            with self.subTest(result=result):
                provider = Mock(return_value=result)
                with self.assertRaisesRegex(ValueError, 'revision limit exhausted'):
                    BoundedLLMRoundScheduler(provider).propose(self.snapshot, self.ledger)
                self.assertEqual(provider.call_count, 4)  # initial proposal plus at most three revisions
        with self.assertRaises(ValueError):
            DeterministicRuleScheduler().propose(self.snapshot, self.ledger, quota_plan={})

    def test_revision_and_cluster_policy_bounds(self):
        for limit in (4, -1, True, 2.0):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    GuardrailPolicy(max_revisions=limit)
                with self.assertRaises(ValueError):
                    ExperimentLedger(self.path, max_revisions=limit)
        for minimum in (1, 0, True, 2.0):
            with self.assertRaises(ValueError):
                GuardrailPolicy(min_bootstrap_clusters=minimum)

    def test_bootstrap_requires_independent_clusters(self):
        rows = [dict(sample_id=str(i), cluster_group='one', reference_words=10, edits=5) for i in range(6)]
        general = {'read': .1}
        one = evaluate_promotion(rows, [dict(r, edits=0) for r in rows], general, general, ledger=self.ledger)
        two = self.evaluate(policy=GuardrailPolicy(min_bootstrap_clusters=3))
        for result in (one, two):
            self.assertGreater(result.target_wer_delta, 0)
            self.assertEqual(result.decision, 'rolled_back')
            self.assertIn('insufficient_bootstrap_clusters', result.reasons)
            self.assertEqual((result.ci_low, result.ci_high), (None, None))

    def test_malformed_plan_evidence_and_budgets_return_violations(self):
        guard = RoundPlanGuardrail()
        def check(spec=self.spec, snapshot=self.snapshot, ledger=self.ledger):
            verdict = guard.validate(spec, snapshot, ledger)
            self.assertFalse(verdict.passed)
            self.assertTrue(verdict.violations)
        check(spec={})
        check(snapshot=None)
        check(ledger=None)
        for updates in ({'target_slice_ids': True}, {'quota_plan': {}}, {'evidence_tool_calls': (None,)},
                        {'expected_metric_delta': float('inf')}, {'max_general_regression_abs': False}):
            check(spec=replace(self.spec, **updates))
        for bad in (None, {}, {'total_gpu_hours_used': False, 'total_human_reviews_used': 1},
                    {'total_gpu_hours_used': float('nan'), 'total_human_reviews_used': 0}):
            ledger = Mock()
            ledger.get_state.return_value = bad
            check(ledger=ledger)
        data = self.slice.to_dict()
        for bad in ({}, None, dict(data, sample_count=True), dict(data, speaker_count='3'),
                    dict(data, top_speaker_share=float('nan'))):
            with patch.object(DiagnosticSliceSummary, 'to_dict', return_value=bad):
                check()

    def test_unrepresentable_ledger_gpu_hours(self):
        ledger = Mock()
        ledger.get_state.return_value = dict(self.ledger.get_state(), total_gpu_hours_used=10**400)
        verdict = RoundPlanGuardrail().validate(self.spec, self.snapshot, ledger)
        self.assertIsInstance(verdict, GuardrailVerdict)
        self.assertFalse(verdict.passed)
        self.assertIn('invalid ledger budget summary', verdict.violations)
