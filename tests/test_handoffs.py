"""Handoff decisions, durable operator reports and their ledger boundaries."""
import errno
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tts_asr_agent import (
    HANDOFF_STAGES, BatchExportBundle, CellDeliverySummary, DeliveryReport,
    DeterministicRuleScheduler, DiagnosticSliceSummary, DiagnosticSnapshot,
    EscalationMemo, ExperimentLedger, ExperimentOrchestrator, HandoffDecision,
    HandoffPolicy, HandoffRejectedError, HandoffReport, ReportWriterHandoffHook, TrainRunResult,
    score_openasr_predictions,
)

PLAN, DELIVERY, TRAIN, SUMMARY = HANDOFF_STAGES


class HandoffContractTests(unittest.TestCase):
    def test_policy_presets_and_partial_mapping(self):
        self.assertEqual(HandoffPolicy.observe_all().stage_modes, dict.fromkeys(HANDOFF_STAGES, 'observe'))
        self.assertEqual(HandoffPolicy.round1_default().stage_modes,
                         {PLAN: 'gate', DELIVERY: 'gate', TRAIN: 'observe', SUMMARY: 'observe'})
        modes = {TRAIN: 'gate'}
        policy = HandoffPolicy(modes)
        modes.clear()
        self.assertEqual(policy.mode_for(TRAIN), 'gate')
        self.assertEqual(policy.mode_for(PLAN), 'observe')

    def test_invalid_policy(self):
        for modes in ({'unknown': 'observe'}, {TRAIN: 'unknown'}, {TRAIN: True}, {SUMMARY: 'gate'}):
            with self.subTest(modes=modes), self.assertRaises(ValueError):
                HandoffPolicy(modes)
        with self.assertRaises(ValueError):
            HandoffPolicy().mode_for('unknown')

    def test_decision_fields_and_defensive_copy(self):
        metadata = {'votes': [1]}
        decision = HandoffDecision('approve', 'verified', 'operator', metadata)
        metadata['votes'].append(2)
        self.assertEqual(decision.to_dict(), dict(action='approve', reason='verified', reviewer='operator',
                                                  metadata={'votes': [1]}))
        self.assertEqual(HandoffDecision('approve').reason, '')
        self.assertEqual(HandoffDecision('reject', 'bad plan').reason, 'bad plan')
        for reason in ('', '   '):
            self.assertTrue(HandoffDecision('reject', reason).reason.strip())
        self.assertTrue(HandoffDecision('reject').reason)

    def test_invalid_decision(self):
        for action in ('yes', True, False, 1, None):
            with self.subTest(action=action), self.assertRaises(ValueError):
                HandoffDecision(action)
        for kwargs in ({'reason': 1}, {'reviewer': False}, {'metadata': []},
                       {'metadata': {'bad': object()}}, {'metadata': {'bad': float('nan')}}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                HandoffDecision('approve', **kwargs)


class ReportWriterTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'reports'
        self.report = HandoffReport('run', PLAN, 'gate', '2025-01-01T00:00:00Z', {}, '# Plan\n')
        self.json_path = self.root / 'run/01_tier1_to_tier2.json'

    def test_rejects_unsafe_paths(self):
        writer = ReportWriterHandoffHook(self.root)
        for rid in ('C:run', '.', '..', '../escape', 'a/b', 'a\\b', '', '\0'):
            with self.subTest(rid=rid), self.assertRaises(ValueError):
                writer.on_handoff(replace(self.report, round_id=rid))
        self.assertFalse(self.root.exists())
        self.root.mkdir()
        (self.root / 'alias').symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaises(OSError) as caught:
            writer.on_handoff(replace(self.report, round_id='alias'))
        self.assertIn(caught.exception.errno, (errno.ELOOP, errno.ENOTDIR))

    def test_both_files_readable_before_approver_and_final_decision_saved(self):
        for action in ('approve', 'reject'):
            with self.subTest(action=action):
                decision = HandoffDecision(action, 'operator reviewed', 'reviewer', {'n': 1})
                def review(report):
                    self.assertEqual(Path(report.markdown_path).read_text(), report.markdown)
                    initial = json.loads(Path(report.json_path).read_text())
                    self.assertIsNone(initial['decision'])
                    self.assertEqual(initial, report.to_dict())
                    return decision
                got = ReportWriterHandoffHook(self.root, approver=review).on_handoff(self.report)
                self.assertEqual(got, decision)
                self.assertEqual(json.loads(self.json_path.read_text())['decision'], decision.to_dict())

    def test_invalid_or_missing_approver(self):
        for approver in (None, lambda r: None, lambda r: 'approve', lambda r: {'action': 'approve'}):
            with self.subTest(approver=approver):
                got = ReportWriterHandoffHook(self.root, approver=approver).on_handoff(self.report)
                self.assertEqual((got.action, got.reason), ('reject', 'gate_missing_or_invalid_decision'))
                self.assertEqual(json.loads(self.json_path.read_text())['decision'], got.to_dict())

    def test_observer_cannot_veto(self):
        observer = Mock(return_value=HandoffDecision('reject'))
        approver = Mock()
        writer = ReportWriterHandoffHook(self.root, observer=observer, approver=approver)
        got = writer.on_handoff(replace(self.report, mode='observe'))
        observer.assert_called_once()
        approver.assert_not_called()
        self.assertEqual(got, HandoffDecision('approve', 'observe_auto_approve', 'system'))
        self.assertEqual(json.loads(self.json_path.read_text())['decision'], got.to_dict())

    def test_failed_decision_replace_preserves_complete_initial_json(self):
        real_replace = os.replace
        writer = ReportWriterHandoffHook(self.root, approver=lambda r: HandoffDecision('approve'))
        def fail_final(src, dst, **fds):
            if dst == self.json_path.name and self.json_path.exists():
                raise OSError('decision replace failed')
            real_replace(src, dst, **fds)
        with patch('tts_asr_agent.handoffs.os.replace', side_effect=fail_final), self.assertRaises(OSError):
            writer.on_handoff(self.report)
        self.assertIsNone(json.loads(self.json_path.read_text())['decision'])
        self.assertEqual(set(self.json_path.parent.iterdir()), {self.json_path, self.json_path.with_suffix('.md')})


class OrchestratorHandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ledger = ExperimentLedger(':memory:', initial_checkpoint='base')
        self.addCleanup(self.ledger.close)
        sl = DiagnosticSliceSummary('slice', 'finance', 'dry', None, 12, 4, 6, 100, 15, 400, 25,
                                    20, 10, 80, 5, 'minimal_pair_or_numeric', ())
        self.snapshot = DiagnosticSnapshot('base', 'diag', 'v1', 'v2', (sl,))
        manifest = self.root / 'train.jsonl'
        manifest.write_text('{}\n')
        receipt = manifest.with_suffix('.export_receipt.json')
        receipt.write_text(json.dumps({'total_rows': 1, 'split': 'train', 'split_checked': True}))
        totals = CellDeliverySummary(planned=1, uniquely_committed=1)
        delivery = DeliveryReport('dataset', 'plan', {'cell': totals}, totals, [])
        self.batch = Mock(return_value=BatchExportBundle(delivery, manifest, receipt, .5, 2, .01))
        self.train = Mock()
        self.train.train.return_value = TrainRunResult('run', 'base', 'candidate', str(manifest), str(receipt),
                                                      'TRAINING_COMPLETE.json', 24., 2.5, 2, 'digest', {})
        self.eval = Mock(split_registry=None, allow_unverified_split=True)
        self.domains = ['finance', *(f'domain{i}' for i in range(8))]
        def evaluate(*, checkpoint, manifest_path, purpose):
            rows = [dict(id=str(i), domain=d, reference='hello',
                         hypothesis='wrong' if d == 'finance' and checkpoint == 'base' else 'hello')
                    for i, d in enumerate(['finance', *self.domains])]
            return score_openasr_predictions(rows, checkpoint=checkpoint, manifest_path=manifest_path, purpose=purpose)
        self.eval.evaluate.side_effect = evaluate
        self.dev = self.root / 'exp10_dev.jsonl'
        self.dev.touch()
        self.report_root = self.root / 'reports'
        self.approver = Mock(return_value=HandoffDecision('approve', 'reviewed', 'operator'))
        self.observer = Mock(return_value=HandoffDecision('reject'))
        self.writer = ReportWriterHandoffHook(self.report_root, approver=self.approver, observer=self.observer)

    def run_round(self, hook, policy=None, rid='run'):
        orchestrator = ExperimentOrchestrator(self.ledger, DeterministicRuleScheduler(), self.batch,
                                              self.train, self.eval, handoff_hook=hook, handoff_policy=policy)
        return orchestrator.run_round(round_id=rid, snapshot=self.snapshot, dev_manifest_path=self.dev,
                                      output_dir=self.root / 'train', n_bootstrap=20)

    def assert_reports(self, result, *stages):
        rid = result.round_record.round_id
        self.assertEqual([r.stage for r in result.handoff_reports], list(stages))
        expected_files = set()
        for stage, report in zip(stages, result.handoff_reports):
            stem = f'{HANDOFF_STAGES.index(stage) + 1:02}_{stage}'
            md = self.report_root / rid / (stem + '.md')
            jp = md.with_suffix('.json')
            expected_files.update([jp, md])
            self.assertEqual((report.markdown_path, report.json_path), (str(md), str(jp)))
            self.assertEqual(md.read_text(), report.markdown)
            payload = json.loads(jp.read_text())
            self.assertEqual(payload, json.loads(json.dumps(report.to_dict())))
            self.assertEqual((payload['round_id'], payload['stage']), (rid, stage))
            self.assertTrue(payload['created_at'])
        self.assertEqual(set((self.report_root / rid).iterdir()), expected_files)

    def assert_aborted(self, result):
        record = self.ledger.get_round(result.round_record.round_id)
        self.assertEqual(record, result.round_record)
        self.assertEqual((record.decision, record.state), ('round_aborted', 'round_closed'))
        self.assertEqual(self.ledger.get_state()['active_promoted_checkpoint'], 'base')
        self.train.train.assert_not_called()
        self.eval.evaluate.assert_not_called()

    def test_promoted_round_evidence_and_callback_routing(self):
        result = self.run_round(self.writer, HandoffPolicy.round1_default())
        self.assertEqual(result.round_record.decision, 'promoted', result.round_record.stop_reason)
        self.assertEqual(self.ledger.get_state()['active_promoted_checkpoint'], 'candidate')
        self.assert_reports(result, PLAN, DELIVERY, TRAIN, SUMMARY)
        self.assertEqual([c.args[0].stage for c in self.approver.call_args_list], [PLAN, DELIVERY])
        self.assertEqual([c.args[0].stage for c in self.observer.call_args_list], [TRAIN, SUMMARY])
        self.assertEqual(self.eval.evaluate.call_count, 2)
        plan, delivery, train, summary = result.handoff_reports
        self.assertEqual(plan.summary['top_diagnostic_slices'][0]['slice_id'], 'slice')
        self.assertEqual(plan.summary['hypothesis']['target_slice_ids'], ['slice'])
        self.assertIn('## Top diagnostic slices', plan.markdown)
        self.assertIn('| slice | finance |', plan.markdown)
        self.assertIn('## Hypothesis', plan.markdown)
        self.assertTrue(delivery.summary['delivery_ok'])
        self.assertEqual(delivery.summary['totals']['committed'], 1)
        self.assertEqual(delivery.summary['receipt_summary']['total_rows'], 1)
        self.assertIn('## Totals', delivery.markdown)
        self.assertIn('## Receipt summary', delivery.markdown)
        self.assertEqual(train.summary['gpu_hours'], 2.5)
        self.assertIn('**Gpu hours:** 2.5', train.markdown)
        self.assertIn('## Domain wer', summary.markdown)
        rows = summary.summary['domain_wer']
        self.assertEqual({row['domain'] for row in rows}, set(self.domains))
        self.assertEqual(len(rows), 9)
        for d in self.domains:
            self.assertIn(f'| {d} |', summary.markdown)
        ci = summary.summary['paired_cluster_bootstrap']
        self.assertEqual((ci['ci_low'], ci['ci_high']), (1., 1.))
        self.assertIn('**Ci low:** 1', summary.markdown)
        self.assertIn('**Ci high:** 1', summary.markdown)

    def check_gate_rejection(self, stage):
        self.approver.side_effect = lambda r: HandoffDecision('reject' if r.stage == stage else 'approve', 'review')
        result = self.run_round(self.writer, HandoffPolicy.round1_default())
        self.assert_aborted(result)
        self.assertEqual(self.batch.call_count, int(stage == DELIVERY))
        self.assertIn(f'HandoffRejectedError: {stage}: review', result.round_record.stop_reason)
        self.assert_reports(result, *HANDOFF_STAGES[:HANDOFF_STAGES.index(stage) + 1], SUMMARY)
        rejected, summary = result.handoff_reports[-2:]
        self.assertEqual(rejected.decision.action, 'reject')
        self.assertEqual(summary.summary['state'], 'round_aborted')
        self.assertEqual(summary.summary['stop_reason'], result.round_record.stop_reason)

    def test_plan_gate_rejection(self):
        self.check_gate_rejection(PLAN)

    def test_delivery_gate_rejection(self):
        self.check_gate_rejection(DELIVERY)

    def test_unhealthy_delivery_is_reported_before_abort(self):
        healthy = self.batch.return_value
        for fault in ('escalation', 'deficit', 'missing_export'):
            with self.subTest(fault=fault):
                delivery = replace(healthy.delivery_report)
                if fault == 'escalation':
                    delivery.escalations = [EscalationMemo('cell', 1, 0, 1, 3, {}, 'inspect')]
                if fault == 'deficit':
                    delivery.totals = replace(delivery.totals, deficit=1)
                self.batch.return_value = replace(healthy, delivery_report=delivery,
                    train_jsonl_path=None if fault == 'missing_export' else healthy.train_jsonl_path)
                seen = []
                def observe(report):
                    seen.append((report.stage, self.ledger.get_round(fault).state,
                                 json.loads(Path(report.json_path).read_text())['summary']))
                self.observer.side_effect = observe
                result = self.run_round(self.writer, HandoffPolicy.round1_default(), rid=fault)
                self.assert_aborted(result)
                self.assert_reports(result, PLAN, DELIVERY, SUMMARY)
                self.assertEqual([(s, state) for s, state, _ in seen],
                                 [(DELIVERY, 'gate_auditing'), (SUMMARY, 'round_aborted')])
                diagnostic = seen[0][2]
                self.assertIs(diagnostic['delivery_ok'], False)
                if fault == 'escalation':
                    self.assertEqual(diagnostic['escalations'][0]['recommended_action'], 'inspect')
                elif fault == 'deficit':
                    self.assertEqual(diagnostic['totals']['deficit'], 1)
                else:
                    self.assertIsNone(diagnostic['train_jsonl_path'])

    def test_invalid_custom_gate_and_broken_abort_observer(self):
        for rid, invalid in [('missing', None), ('boolean', True)]:
            with self.subTest(rid=rid):
                hook = Mock()
                hook.on_handoff.side_effect = [invalid, RuntimeError('summary unavailable')]
                with self.assertLogs('tts_asr_agent.rsi_bridge', level='ERROR'):
                    result = self.run_round(hook, HandoffPolicy.round1_default(), rid=rid)
                self.assert_aborted(result)
                self.batch.assert_not_called()
                self.assertIn('HandoffRejectedError: tier1_to_tier2: gate_missing_or_invalid_decision',
                              result.round_record.stop_reason)
                self.assertEqual([c.args[0].stage for c in hook.on_handoff.call_args_list], [PLAN, SUMMARY])

    def test_training_gate_and_custom_observe_rejection(self):
        hook = Mock()
        hook.on_handoff.return_value = HandoffDecision('reject', 'pause')
        result = self.run_round(hook, HandoffPolicy({TRAIN: 'gate'}))
        self.assertEqual(result.round_record.decision, 'round_aborted')
        self.assertIn(f'HandoffRejectedError: {TRAIN}: pause', result.round_record.stop_reason)
        self.assertEqual([r.decision.action for r in result.handoff_reports],
                         ['approve', 'approve', 'reject', 'approve'])
        self.batch.assert_called_once()
        self.train.train.assert_called_once()
        self.eval.evaluate.assert_not_called()
        self.assertEqual(result.round_record.gpu_hours_train, 2.5)

    def test_strict_orchestrator_configuration(self):
        for kwargs in [*({'handoff_policy': p} for p in (False, {}, 'observe')),
                       {'handoff_hook': object()}, {'handoff_hook': Mock(on_handoff=False)}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                ExperimentOrchestrator(self.ledger, DeterministicRuleScheduler(), self.batch,
                                       self.train, self.eval, **kwargs)

    def test_all_observe_errors_preserve_promotion(self):
        hook = Mock()
        hook.on_handoff.side_effect = RuntimeError('offline')
        with self.assertLogs('tts_asr_agent.rsi_bridge', level='ERROR'):
            result = self.run_round(hook)
        self.assertEqual(result.round_record.decision, 'promoted')
        self.assertEqual(self.eval.evaluate.call_count, 2)
        self.assertEqual(tuple(r.stage for r in result.handoff_reports), HANDOFF_STAGES)
        for report in result.handoff_reports:
            self.assertEqual(report.summary['error'], 'observe_hook_error: RuntimeError: offline')
            self.assertEqual(report.decision.action, 'approve')

    def test_observe_build_failure_preserves_promotion(self):
        with patch('tts_asr_agent.rsi_bridge.build_handoff_report', side_effect=ValueError('bad evidence')), \
                self.assertLogs('tts_asr_agent.rsi_bridge', level='ERROR'):
            result = self.run_round(self.writer)
        self.assertEqual(result.round_record.decision, 'promoted')
        self.assertEqual(len(result.handoff_reports), 4)
        self.assertTrue(all(r.summary['error'] == 'observe_hook_error: ValueError: bad evidence'
                            for r in result.handoff_reports))

    def test_direct_gate_rejection_is_in_summary(self):
        for case, decision in [('missing', None), ('approved', HandoffDecision('approve')),
                               ('rejected', HandoffDecision('reject', 'reviewed', 'operator'))]:
            with self.subTest(case=case):
                def review(report):
                    if report.stage == PLAN:
                        supplied = replace(report, decision=decision, markdown='hook evidence') if decision else None
                        raise HandoffRejectedError(PLAN, 'blocked', supplied)
                hook = Mock()
                hook.on_handoff.side_effect = review
                result = self.run_round(hook, HandoffPolicy.round1_default(), rid=case)
                self.assert_aborted(result)
                plan, summary = result.handoff_reports
                expected = decision if case == 'rejected' else HandoffDecision('reject', 'blocked', 'hook')
                self.assertEqual((plan.stage, plan.decision), (PLAN, expected))
                if decision:
                    self.assertEqual(plan.markdown, 'hook evidence')
                self.assertEqual(summary.summary['prior_handoff_decisions'], [dict(stage=PLAN, **expected.to_dict())])

    def test_writer_observer_error_is_persisted_without_veto(self):
        self.observer.side_effect = RuntimeError('offline')
        with self.assertLogs('tts_asr_agent.handoffs', level='ERROR'):
            result = self.run_round(self.writer, HandoffPolicy.round1_default())
        self.assertEqual(result.round_record.decision, 'promoted')
        self.assert_reports(result, *HANDOFF_STAGES)
        expected = HandoffDecision('approve', 'observe_callback_error: RuntimeError: offline', 'system',
                                   {'observer_error': 'RuntimeError: offline'})
        self.assertEqual(result.handoff_reports[2].decision, expected)

    def test_throwing_gate_records_rejection(self):
        hook = Mock()
        hook.on_handoff.side_effect = [RuntimeError('offline'), None]
        with self.assertLogs('tts_asr_agent.rsi_bridge', level='ERROR'):
            result = self.run_round(hook, HandoffPolicy.round1_default())
        self.assert_aborted(result)
        self.batch.assert_not_called()
        plan, summary = result.handoff_reports
        self.assertEqual(plan.decision, HandoffDecision('reject', 'gate_hook_error: RuntimeError: offline', 'system'))
        self.assertEqual(summary.summary['prior_handoff_decisions'][0]['reason'], plan.decision.reason)

    def test_receipt_stat_error_keeps_delivery_report(self):
        is_file = Path.is_file
        def check(path):
            if path == self.batch.return_value.export_receipt_path:
                raise PermissionError('receipt unavailable')
            return is_file(path)
        with patch.object(Path, 'is_file', check):
            result = self.run_round(self.writer)
        self.assert_reports(result, *HANDOFF_STAGES)
        self.assertIsNone(result.handoff_reports[1].summary['receipt_summary'])

    def test_training_metadata_is_json_safe_and_markdown_escaped(self):
        metadata = json.loads('{"metrics": [NaN, Infinity, -Infinity]}')
        metadata['#rows|table\nextra'] = [{'key|column': '#value|row\ncontinued<br>'}]
        metadata['artifact'] = self.root
        self.train.train.return_value = replace(self.train.train.return_value, metadata=metadata)
        result = self.run_round(self.writer)
        self.assert_reports(result, *HANDOFF_STAGES)
        train = result.handoff_reports[2]
        json.dumps(train.to_dict(), allow_nan=False)
        self.assertEqual(train.summary['metadata']['metrics'], ['nan', 'inf', '-inf'])
        self.assertEqual(train.summary['metadata']['artifact'], str(self.root))
        self.assertIn(r'rows\|table extra', train.markdown)
        self.assertIn(r'| value\|row continued&lt;br&gt; |', train.markdown)

    def test_callback_mutations_are_isolated(self):
        decision = HandoffDecision('approve', metadata={'votes': [1]})
        def approve(report):
            report.summary['hypothesis'].clear()
            return decision
        def observe(report):
            report.summary.clear()
            decision.metadata['votes'].clear()
        self.approver.side_effect = approve
        self.observer.side_effect = observe
        result = self.run_round(self.writer, HandoffPolicy({PLAN: 'gate'}))
        self.assert_reports(result, *HANDOFF_STAGES)
        plan = result.handoff_reports[0]
        self.assertTrue(plan.summary['hypothesis'])
        self.assertEqual(plan.decision.metadata, {'votes': [1]})

    def test_no_hook_backwards_compatibility(self):
        result = self.run_round(None)
        self.assertEqual(result.round_record.decision, 'promoted', result.round_record.stop_reason)
        self.assertEqual(result.handoff_reports, ())
        self.assertFalse(self.report_root.exists())
