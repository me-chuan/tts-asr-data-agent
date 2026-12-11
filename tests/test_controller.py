"""Exercise quota recovery against a real pipeline, ledger and on-disk WAVs."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from tts_asr_agent import (BatchDeliveryController, BatchPlan, DatasetPolicy, GlobalSplitRegistry,
                           MockBackendPublishError, PipelineRunner, SampleSpec, SplitLeakageError)
from tts_asr_agent.audio import AudioData, compute_pcm_float32_sha256, write_wav
from tts_asr_agent.pipeline import clean_gen_key
from tts_asr_agent.backends import MockASRBackend


TEXT = 'alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango'
NEAR = TEXT.rsplit(' ', 1)[0] + ' wrong'


class ControllerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.policy = DatasetPolicy('en', 'test', str(self.root / 'mock'))
        self.a = SampleSpec('a', 'batch', 'en', 'test', 'family', 'easy', TEXT, TEXT)
        self.b = replace(self.a, sample_id='b', condition_profile_id='hard')
        self.plan = BatchPlan('batch', self.policy.policy_version, ('easy', 'hard'), (self.a, self.b))
        self.single = replace(self.plan, sample_specs=(self.b,))

    def controller(self, *responses):
        runner = PipelineRunner(self.policy, asr_backend=MockASRBackend(TEXT, responses), allow_mock_commit=True)
        return BatchDeliveryController(runner)

    def pending(self, c, plan_id):
        review, = c.ledger.list_pending_reviews(c.dataset_id, plan_id)
        return review

    def resolve(self, c, review, disposition):
        return c.apply_adjudication(review['review_id'], reviewer_type='human', blind_transcript=TEXT,
                                    critical_span_recoverable=True, disposition=disposition)

    def test_targeted_replenishment(self):
        c = self.controller(TEXT, TEXT, 'completely wrong')
        with patch.object(c.runner, 'run_batch', wraps=c.runner.run_batch) as batch:
            report = c.run_delivery(self.plan)
        first, second = (call.args[0].sample_specs for call in batch.call_args_list)
        self.assertEqual(first, (self.a, self.b))
        self.assertEqual(second, (replace(self.b, sample_variant_id='b-r1', augmentation_seed=1),))
        self.assertEqual(report.totals.uniquely_committed, 2)
        self.assertEqual([cell.deficit for cell in report.cells.values()], [0, 0])

    def test_reject_cell_substitution(self):
        c = self.controller('wrong')
        with self.assertRaisesRegex(ValueError, 'preserve the cell'):
            c.run_delivery(self.single, replenishment_factory=lambda *args: replace(self.a, sample_variant_id='new'))
        self.assertEqual(c.ledger.count(), 0)

    def test_clean_reuse_after_augmentation_failure(self):
        c = self.controller()
        backend = c.runner.tts_backend
        with patch.object(backend, 'synthesize', wraps=backend.synthesize) as synth:
            with patch.object(c.runner, '_augment_and_verify', return_value=(None, None)):
                first = c.run_delivery(self.single, max_rounds=1)
            self.assertEqual((first.totals.deficit, synth.call_count), (1, 1))
            final = c.run_delivery(self.single)
            self.assertEqual((final.totals.deficit, synth.call_count), (0, 1))
        slot, = c.ledger.list_quota_slots(c.dataset_id, first.plan_id)
        self.assertEqual(slot['committed_variant_id'], 'b-r1')
        def producer(variant):
            row = c.ledger.get_clean_artifact(slot['last_clean_audio_sha256'], sample_id='b', variant_id=variant)
            return {k: v for k, v in row.items() if k.startswith('actual_tts_')}
        self.assertEqual(producer('b'), producer('b-r1'))

    def test_clean_reuse_after_regen_aug(self):
        c = self.controller(TEXT, NEAR)
        backend = c.runner.tts_backend
        with patch.object(backend, 'synthesize', wraps=backend.synthesize) as synth:
            first = c.run_delivery(self.single)
            review = self.pending(c, first.plan_id)
            self.assertEqual(review['stage'], 'final_asr')
            self.assertEqual(self.resolve(c, review, 'regen_aug').applied_status, 'regen_scheduled')
            self.assertEqual(c.run_delivery(self.single).totals.deficit, 0)
            self.assertEqual(synth.call_count, 1)

    def test_yield_circuit(self):
        c = self.controller(TEXT, TEXT, 'wrong', 'wrong')
        report = c.run_delivery(self.plan, max_rounds=9, cell_yield_min_attempts=2)
        memo, = report.escalations
        self.assertEqual((memo.cell_key, memo.planned, memo.attempts_quality, memo.uniquely_committed, memo.deficit),
                         ('hard|default|plain_utterance', 1, 2, 0, 1))
        self.assertTrue(memo.recommended_action)
        self.assertIn('clean_transcript_gate_failed', memo.top_failure_codes)
        self.assertEqual((report.totals.deficit, report.totals.circuit_broken, report.totals.attempted), (1, 1, 3))
        with patch.object(c.runner, 'run_batch', side_effect=AssertionError):
            self.assertEqual(c.run_delivery(self.plan).totals, report.totals)

    def test_restart_dispatches_only_open(self):
        c = self.controller(TEXT, TEXT, 'wrong')
        self.assertEqual(c.run_delivery(self.plan, max_rounds=1).totals.deficit, 1)
        fresh = self.controller()
        with patch.object(fresh.runner, 'run_batch', wraps=fresh.runner.run_batch) as batch:
            report = fresh.run_delivery(self.plan)
            self.assertEqual(fresh.run_delivery(self.plan).totals, report.totals)
            batch.assert_called_once()
            self.assertEqual([s.sample_id for s in batch.call_args.args[0].sample_specs], ['b'])
        self.assertEqual((fresh.ledger.count(), report.totals.planned, report.totals.deficit), (2, 2, 0))

    def test_accept_hard_checks_and_registers_pcm(self):
        c = self.controller(TEXT, NEAR)
        report = c.run_delivery(self.single)
        review = self.pending(c, report.plan_id)
        self.assertEqual((report.totals.review_pending, report.totals.uniquely_committed), (1, 0))
        pcm = {'pcm_float32_sha256': [compute_pcm_float32_sha256(Path(review['audio_path']))]}
        blocked = GlobalSplitRegistry(self.root / 'blocked.db')
        blocked.register_identities(pcm, 'test', 'protected')
        with self.assertRaisesRegex(ValueError, 'co-located'):
            self.resolve(BatchDeliveryController(c.runner, split_registry=blocked), review, 'accepted_hard')
        self.assertEqual(c.ledger.count(), 0)
        registry = c.split_registry
        outcome = self.resolve(c, review, 'accepted_hard')
        self.assertEqual(outcome.applied_status, 'committed_hard')
        self.assertTrue(registry.check_identities(pcm, 'test'))
        self.assertEqual(json.loads(c.runner.manifest_path.read_text())['acceptance_class'], 'accepted_hard')
        totals = c.run_delivery(self.single).totals
        self.assertEqual((c.ledger.count(), totals.uniquely_committed, totals.deficit, totals.review_pending), (1, 1, 0, 0))

    def test_late_accepted_review_is_surplus(self):
        c = self.controller(TEXT, NEAR)
        report = c.run_delivery(self.single)
        review = self.pending(c, report.plan_id)
        # Simulate a separately authorized replacement while the reviewer is offline.
        c.ledger.mark_slots_status(c.dataset_id, report.plan_id, ['b'], 'open')
        self.assertEqual(c.run_delivery(self.single).totals.deficit, 0)
        manifest = c.runner.manifest_path.read_bytes()
        self.assertEqual(self.resolve(c, review, 'accepted_hard').applied_status, 'surplus_verified')
        totals = c.delivery_report(report.plan_id).totals
        self.assertEqual((totals.surplus_verified, totals.uniquely_committed, c.ledger.count()), (1, 1, 1))
        self.assertEqual(c.runner.manifest_path.read_bytes(), manifest)

    def test_clean_review_cannot_skip_augmentation(self):
        c = self.controller(NEAR)
        first = c.run_delivery(self.single)
        review = self.pending(c, first.plan_id)
        self.assertEqual((review['stage'], review['record_json']), ('clean_asr', '{}'))
        with self.assertRaisesRegex(ValueError, 'final_asr'):
            self.resolve(c, review, 'accepted_hard')
        with self.assertRaisesRegex(ValueError, 'final_asr'):
            self.resolve(c.ledger, review, 'accepted_hard')
        self.assertEqual(c.run_delivery(self.single).totals, first.totals)
        self.assertEqual(c.ledger.count(), 0)

    def test_production_ledger_refuses_mock_review(self):
        c = self.controller(TEXT, NEAR)
        report = c.run_delivery(self.single)
        review = self.pending(c, report.plan_id)
        prod = BatchDeliveryController(PipelineRunner(replace(self.policy, output_root=str(self.root / 'prod'))))
        plan_id = prod.initialize_plan_slots(self.single)
        prod.ledger.record_slot_outcome(prod.dataset_id, plan_id, 'b', 'review_pending', review_entry=review)
        with self.assertRaises(MockBackendPublishError):
            self.resolve(prod, review, 'accepted_hard')
        self.assertEqual(prod.ledger.count(), 0)
        self.assertEqual(prod.delivery_report(plan_id).totals.review_pending, 1)
        self.assertFalse(prod.runner.manifest_path.exists())

    def test_review_wins_while_replacement_waits_to_commit(self):
        c = self.controller(TEXT, NEAR)
        plan_id = c.run_delivery(self.single).plan_id
        review = self.pending(c, plan_id)
        c.ledger.mark_slots_status(c.dataset_id, plan_id, ['b'], 'open')
        at_commit, resolved = Event(), Event()
        commit = c.ledger.commit_variant
        outcomes = []

        def delayed_commit(*args, **kwargs):
            at_commit.set()
            self.assertTrue(resolved.wait(15))
            outcome = commit(*args, **kwargs)
            outcomes.append(outcome.status)
            return outcome

        with patch.object(c.ledger, 'commit_variant', delayed_commit), ThreadPoolExecutor(1) as worker:
            replacement = worker.submit(c.run_delivery, self.single)
            try:
                self.assertTrue(at_commit.wait(15))
                self.assertEqual(self.resolve(c, review, 'accepted_hard').applied_status, 'committed_hard')
            finally:
                resolved.set()
            self.assertEqual(replacement.result().totals.attempts_quality, 1)
        self.assertEqual(outcomes, ['SLOT_ALREADY_FILLED'])
        slot, = c.ledger.list_quota_slots(c.dataset_id, plan_id)
        row, = c.runner.manifest_path.read_text().splitlines()
        self.assertEqual((c.ledger.count(), slot['committed_variant_id'], json.loads(row)['variant_id']), (1, 'b', 'b'))

    def test_forged_production_review_requires_independent_evidence(self):
        c = self.controller(TEXT, NEAR)
        review = self.pending(c, c.run_delivery(self.single).plan_id)
        record = json.loads(review['record_json'])
        record.update(actual_tts_is_mock=False, actual_verifier_is_mock=False,
                      actual_tts_adapter='real-tts', actual_verifier_adapter='real-asr')
        prod = BatchDeliveryController(PipelineRunner(replace(self.policy, output_root=str(self.root / 'prod'))))
        plan_id = prod.initialize_plan_slots(self.single)
        prod.ledger.record_slot_outcome(prod.dataset_id, plan_id, 'b', 'review_pending',
                                        review_entry={**review, 'record_json': record})
        with self.assertRaisesRegex(MockBackendPublishError, 'clean producer'):
            self.resolve(prod, review, 'accepted_hard')
        prod.ledger.register_clean_artifact(record['clean_audio_sha256'], 'b', 'b', record['run_id'],
                                            record['clean_audio_path'], 'real-tts', False, record['actual_tts_digest'])
        with self.assertRaisesRegex(MockBackendPublishError, 'final_asr evidence'):
            self.resolve(prod, review, 'accepted_hard')
        self.assertEqual(prod.ledger.count(), 0)
        self.assertEqual(self.pending(prod, plan_id)['review_id'], review['review_id'])

    def test_contradictory_acceptance_leaves_review_pending(self):
        c = self.controller(TEXT, NEAR)
        plan_id = c.run_delivery(self.single).plan_id
        review = self.pending(c, plan_id)
        for recoverable, transcript in [(False, TEXT), (True, '')]:
            with self.subTest(recoverable=recoverable), self.assertRaises(ValueError):
                c.apply_adjudication(review['review_id'], reviewer_type='human', blind_transcript=transcript,
                                     critical_span_recoverable=recoverable, disposition='accepted_hard')
            self.assertEqual(self.pending(c, plan_id), review)
        self.assertEqual(c.ledger.count(), 0)

    def test_direct_adjudication_rolls_back_split_conflict(self):
        c = self.controller(TEXT, NEAR)
        plan_id = c.run_delivery(self.single).plan_id
        review = self.pending(c, plan_id)
        c.split_registry.register_identities({'canonical_path': [review['audio_path']]}, 'test', 'holdout')
        with self.assertRaises(SplitLeakageError):
            self.resolve(c.ledger, review, 'accepted_hard')
        self.assertEqual(self.pending(c, plan_id), review)
        self.assertEqual(c.ledger.list_adjudications(c.dataset_id, plan_id), [])
        self.assertEqual(c.ledger.count(), 0)
        self.assertFalse(c.runner.manifest_path.exists())

    def test_changed_tts_input_synthesizes_replacement(self):
        c = self.controller()
        with patch.object(c.runner, '_augment_and_verify', return_value=(None, None)):
            c.run_delivery(self.single, max_rounds=1)

        def changed(spec, idx, slot):
            return replace(spec, tts_input=TEXT.upper(), sample_variant_id='replacement')

        backend = c.runner.tts_backend
        with patch.object(backend, 'synthesize', wraps=backend.synthesize) as synth, \
             patch.object(c.ledger, 'derive_clean_artifact_binding', side_effect=AssertionError):
            self.assertEqual(c.run_delivery(self.single, replenishment_factory=changed).totals.deficit, 0)
            synth.assert_called_once()

    def test_changed_prompt_transcript_synthesizes_replacement(self):
        c = self.controller()
        ref = self.root / 'prompt.wav'
        write_wav(str(ref), AudioData(16000, (0.1,) * 1600))
        spec = replace(self.b, reference_audio=str(ref), reference_transcript='first prompt')
        plan = replace(self.single, sample_specs=(spec,))
        with patch.object(c.runner, '_augment_and_verify', return_value=(None, None)):
            c.run_delivery(plan, max_rounds=1)
        replacement = replace(spec, sample_variant_id='replacement', reference_transcript='updated prompt')
        self.assertNotEqual(clean_gen_key(spec), clean_gen_key(replace(spec, reference_transcript='updated prompt')))
        backend = c.runner.tts_backend
        with patch.object(backend, 'synthesize', wraps=backend.synthesize) as synth:
            report = c.run_delivery(plan, replenishment_factory=lambda *_: replacement)
            self.assertEqual(report.totals.deficit, 0)
            synth.assert_called_once()
