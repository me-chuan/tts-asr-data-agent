"""The asymmetric gates act on independent clean and decoded-augmentation evidence."""
from dataclasses import replace
from importlib.util import find_spec
import json
import math
import sqlite3
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tts_asr_agent.acoustic_tagger import CommandAcousticTaggerBackend, MockAcousticTaggerBackend
from tts_asr_agent.aligners import CommandForcedAlignerBackend, MockForcedAlignerBackend, WordAlignment, locate_critical_spans
from tts_asr_agent.audio import AudioData, file_hash, measure_local_span_snr_db, read_wav, write_wav
from tts_asr_agent.backends import MockASRBackend
from tts_asr_agent.errors import BackendInfraError, MockBackendPublishError
from tts_asr_agent.models import CriticalSpanSpec, DatasetPolicy, SampleSpec, TargetPhenomenonSpec
from tts_asr_agent.pipeline import PipelineRunner


class AdapterTests(unittest.TestCase):
    def test_external_wrappers_execute_and_hash_script(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory, 'wrapper.py')
            for backend, args, payload in (
                (CommandForcedAlignerBackend, ['wav', 'text', 'en'], {'words': [dict(word='text', start_sec=0, end_sec=1)]}),
                (CommandAcousticTaggerBackend, ['wav'], {'cluster_id': 7}),
            ):
                with self.subTest(backend=backend):
                    script.write_text(f'import json, sys\nassert sys.argv[1:] == {args!r}\nprint(json.dumps({payload!r}))\n')
                    adapter = backend([sys.executable, str(script)])
                    self.assertFalse(adapter.is_mock)
                    metadata = adapter.runtime_metadata()
                    self.assertEqual(metadata['file_digests']['1'], file_hash(str(script)))
                    if backend is CommandForcedAlignerBackend:
                        self.assertEqual(adapter.align(*args), [WordAlignment('text', 0, 1)])
                    else:
                        tag = adapter.tag(*args)
                        self.assertEqual((tag.cluster_id, tag.actual_tagger_digest), (7, metadata['digest']))
                    with script.open('a') as stream:
                        stream.write('# changed\n')
                    self.assertNotEqual(adapter.runtime_metadata()['digest'], metadata['digest'])

    def test_inline_timeout_and_nonzero_are_infra_errors(self):
        for backend, method, args in ((CommandForcedAlignerBackend, 'align', ('wav', 'text')),
                                      (CommandAcousticTaggerBackend, 'tag', ('wav',))):
            for code, timeout in [('raise SystemExit(2)', 5), ('import time; time.sleep(10)', .05)]:
                with self.subTest(backend=backend, code=code):
                    adapter = backend([sys.executable, '-c', code], timeout_sec=timeout)
                    self.assertTrue(adapter.is_mock)
                    with self.assertRaises(BackendInfraError):
                        getattr(adapter, method)(*args)


class GateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.policy = DatasetPolicy('en', 'test', directory.name, gate_mode='asymmetric_v4',
                                    clean_asr_min_word_accuracy=.7, target_acoustic_clusters=(7,))
        self.text = 'Please deliver the green package to the south entrance tomorrow'
        self.spans = (CriticalSpanSpec('color', 'term', 'green', ('green',)),
                      CriticalSpanSpec('direction', 'term', 'south', ('southern', 'south'), ('north',)))
        self.sample = SampleSpec('example', 'batch', 'en', 'test', 'family', 'clean', self.text, self.text,
                                 target_phenomenon=TargetPhenomenonSpec('minimal_pair_confusion', self.spans))

    def run_gate(self, *responses, **backends):
        runner = PipelineRunner(self.policy, asr_backend=MockASRBackend(self.text, responses),
                                allow_mock_commit=True, **backends)
        return runner.run_sample(self.sample)

    @staticmethod
    def reports(result, stage):
        return [a.report for a in result.attempts if a.stage == stage]

    def test_clean_tempo_blocks_asr(self):
        self.policy = replace(self.policy, max_words_per_sec=1)
        result = self.run_gate()
        self.assertEqual(result.status, 'quarantined')
        for report in self.reports(result, 'clean_audio'):
            self.assertGreater(report.metrics['words_per_sec'], 1)
            self.assertIn('speaking_rate_out_of_range', report.failure_codes)
        self.assertFalse(self.reports(result, 'clean_asr'))

    def test_clean_rejection_regenerates_and_final_nonexact_routine(self):
        result = self.run_gate('wrong', self.text, self.text.replace('deliver', 'carry'))
        self.assertEqual(result.status, 'committed')
        self.assertEqual([r.metrics['route'] for r in self.reports(result, 'clean_asr')], ['clean_rejected', 'clean_pass'])
        self.assertEqual([r.metrics['parameters']['seed'] for r in self.reports(result, 'tts')], [0, 1])
        self.assertEqual(self.reports(result, 'final_asr')[0].metrics['route'], 'routine')

    def test_secondary_tiebreak_records_adapter(self):
        secondary = MockASRBackend(self.text)
        result = self.run_gate(self.text.replace('Please deliver', 'We carried'), secondary_asr_backend=secondary)
        self.assertEqual(result.status, 'committed')
        self.assertEqual(self.reports(result, 'clean_asr')[0].metrics['route'], 'clean_suspect')
        accepted, = self.reports(result, 'clean_asr_secondary')
        self.assertEqual(accepted.status, 'accepted')
        self.assertEqual(accepted.metrics['actual_verifier_digest'], secondary.runtime_metadata()['digest'])
        self.assertEqual(len(self.reports(result, 'tts')), 1)

    def test_unresolved_suspect_exhausts_quality_budget(self):
        near = self.text.replace('Please deliver', 'We carried')
        result = self.run_gate(near, near)
        self.assertEqual(result.status, 'review_required')
        self.assertEqual(len(self.reports(result, 'tts')), 2)
        self.assertFalse(self.reports(result, 'augment'))

    def test_second_span_confusable_rejected_at_both_gates(self):
        swap = self.text.replace('south', 'north')
        result = self.run_gate(swap, self.text, swap, secondary_asr_backend=MockASRBackend(self.text))
        self.assertEqual(result.status, 'quarantined')
        self.assertFalse(self.reports(result, 'clean_asr_secondary'))
        for stage, route in [('clean_asr', 'clean_rejected'), ('final_asr', 'rejected')]:
            report = self.reports(result, stage)[0]
            self.assertEqual(report.metrics['confusable_hits'], {'direction': ['north']})
            self.assertIn('confusable_alternative_detected', report.failure_codes)
            self.assertEqual(report.metrics['route'], route)

    def test_auxiliary_asr_struggle_is_reviewable(self):
        result = self.run_gate(self.text, 'unrelated words')
        self.assertEqual(result.status, 'review_required')
        self.assertIsNotNone(result.review_record)
        report, = self.reports(result, 'final_asr')
        self.assertEqual(report.metrics['route'], 'suspect')
        self.assertCountEqual(report.metrics['missing_span_ids'], ['direction', 'color'])

    @unittest.skipUnless(find_spec('kaldialign'), 'requires kaldialign')
    def test_compound_wer_does_not_replace_canonical_wer(self):
        self.text = 'Please deliver the white paper'
        self.sample = replace(self.sample, training_transcript=self.text, tts_input=self.text, target_phenomenon=None)
        report, = self.reports(self.run_gate(self.text, self.text.replace('white paper', 'whitepaper')), 'final_asr')
        self.assertEqual(report.metrics['openasr_compound_wer'], 0)
        self.assertEqual(report.metrics['openasr_compound_accuracy'], 1)
        self.assertGreater(report.metrics['canonical_wer'], 0)

    def test_local_burst_retries_from_clean_and_tags_final_decode(self):
        window = WordAlignment('green', .01, .02)
        windows = [window, WordAlignment('south', .03, .05)]
        aligner = MockForcedAlignerBackend({self.text: windows})
        tagger = MockAcousticTaggerBackend()
        tag = MockAcousticTaggerBackend({'fixture': {'cluster_id': 7}}).tag('fixture')

        def transform(source, noise, snr, rt60, seed, **kwargs):
            samples = list(source.samples)
            if seed == 0:
                for i in range(160, 320):
                    samples[i] += .15 * (-1)**i
            return AudioData(source.sample_rate, tuple(samples)), {'seed': seed}

        with patch('tts_asr_agent.pipeline.augment', side_effect=transform), \
             patch.object(aligner, 'align', side_effect=[BackendInfraError('transient'), windows]) as align, \
             patch.object(tagger, 'tag', side_effect=[BackendInfraError('transient'), tag]) as tagged:
            result = self.run_gate(aligner_backend=aligner, acoustic_tagger_backend=tagger)
        self.assertEqual(result.status, 'committed')
        align.assert_called_with(result.clean_audio_path, self.text, 'en')
        tagged.assert_called_with(result.augmented_audio_path)
        self.assertEqual((align.call_count, tagged.call_count), (2, 2))
        first, second = [a for a in result.attempts if a.stage == 'augment']
        self.assertEqual(first.report.input_hashes, second.report.input_hashes)
        self.assertIn('local_span_masked', first.report.failure_codes)
        self.assertLess(first.report.metrics['local_span_snr_db']['color'], 3)
        clean = read_wav(result.clean_audio_path).samples
        noisy = read_wav(first.artifact_path).samples
        global_snr = 10 * math.log10(sum(x*x for x in clean) / sum((x-y)**2 for x, y in zip(clean, noisy)))
        self.assertGreater(global_snr, 15)
        final, = self.reports(result, 'final_asr')
        self.assertGreater(final.metrics['local_span_snr_db']['color'], 3)
        self.assertEqual(final.metrics['local_span_masked_ids'], [])
        self.assertEqual(final.metrics['acoustic_cluster_id'], 7)
        self.assertTrue(final.metrics['acoustic_cluster_in_target'])
        record = json.loads(Path(self.policy.output_root, 'manifest.jsonl').read_text())
        self.assert_provenance(record, final.metrics, aligner, tagger)

    def test_persistent_mask_overrides_exact_asr(self):
        with patch('tts_asr_agent.pipeline.measure_local_span_snr_db', return_value={'direction': 0, 'color': 20}):
            result = self.run_gate(aligner_backend=MockForcedAlignerBackend())
        self.assertEqual(result.status, 'review_required')
        self.assertEqual(len(self.reports(result, 'augment')), 2)
        final, = self.reports(result, 'final_asr')
        self.assertEqual(final.metrics['local_span_masked_ids'], ['direction'])
        self.assertIn('local_span_masked', final.failure_codes)

    def test_polarity_inversion_and_distinct_repeated_windows(self):
        clean, inverted = (str(Path(self.policy.output_root, name)) for name in ('a.wav', 'b.wav'))
        for path, sign in ((clean, 1), (inverted, -1)):
            write_wav(path, AudioData(1000, tuple(sign * .25 * (-1)**i for i in range(100))))
        span = self.spans[-1]
        windows = locate_critical_spans([WordAlignment('south', 0, .05), WordAlignment('south', .05, .1)],
                                        [span, replace(span, span_id='repeat')])
        self.assertEqual([(w.start_sec, w.end_sec) for w in windows], [(0, .05), (.05, .1)])
        self.assertGreater(min(measure_local_span_snr_db(clean, inverted, windows).values()), 50)

    def test_disfluency_passes_both_gates_and_alignment(self):
        self.text = 'Well um please deliver the green package'
        span = CriticalSpanSpec('filler', 'hesitation', 'um', ('um',), ('uh',))
        self.sample = replace(self.sample, training_transcript=self.text, tts_input=self.text,
                              target_phenomenon=TargetPhenomenonSpec('disfluency_spoken', (span,)))
        result = self.run_gate(aligner_backend=MockForcedAlignerBackend())
        self.assertEqual(result.status, 'committed')
        for stage in ('clean_asr', 'final_asr'):
            self.assertTrue(self.reports(result, stage)[0].metrics['critical_span_match'])
        self.assertIn('filler', self.reports(result, 'final_asr')[0].metrics['local_span_snr_db'])

    def test_missing_disfluency_is_not_canonical_exact_routine(self):
        self.text = 'Please um deliver the package'
        span = CriticalSpanSpec('filler', 'disfluency', 'um', ('um',), ('uh',))
        self.sample = replace(self.sample, training_transcript=self.text, tts_input=self.text,
                              target_phenomenon=TargetPhenomenonSpec('disfluency_spoken', (span,)))
        result = self.run_gate(self.text, self.text.replace(' um', ''))
        final, = self.reports(result, 'final_asr')
        self.assertTrue(final.metrics['canonical_exact'])
        self.assertEqual((final.status, final.metrics['route']), ('review_required', 'suspect'))
        self.assertEqual(final.metrics['missing_span_ids'], ['filler'])

    def test_out_of_order_disjoint_spans_pass_both_gates_and_alignment(self):
        self.text = 'green package at the south entrance'
        self.sample = replace(self.sample, training_transcript=self.text, tts_input=self.text,
                              target_phenomenon=TargetPhenomenonSpec('minimal_pair_confusion', self.spans[::-1]))
        result = self.run_gate(aligner_backend=MockForcedAlignerBackend())
        self.assertEqual(result.status, 'committed')
        for stage in ('clean_asr', 'final_asr'):
            report, = self.reports(result, stage)
            self.assertEqual(report.status, 'accepted')
            self.assertEqual(report.metrics['missing_span_ids'], [])
        final, = self.reports(result, 'final_asr')
        self.assertEqual(set(final.metrics['local_span_snr_db']), {'direction', 'color'})

    def test_mixed_span_modes_cannot_reuse_first_south(self):
        self.text = 'Um head south and then turn south again'
        spans = (CriticalSpanSpec('first', 'disfluency', 'south', ('south',)),
                 CriticalSpanSpec('second', 'domain_term_oov', 'south', ('south',), ('north',)))
        self.sample = replace(self.sample, training_transcript=self.text, tts_input=self.text,
                              target_phenomenon=TargetPhenomenonSpec('minimal_pair_confusion', spans))
        result = self.run_gate(self.text, self.text.replace('turn south', 'turn north'))
        final, = self.reports(result, 'final_asr')
        self.assertEqual(final.status, 'rejected')
        self.assertEqual(final.metrics['missing_span_ids'], ['second'])
        self.assertEqual(final.metrics['confusable_hits'], {'second': ['north']})

    def test_mixed_span_modes_bind_south_left_to_right_across_filler(self):
        self.text = 'south um south south'
        spans = (CriticalSpanSpec('first', 'disfluency', 'south', ('south',)),
                 CriticalSpanSpec('second', 'domain_term_oov', 'south', ('south',), ('north',)))
        self.sample = replace(self.sample, training_transcript=self.text, tts_input=self.text,
                              target_phenomenon=TargetPhenomenonSpec('minimal_pair_confusion', spans))
        result = self.run_gate(self.text, 'south um north south')
        final, = self.reports(result, 'final_asr')
        self.assertEqual(final.status, 'rejected')
        self.assertEqual(final.metrics['missing_span_ids'], ['second'])
        self.assertEqual(final.metrics['confusable_hits'], {'second': ['north']})

    def test_only_second_south_span_is_confused(self):
        self.text += ' and then head south again'
        spans = tuple(replace(self.spans[-1], span_id=sid) for sid in ('span-1', 'span-2'))
        self.sample = replace(self.sample, training_transcript=self.text, tts_input=self.text,
                              target_phenomenon=TargetPhenomenonSpec('minimal_pair_confusion', spans))
        result = self.run_gate(self.text, self.text.replace('south again', 'north again'))
        final, = self.reports(result, 'final_asr')
        self.assertEqual(final.metrics['missing_span_ids'], ['span-2'])
        self.assertEqual(final.metrics['confusable_hits'], {'span-2': ['north']})

    def test_confusable_swap_outweighs_missing_coverage(self):
        aligner = MockForcedAlignerBackend({self.text: [WordAlignment('south', .03, .05)]})
        result = self.run_gate(self.text, self.text.replace('south', 'north'), aligner_backend=aligner)
        final, = self.reports(result, 'final_asr')
        self.assertEqual(set(final.metrics['local_span_snr_db']), {'direction'})  # color is uncovered
        self.assertIn('confusable_alternative_detected', final.failure_codes)
        self.assertEqual((final.status, final.metrics['route']), ('rejected', 'rejected'))

    def test_span_ten_ms_past_audio_end_is_unscored(self):
        path = str(Path(self.policy.output_root, 'clip.wav'))
        write_wav(path, AudioData(1000, (.25,) * 100))
        windows = locate_critical_spans([WordAlignment('south', .09, .11)], [self.spans[-1]])
        self.assertTrue(windows[0].matched)
        self.assertEqual(measure_local_span_snr_db(path, path, windows), {'direction': None})

    def test_repeated_south_does_not_hide_swap(self):
        self.text += ' and then head south again'
        self.sample = replace(self.sample, training_transcript=self.text, tts_input=self.text)
        result = self.run_gate(self.text, self.text.replace('south entrance', 'north entrance'))
        final, = self.reports(result, 'final_asr')
        self.assertEqual(final.metrics['confusable_hits'], {'direction': ['north']})
        self.assertEqual(final.status, 'rejected')

    def test_incomplete_coverage_routes_to_review_and_registers_evidence(self):
        for suffix in ([], [WordAlignment('south', .05, 100)], [WordAlignment('south', .05, .05)]):
            with self.subTest(suffix=suffix):
                aligner = MockForcedAlignerBackend({self.text: [WordAlignment('green', .01, .04), *suffix]})
                tagger = MockAcousticTaggerBackend()
                result = self.run_gate(aligner_backend=aligner, acoustic_tagger_backend=tagger)
                final, = self.reports(result, 'final_asr')
                self.assertEqual((result.status, final.metrics['route']), ('review_required', 'suspect'))
                self.assertIn('local_span_coverage_incomplete', final.failure_codes)
                self.assertEqual(final.metrics['missing_or_truncated_span_ids'], ['direction'])
                record = result.review_record
                self.assert_provenance(record, final.metrics, aligner, tagger)
                with sqlite3.connect(Path(self.policy.output_root, 'ledger.sqlite3')) as db:
                    evidence = db.execute('SELECT run_id, actual_verifier_digest FROM verified_review_evidence '
                                          'WHERE augmented_audio_sha256=? AND stage=?',
                                          (record['audio_sha256'], 'final_asr')).fetchone()
                self.assertEqual(evidence, (result.run_id, record['actual_verifier_digest']))

    def assert_provenance(self, record, metrics, aligner, tagger):
        for role, backend in [('aligner', aligner), ('tagger', tagger)]:
            for key in ('adapter', 'digest'):
                field = f'actual_{role}_{key}'
                self.assertEqual(record[field], backend.runtime_metadata()[key])
                self.assertEqual(metrics[field], record[field])

    def test_production_requires_approved_optional_digests(self):
        for role, arg in [('aligner', 'aligner_backend'), ('tagger', 'acoustic_tagger_backend')]:
            real = SimpleNamespace(is_mock=False, runtime_metadata=lambda: {'digest': 'unknown'})
            policy = replace(self.policy, **{f'approved_{role}_digests': ('approved',)})
            runner = PipelineRunner(policy, real, real, **{arg: real})
            with self.assertRaisesRegex(MockBackendPublishError, role):
                runner.run_sample(self.sample)
            real.runtime_metadata = lambda: {'digest': 'approved'}
            runner._require_publishable_backends()

    def test_production_blocks_each_optional_mock(self):
        for name, backend in [('secondary_asr_backend', MockASRBackend()), ('aligner_backend', MockForcedAlignerBackend()),
                              ('acoustic_tagger_backend', MockAcousticTaggerBackend())]:
            with self.subTest(name=name):
                real = SimpleNamespace(is_mock=False)
                runner = PipelineRunner(self.policy, real, real, **{name: backend})
                with self.assertRaises(MockBackendPublishError):
                    runner.run_sample(self.sample)
