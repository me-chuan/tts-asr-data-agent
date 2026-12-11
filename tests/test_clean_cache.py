"""Regression tests for verified (post clean-ASR) audio reuse."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from tts_asr_agent import (DatasetPolicy, PipelineRunner, SampleSpec, VerifiedCleanCache,
                           compute_clean_cache_key, compute_speaker_conditioning_cache_key)
from tts_asr_agent.audio import file_hash
from tts_asr_agent.backends import MockASRBackend, MockTTSBackend


class CleanCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        text = 'A short test sentence.'
        self.sample = SampleSpec('sample', 'batch', 'en', 'test', 'family', 'profile', text, text)
        self.policy = DatasetPolicy('en', 'test', str(self.root))
        self.tts = MockTTSBackend()
        self.tts.synthesize = Mock(wraps=self.tts.synthesize)
        self.asr = MockASRBackend(text)
        self.asr.transcribe = Mock(wraps=self.asr.transcribe)

    def runner(self):
        return PipelineRunner(self.policy, self.tts, self.asr, allow_mock_commit=True, enable_clean_cache=True)

    def test_persistent_cross_variant_hit(self):
        first = self.runner().run_sample(self.sample)
        runner = self.runner()  # Fresh runner, same ledger.
        variant = replace(self.sample, sample_variant_id='reverberant', rt60_sec=0.2)
        second = runner.run_sample(variant)
        self.assertEqual((first.status, second.status), ('committed', 'committed'))
        self.assertEqual(self.tts.synthesize.call_count, 1)
        asr_paths = [Path(call.args[0]) for call in self.asr.transcribe.call_args_list]
        self.assertEqual(sum('clean' in path.parts for path in asr_paths), 1)
        self.assertEqual(sum('augmented' in path.parts for path in asr_paths), 2)
        hit, = [a for a in second.attempts if a.stage == 'clean_cache_hit']
        self.assertEqual(hit.status, 'accepted')
        self.assertTrue(hit.report.metrics['cache_hit'])
        self.assertNotEqual(first.clean_audio_path, second.clean_audio_path)
        self.assertEqual(file_hash(second.clean_audio_path), first.clean_audio_sha256)
        binding = runner.committer.ledger.get_clean_artifact(first.clean_audio_sha256, sample_id=variant.sample_id,
                                                             variant_id=variant.variant_id)
        self.assertEqual(binding['clean_audio_path'], second.clean_audio_path)
        self.assertTrue(binding['actual_tts_is_mock'])
        self.assertTrue(binding['clean_gen_key'])

    def test_repair_missing_and_corrupt_blobs(self):
        runner = self.runner()
        first = runner.run_sample(self.sample)
        blob = self.root / 'cache' / 'clean' / f'{first.clean_audio_sha256}.wav'
        for index, damage in enumerate(('corrupt', 'delete'), start=2):
            with self.subTest(damage=damage):
                if damage == 'corrupt':
                    blob.write_bytes(b'not audio')
                else:
                    blob.unlink()
                result = runner.run_sample(replace(self.sample, sample_variant_id=damage))
                self.assertEqual(result.status, 'committed')
                self.assertNotIn('clean_cache_hit', [a.stage for a in result.attempts])
                self.assertEqual(self.tts.synthesize.call_count, index)
                self.assertEqual(self.asr.transcribe.call_count, 2 * index)
                self.assertEqual(file_hash(str(blob)), first.clean_audio_sha256)

    def test_production_checks_both_mock_flags_and_verifier_allowlist(self):
        result = self.runner().run_sample(self.sample)
        cache = VerifiedCleanCache(self.root)
        for mock_tts, mock_verifier in ((True, False), (False, True), (False, False)):
            with self.subTest(mock_tts=mock_tts, mock_verifier=mock_verifier):
                key = f'{mock_tts}-{mock_verifier}'
                cache.put(key, result.clean_audio_path, clean_audio_sha256=result.clean_audio_sha256,
                          duration_sec=1, sample_rate=16000, actual_tts_adapter='tts', actual_tts_digest='t',
                          actual_tts_is_mock=mock_tts, actual_verifier_adapter='asr', actual_verifier_digest='v',
                          actual_verifier_is_mock=mock_verifier, clean_signal_metrics={}, clean_asr_metrics={})
                self.assertIsNotNone(cache.get(key, allow_mock_commit=True))
                self.assertIsNone(cache.get(key, allow_mock_commit=False, approved_verifier_digests=('other',)))
                entry = cache.get(key, allow_mock_commit=False, approved_verifier_digests=('v',))
                self.assertEqual(entry is None, mock_tts or mock_verifier)

    def test_clean_key_covers_every_input(self):
        fields = dict(tts_adapter='tts', tts_digest='rev', tts_input='hello',
                      reference_audio_sha256=sha256(b'ref').hexdigest(), reference_transcript='prompt',
                      language='en', seed=1, gate_mode='legacy_v3', clean_gate_version='v1',
                      verifier_adapter='asr', verifier_digest='digest', clean_asr_min_accuracy=.9,
                      asymmetric_routine_min_accuracy=.8, min_words_per_sec=.5, max_words_per_sec=6.,
                      critical_spans=(), sample_rate=16000, target_duration_range_sec=(.2, 10.),
                      min_rms=.005, max_clipping_ratio=.001, max_silence_ratio=.98, extra_inputs={'a': 1, 'b': 2})
        key = compute_clean_cache_key(**fields)
        self.assertEqual(key, compute_clean_cache_key(**{**fields, 'extra_inputs': {'b': 2, 'a': 1}}))
        alternatives = {'reference_audio_sha256': sha256(b'changed').hexdigest(), 'critical_spans': ('hello',),
                        'target_duration_range_sec': (.2, 9.), 'extra_inputs': None}
        for field, value in fields.items():
            with self.subTest(field=field):
                changed = alternatives[field] if field in alternatives else (
                    value + '-new' if isinstance(value, str) else value + 1)
                self.assertNotEqual(key, compute_clean_cache_key(**{**fields, field: changed}))

    def test_speaker_key(self):
        key = compute_speaker_conditioning_cache_key
        baseline = key('model', 'ref', {'a': 1, 'b': 2})
        self.assertEqual(baseline, key('model', 'ref', {'b': 2, 'a': 1}))
        self.assertEqual(key('model', 'ref'), key('model', 'ref', {}))
        for model, ref, params in [('new', 'ref', {'a': 1, 'b': 2}), ('model', 'new', {'a': 1, 'b': 2}),
                                   ('model', 'ref', {'a': 2, 'b': 2})]:
            self.assertNotEqual(baseline, key(model, ref, params))

    def test_mock_configuration_cache_misses(self):
        self.assertEqual(self.runner().run_sample(self.sample).status, 'committed')
        for role, changed in [('tts', MockTTSBackend(sample_rate=24000)),
                              ('asr', MockASRBackend(default_transcript=self.sample.tts_input.upper()))]:
            with self.subTest(role=role):
                old = getattr(self, role)
                self.assertTrue(changed.runtime_metadata()['cacheable'])
                self.assertNotEqual(old.runtime_metadata()['digest'], changed.runtime_metadata()['digest'])
                setattr(self, role, changed)
                result = self.runner().run_sample(replace(self.sample, sample_variant_id=role))
                self.assertEqual(result.status, 'committed')
                self.assertIn('tts', [a.stage for a in result.attempts])
                self.assertNotIn('clean_cache_hit', [a.stage for a in result.attempts])
                setattr(self, role, old)

    def test_static_asr_mapping_fingerprint(self):
        def metadata(items):
            return MockASRBackend(responses=dict(items)).runtime_metadata()
        items = [('a.wav', 'first'), ('b.wav', 'second')]
        self.assertTrue(metadata(items)['cacheable'])
        self.assertEqual(metadata(items), metadata(reversed(items)))
        self.assertNotEqual(metadata(items)['digest'], metadata(items[:1])['digest'])

    def test_dynamic_asr_bypasses_cache(self):
        text = self.sample.training_transcript
        for name, responses in [('callable', lambda path: text), ('sequence', [text] * 4)]:
            with self.subTest(name=name):
                self.asr = MockASRBackend(responses=responses)
                meta = self.asr.runtime_metadata()
                self.assertFalse(meta['cacheable'])
                self.assertNotEqual(meta['digest'], MockASRBackend(responses=responses).runtime_metadata()['digest'])
                runner = self.runner()
                runner.clean_cache = Mock(wraps=runner.clean_cache)
                for i in range(2):
                    result = runner.run_sample(replace(self.sample, sample_variant_id=f'{name}-{i}'))
                    self.assertEqual(result.status, 'committed')
                    self.assertNotIn('clean_cache_hit', [a.stage for a in result.attempts])
                runner.clean_cache.get.assert_not_called()
                runner.clean_cache.put.assert_not_called()

    def test_conflicting_verified_wav_preserves_original(self):
        runner = self.runner()
        cache = runner.clean_cache
        kwargs = dict(duration_sec=1, sample_rate=16000, actual_tts_adapter='tts', actual_tts_digest='t',
                      actual_tts_is_mock=True, actual_verifier_adapter='asr', actual_verifier_digest='v',
                      actual_verifier_is_mock=True, clean_signal_metrics={}, clean_asr_metrics={})
        first = runner.run_sample(self.sample)
        other = runner.run_sample(replace(self.sample, sample_variant_id='other', augmentation_seed=1))
        self.assertNotEqual(first.clean_audio_sha256, other.clean_audio_sha256)
        cache.put('same', first.clean_audio_path, clean_audio_sha256=first.clean_audio_sha256, **kwargs)
        self.assertIs(cache.put('same', other.clean_audio_path, clean_audio_sha256=other.clean_audio_sha256,
                                **kwargs), False)
        self.assertEqual(cache.get('same', allow_mock_commit=True).clean_audio_sha256, first.clean_audio_sha256)
