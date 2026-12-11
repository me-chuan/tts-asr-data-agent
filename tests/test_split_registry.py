"""Persistent split ownership across manifests, synthesis, and clean resume."""
from dataclasses import replace
import hashlib
import json
import sqlite3
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

from tts_asr_agent.audio import compute_pcm_float32_sha256, file_hash
from tts_asr_agent.backends import MockASRBackend
from tts_asr_agent.errors import SplitLeakageError
from tts_asr_agent.models import BatchPlan, DatasetPolicy, SampleSpec
from tts_asr_agent.pipeline import PipelineRunner
from tts_asr_agent.split_registry import GlobalSplitRegistry


class SplitRegistryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.policy = DatasetPolicy('en', 'general', str(self.root / 'out'))
        self.registry = GlobalSplitRegistry(self.root / 'registry.db')
        self.ref = self.root / 'reference.wav'
        with wave.open(str(self.ref), 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\x10\x00' * 1600)
        self.sample = SampleSpec('one', 'first', 'en', 'general', 'family1', 'clean',
                                 'hello world', 'hello world', speaker_id='speaker1', source_id='rec1',
                                 reference_audio=str(self.ref), rt60_sec=0.1)
        self.other = replace(self.sample, sample_id='two', batch_id='second', text_family_id='family2',
                             training_transcript='another sentence', tts_input='another sentence',
                             speaker_id='speaker2', source_id='rec2', reference_audio=None, split='test')

    def runner(self, **kwargs):
        return PipelineRunner(self.policy, asr_backend=MockASRBackend('hello world'), allow_mock_commit=True, **kwargs)

    def manifest(self, name, *rows):
        path = self.root / name
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return path

    def test_cross_batch_and_replay(self):
        first = self.runner().run_sample(self.sample)
        self.assertEqual(first.commit_outcome, 'inserted')
        runner = self.runner()
        self.assertEqual(runner.run_sample(self.sample).commit_outcome, 'already_identical')
        for path in (first.clean_audio_path, first.augmented_audio_path):
            pcm = compute_pcm_float32_sha256(Path(path))
            self.assertTrue(runner.split_registry.check_identities({'pcm_float32_sha256': [pcm]}, 'val'))
        self.assertTrue(runner.split_registry.check_identities({'reference_audio_hash': [file_hash(str(self.ref))]}, 'val'))
        copy = self.root / 'copy.wav'
        copy.write_bytes(self.ref.read_bytes())
        with patch.object(runner.tts_backend, 'synthesize', side_effect=AssertionError('called TTS')):
            for split in ('val', 'test'):
                for update in (dict(sample_id='one'), dict(text_family_id='family1'), dict(source_id='rec1'),
                               dict(speaker_id='speaker1'), dict(reference_audio=str(copy)),
                               dict(training_transcript='HELLO WORLD', tts_input='HELLO WORLD')):
                    with self.subTest(split=split, update=update), self.assertRaises(SplitLeakageError):
                        runner.run_sample(replace(self.other, split=split, **update))

    def test_resume_checks_sample_and_clean_pcm(self):
        first = self.runner().run_sample(self.sample)
        runner = self.runner()
        with self.assertRaises(SplitLeakageError):
            runner.resume_from_clean(replace(self.other, speaker_id='speaker1'), 'never-opened.wav')
        with self.assertRaises(SplitLeakageError):
            runner.resume_from_clean(self.other, first.clean_audio_path)

    def test_holdout_manifest_and_metadata(self):
        alias = '/mnt/corpus/held.wav'
        pcm = compute_pcm_float32_sha256(self.ref)
        holdout = self.manifest('test_all.jsonl', dict(id='rover__held', family='ami', uttid='utterance',
                                                     source_metadata={'hf_uttid': 'nested'}, audio='/aistor' + alias))
        meta = self.manifest('test_metadata.jsonl', dict(id='held', parent_id='parent', speaker_id='spk',
                                                       pcm_float32_sha256=pcm))
        self.assertEqual(self.registry.import_holdout_manifest(holdout, metadata_path=meta), 1)
        for kind, key in [('canonical_path', alias), ('sample_id', 'held'), ('sample_id', 'ami|uttid|utterance'),
                          ('sample_id', 'ami|uttid|nested'), ('source_recording_id', 'parent'), ('speaker_id', 'spk'), ('pcm_float32_sha256', pcm)]:
            with self.subTest(kind=kind, key=key):
                hits = self.registry.check_identities({kind: [key]}, 'train')
                self.assertEqual([hit.existing_split for hit in hits], ['test'])
        runner = self.runner(split_registry=self.registry)
        with patch.object(runner.tts_backend, 'synthesize', side_effect=AssertionError('called TTS')):
            with self.assertRaises(SplitLeakageError):
                runner.run_sample(self.sample)  # only decoded reference PCM matches

    def test_precomputed_holdout_pcm_skips_wav_reads(self):
        with wave.open(str(self.ref), 'wb') as wav:
            wav.setparams((1, 2, 44100, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\x10\x00' * 4410)
        pcm = 'a' * 64
        manifest = self.manifest('holdout.jsonl', dict(audio=self.ref.name, pcm_sha256=pcm))
        with patch('tts_asr_agent.split_registry.file_hash', wraps=file_hash) as raw_hash, \
                patch('tts_asr_agent.split_registry.compute_pcm_float32_sha256') as pcm_hash:
            self.registry.import_holdout_manifest(manifest, use_precomputed_hashes=True)
            raw_hash.assert_called_once_with(str(manifest))  # receipt only
            pcm_hash.assert_not_called()
        for kind, key in [('pcm_float32_sha256', pcm), ('canonical_path', str(self.ref))]:
            self.assertTrue(self.registry.check_identities({kind: [key]}, 'train'))
        with patch.dict(sys.modules, {'soxr': None}), self.assertRaisesRegex(ValueError, 'soxr'):
            self.registry.import_holdout_manifest(manifest, use_precomputed_hashes=False)

    def test_audit_uses_joined_metadata_hashes_without_reading_wav(self):
        with wave.open(str(self.ref), 'wb') as wav:
            wav.setparams((1, 2, 44100, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\x10\x00' * 4410)
        audit = self.manifest('audit_manifest.jsonl', dict(id='rover__held', audio=self.ref.name))
        metadata = self.manifest('metadata.jsonl', dict(sample_id='held', pcm_sha256='a' * 64, audio_sha256='b' * 64))
        with patch('tts_asr_agent.split_registry.file_hash', wraps=file_hash) as raw_hash, \
                patch('tts_asr_agent.split_registry.compute_pcm_float32_sha256') as pcm_hash:
            self.assertEqual(self.registry.import_holdout_manifest(
                audit, split='test', metadata_path=metadata, use_precomputed_hashes=True), 1)
            raw_hash.assert_called_once_with(str(audit))
            pcm_hash.assert_not_called()
        for kind, key in [('pcm_float32_sha256', 'a' * 64), ('reference_audio_hash', 'b' * 64)]:
            self.assertTrue(self.registry.check_identities({kind: [key]}, 'train'))

    def test_source_manifest_guard(self):
        self.registry.register_identities({'speaker_id': ['held']}, 'test', 'holdout')
        renamed = self.manifest('innocent.jsonl', {}, dict(speaker_id='held'))
        for split in ('diag', 'train'):
            for path in (self.root / 'openasr_rsi_v2/data/dev.jsonl', self.root / 'dev_small.jsonl', renamed):
                with self.subTest(split=split, path=path), self.assertRaises(SplitLeakageError):
                    self.registry.assert_safe_source_manifest(path, intended_split=split)

    def test_rover_rejoins_selected_rows_atomically(self):
        rover = self.manifest('rover.jsonl', dict(id='rover__selected'))
        self.registry.register_identities({'source_recording_id': ['held']}, 'test', 'holdout')
        for candidate, group in [('held', 'safe'), ('safe', 'held')]:
            candidates = self.manifest('candidates.jsonl', dict(id='selected', recording_id=candidate))
            metadata = self.manifest('train_metadata.jsonl', dict(id='selected', groups=[group]))
            with self.subTest(candidate=candidate, group=group), self.assertRaises(SplitLeakageError):
                self.registry.import_rover_manifest(rover, candidates_path=candidates, train_metadata_path=metadata)
            self.assertFalse(self.registry.check_identities({'sample_id': ['selected']}, 'test'))

    def test_pcm_float32_golden_and_non_16k_rejection(self):
        values = [-32768, -1, 0, 32767]
        expected = hashlib.sha256(b''.join(struct.pack('<f', n / 32768) for n in values)).hexdigest()
        for rate in (16000, 8000):
            with wave.open(str(self.ref), 'wb') as wav:
                wav.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
                wav.writeframes(struct.pack('<4h', *values))
            if rate == 16000:
                self.assertEqual(compute_pcm_float32_sha256(self.ref), expected)
            else:
                with self.assertRaisesRegex(ValueError, '16000'):
                    compute_pcm_float32_sha256(self.ref)
                with patch.dict(sys.modules, {'soxr': None}), self.assertRaisesRegex(ValueError, 'soxr'):
                    compute_pcm_float32_sha256(self.ref, require_16k=False)

    def test_validation_manifest_conflicts(self):
        for split in ('val', 'validation'):
            self.registry.register_identities({'speaker_id': [split]}, split, 'holdout')
            path = self.manifest('source.jsonl', dict(speaker_id=split))
            with self.subTest(split=split), self.assertRaises(SplitLeakageError):
                self.registry.assert_safe_source_manifest(path, intended_split='train')

    def test_moved_manifest_with_relative_path_matched_by_digest(self):
        path = self.manifest('original.jsonl', dict(audio='relative.wav'))
        self.registry.import_holdout_manifest(path)
        moved = self.root / 'elsewhere' / 'renamed.jsonl'
        moved.parent.mkdir()
        path.rename(moved)
        with self.assertRaises(SplitLeakageError):
            self.registry.assert_safe_source_manifest(moved, intended_split='train')

    def test_rover_requires_complete_metadata_and_candidates(self):
        rover = self.manifest('rover.jsonl', dict(id='rover__x'), dict(id='rover__y'))
        full = self.manifest('full.jsonl', dict(id='x'), dict(id='y'))
        partial = self.manifest('partial.jsonl', dict(id='x'))
        for candidates, metadata in ((full, None), (partial, full), (full, partial)):
            with self.subTest(candidates=candidates, metadata=metadata):
                with self.assertRaises(ValueError):
                    self.registry.import_rover_manifest(rover, candidates_path=candidates, train_metadata_path=metadata)
                self.assertFalse(self.registry.check_identities({'sample_id': ['x', 'y']}, 'test'))

    def stereo_copy(self):
        path = self.root / 'stereo.wav'
        with wave.open(str(path), 'wb') as wav:
            wav.setparams((2, 2, 16000, 0, 'NONE', 'not compressed'))
            wav.writeframes(struct.pack('<hh', 16, 16) * 1600)
        self.assertNotEqual(file_hash(str(path)), file_hash(str(self.ref)))
        return path

    def test_heldout_augmentation_pcm_blocked(self):
        self.registry.import_holdout_manifest(self.manifest('holdout.jsonl', dict(audio=str(self.ref))))
        path = str(self.stereo_copy())
        runner = self.runner(split_registry=self.registry)
        for assets in (dict(noise_path=path, snr_db=10), dict(rir_path=path)):
            with self.subTest(assets=assets), patch.object(runner.tts_backend, 'synthesize') as tts:
                with self.assertRaises(SplitLeakageError):
                    runner.run_sample(replace(self.sample, reference_audio=None, **assets))
                tts.assert_not_called()

    def test_non_16k_noise_with_pcm_holdouts_fails_closed(self):
        self.registry.import_holdout_manifest(self.manifest('holdout.jsonl', dict(audio=str(self.ref))))
        self.assert_non_16k_noise_blocked(self.sample)

    def test_non_16k_noise_with_only_same_split_pcm_holdout_fails_closed(self):
        self.registry.register_identities({'pcm_float32_sha256': [compute_pcm_float32_sha256(self.ref)]},
                                          'test', 'holdout')
        self.assert_non_16k_noise_blocked(replace(self.sample, split='test'))

    def assert_non_16k_noise_blocked(self, sample):
        noise = self.root / 'noise.wav'
        with wave.open(str(noise), 'wb') as wav:
            wav.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\x10\x00' * 800)
        runner = self.runner(split_registry=self.registry)
        with patch.object(runner.tts_backend, 'synthesize') as synth:
            with self.assertRaisesRegex(SplitLeakageError, 'protected PCM'):
                runner.run_sample(replace(sample, reference_audio=None, noise_path=str(noise), snr_db=10))
            synth.assert_not_called()

    def test_batch_local_pcm_conflict_before_synthesis(self):
        second = replace(self.other, batch_id=self.sample.batch_id, reference_audio=str(self.stereo_copy()))
        plan = BatchPlan(self.sample.batch_id, self.policy.policy_version, ('clean',), (self.sample, second))
        runner = self.runner()
        with patch.object(runner.tts_backend, 'synthesize') as tts:
            with self.assertRaisesRegex(SplitLeakageError, 'pcm_float32_sha256'):
                runner.run_batch(plan)
            tts.assert_not_called()

    def test_legacy_ledger_auto_backfill(self):
        runner = self.runner()
        result = runner.run_sample(self.sample)
        self.assertEqual(result.commit_outcome, 'inserted')
        path = runner.split_registry.db_path
        with sqlite3.connect(path) as db:
            db.execute('DROP TABLE split_indexed_records')
            db.execute('DROP TABLE split_identities')
        migrated = GlobalSplitRegistry(path)
        for kind, key in [('sample_id', 'one'), ('speaker_id', 'speaker1'),
                          ('reference_audio_hash', file_hash(str(self.ref))),
                          ('pcm_float32_sha256', compute_pcm_float32_sha256(result.clean_audio_path))]:
            with self.subTest(kind=kind):
                self.assertTrue(migrated.check_identities({kind: [key]}, 'test'))

    def test_reference_mutation_after_preflight_blocks_tts(self):
        runner = self.runner()
        write_preflight = runner._write_preflight

        def mutate(ctx, prepared):
            write_preflight(ctx, prepared)
            self.ref.write_bytes(self.stereo_copy().read_bytes())

        with patch.object(runner, '_write_preflight', side_effect=mutate), patch.object(runner.tts_backend, 'synthesize') as tts:
            with self.assertRaisesRegex(SplitLeakageError, 'reference_audio_hash'):
                runner.run_sample(self.sample)
            tts.assert_not_called()
