"""Clean edit branches must earn their own signal and transcript evidence."""
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tts_asr_agent import (BackendInfraError, BatchPlan, CommandSpeechEditBackend, ConditionProfile,
                           CriticalSpanSpec, DatasetPolicy, EditSpec, MockBackendPublishError,
                           MockSpeechEditBackend, PipelineRunner, SQLiteCommitLedger, SampleSpec,
                           TargetPhenomenonSpec)
from tts_asr_agent import LedgerIntegrityError
from tts_asr_agent.editors import edited_sample
from tts_asr_agent.audio import AudioData, read_wav, write_wav, file_hash
from tts_asr_agent.backends import MockASRBackend
from tts_asr_agent.config import load_config


OLD = 'please send fifteen tokens today'
NEW = OLD.replace('fifteen', 'fifty')
CHANGE = EditSpec('content_changing', 'replace_span', 'count', 'fifty')
PAUSE = EditSpec('content_preserving', 'insert_pause')


class EditBranchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.policy = DatasetPolicy('en', 'test', tmp.name)
        self.parent = SampleSpec('parent', 'batch', 'en', 'test', 'family', 'clean', OLD, OLD,
            target_phenomenon=TargetPhenomenonSpec('minimal_pair_confusion', (
                CriticalSpanSpec('count', 'number', 'fifteen', ('fifteen',), ('fifty',)),)))
        self.editor = MockSpeechEditBackend()
        self.editor.edit = Mock(wraps=self.editor.edit)
        self.heard = NEW
        self.runner = PipelineRunner(self.policy, asr_backend=MockASRBackend(responses=lambda _: self.heard),
                                     edit_backend=self.editor, allow_mock_commit=True)
        plan = BatchPlan('batch', self.policy.policy_version, ('clean',), (self.parent,))
        parent, = self.runner.run_batch(plan, clean_only=True)
        self.assertEqual(parent.status, 'clean_verified')
        self.path = Path(parent.clean_audio_path)
        self.ledger = self.runner.committer.ledger

    def branch(self, spec=CHANGE, **kwargs):
        return self.runner.run_edit_branch(self.parent, self.path, spec, new_variant_id='child', **kwargs)

    def assert_no_delivery(self):
        self.assertEqual(self.ledger.count(), 0)
        with closing(sqlite3.connect(self.ledger.db_path)) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM clean_artifacts').fetchone(), (1,))
        self.assertEqual(list((self.runner.last_run_dir / 'augmented').iterdir()), [])

    def check_committed(self, result, spec, transcript):
        self.assertEqual(result.status, 'committed')
        self.assertNotEqual(result.sample_id, self.parent.sample_id)
        self.assertNotEqual(result.variant_id, self.parent.variant_id)
        row = self.ledger.get_clean_artifact(result.clean_audio_sha256, sample_id=result.sample_id,
                                             variant_id=result.variant_id)
        self.assertEqual(row['parent_clean_audio_sha256'], file_hash(str(self.path)))
        meta = json.loads(row['edit_provenance_json'])
        self.assertEqual(meta['edit_spec'], spec.to_dict())
        self.assertEqual((meta['parent_sample_id'], meta['parent_variant_id']), ('parent', 'parent'))
        self.assertEqual(meta['source_family_id'], self.parent.text_family_id)
        stages = {a.stage: a.report for a in result.attempts}
        self.assertIn('words_per_sec', stages['clean_audio'].metrics)
        self.assertTrue(stages['clean_asr'].metrics['whole_transcript_exact'])
        self.assertTrue(stages['clean_asr'].metrics['critical_span_match'])
        self.assertEqual(stages['final_asr'].status, 'accepted')
        self.assertTrue(Path(result.augmented_audio_path).is_file())
        samples = json.loads((self.runner.last_run_dir / 'preflight.json').read_text())['samples']
        sample = next(i['sample'] for i in samples if i['sample']['sample_variant_id'] == result.variant_id)
        self.assertEqual(sample['text_family_id'], self.parent.text_family_id)
        self.assertEqual(sample['training_transcript'], transcript)
        self.assertEqual(sample['tts_input'], transcript)

    def test_changed_span_and_fanout(self):
        profiles = [ConditionProfile(id_, 'test') for id_ in ('clean', 'other')]
        results = self.branch(condition_profiles=profiles)
        self.editor.edit.assert_called_once()
        self.assertEqual(self.ledger.count(), 2)
        self.assertEqual(results[0].variant_id, 'child__clean')
        self.assertEqual([r.condition_profile_id for r in results], ['clean', 'other'])
        for result in results:
            self.check_committed(result, CHANGE, NEW)
            span, = result.critical_spans
            self.assertEqual(span['canonical_written'], 'fifty')
            self.assertEqual(span['accepted_spoken_forms'], ['fifty'])
            self.assertIn('fifteen', span['confusable_alternatives'])

        def ids(rows):
            return {r.condition_profile_id: (r.variant_id, r.sample_id) for r in rows}
        self.assertEqual(ids(results), ids(self.branch(condition_profiles=profiles[::-1])))

    def test_child_mutation_between_siblings(self):
        complete = self.runner._complete_clean

        def mutate_after_delivery(ctx, item, clean, attempts, report):
            result = complete(ctx, item, clean, attempts, report)
            self.assertEqual(result.status, 'committed')
            Path(clean.path).write_bytes(b'changed')
            return result

        profiles = [ConditionProfile(name, 'test') for name in ('clean', 'other')]
        with patch.object(self.runner, '_complete_clean', side_effect=mutate_after_delivery) as deliver:
            first, second = self.branch(condition_profiles=profiles)
        deliver.assert_called_once()
        self.assertEqual((first.status, second.status), ('committed', 'infra_failed'))
        failure, = [a for a in second.attempts if a.stage == 'edit_integrity']
        self.assertEqual(failure.status, 'infra_failure')
        self.assertIn('child_integrity_failed', failure.report.failure_codes)
        self.assertEqual(self.ledger.count(), 1)

    def test_bad_profile_does_not_block_sibling(self):
        bad, good = self.branch(condition_profiles=[ConditionProfile('noise', 'test', noise_class='traffic'),
                                                    ConditionProfile('clean', 'test')])
        self.assertEqual(bad.status, 'quarantined')
        attempt, = bad.attempts
        self.assertIn('condition_noise_asset_required', attempt.report.failure_codes)
        self.check_committed(good, CHANGE, NEW)
        self.editor.edit.assert_called_once()
        self.assertEqual(self.ledger.count(), 1)

    def test_both_surfaces_must_change(self):
        for field in ('replacement_written', 'replacement_spoken'):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'change both'):
                self.branch(replace(CHANGE, **{field: 'fifteen'}))
        self.editor.edit.assert_not_called()

    def test_target_at_wrong_position(self):
        self.heard = 'please send tokens fifty today'
        result = self.branch()
        self.assertEqual(result.status, 'quarantined')
        self.assertIn('edited_spoken_target_mismatch', result.attempts[-1].report.failure_codes)
        self.assert_no_delivery()

    def test_case_and_overlap_in_span_selection(self):
        for text, form, ambiguous in [('Ten plus ten', 'ten', True), ('very very very', 'very very', True),
                                      ('Ten', 'ten', False)]:
            with self.subTest(text=text):
                target = self.parent.target_phenomenon
                span = replace(target.critical_spans[0], canonical_written=form, accepted_spoken_forms=(form,))
                parent = replace(self.parent, training_transcript=text, tts_input=text,
                                 target_phenomenon=replace(target, critical_spans=(span,)))
                if ambiguous:
                    with self.assertRaisesRegex(ValueError, 'unambiguous'):
                        edited_sample(parent, CHANGE, 'child')
                else:
                    child = edited_sample(parent, CHANGE, 'child')
                    self.assertEqual((child.training_transcript, child.tts_input), ('fifty', 'fifty'))

    def test_preserving(self):
        self.heard = OLD
        self.check_committed(self.branch(PAUSE), PAUSE, OLD)

    def test_unchanged_target_and_damaged_context(self):
        for heard in (OLD, NEW.replace('today', 'away'), NEW.replace('please ', '')):
            with self.subTest(heard=heard):
                self.heard = heard
                result = self.branch()
                self.assertEqual(result.status, 'quarantined')
                report = result.attempts[-1].report
                self.assertFalse(report.metrics['whole_transcript_exact'])
                if heard == OLD:
                    self.assertIn('confusable_alternative_detected', report.failure_codes)
                self.assert_no_delivery()

    def test_invalid_signal_and_tempo(self):
        def corrupt(src, dst, spec, seed):
            audio = read_wav(str(src))
            samples = audio.samples * 10 if stretch else (0.,) * len(audio.samples)
            write_wav(str(dst), AudioData(audio.sample_rate, samples))
        self.editor.transform_fn = corrupt
        for stretch, code in ((False, 'near_silence'), (True, 'speaking_rate_out_of_range')):
            with self.subTest(stretch=stretch):
                result = self.branch()
                self.assertEqual(result.status, 'quarantined')
                self.assertIn(code, result.attempts[-1].report.failure_codes)
                self.assert_no_delivery()

    def test_preflight_blocks_invalid_spoken_replacement(self):
        result = self.branch(EditSpec('content_changing', 'replace_span', 'count', '$50'))
        self.assertEqual(result.status, 'quarantined')
        self.assertIn('unexpanded_numeric_symbol', result.attempts[0].report.failure_codes)
        self.editor.edit.assert_not_called()
        self.assert_no_delivery()

    def test_digit_only_spoken_preflight(self):
        result = self.branch(replace(CHANGE, replacement_spoken='50'))
        self.assertEqual(result.status, 'quarantined')
        self.assertIn('unexpanded_numeric_symbol', result.attempts[0].report.failure_codes)
        self.editor.edit.assert_not_called()
        self.assert_no_delivery()

    def test_unicode_decimal_replacement_quarantined_before_edit(self):
        result = self.branch(replace(CHANGE, replacement_spoken='５０'))
        self.assertEqual(result.status, 'quarantined')
        self.assertIn('unexpanded_numeric_symbol', result.attempts[0].report.failure_codes)
        self.editor.edit.assert_not_called()
        self.assert_no_delivery()

    def test_parent_identity_and_axis1(self):
        for fields in ({'sample_id': '', 'sample_variant_id': 'parent'}, {'sample_variant_id': ''}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.runner.run_edit_branch(replace(self.parent, **fields), self.path, CHANGE, new_variant_id='child')
        with self.assertRaisesRegex(MockBackendPublishError, 'unauthenticated'):
            self.runner.run_edit_branch(replace(self.parent, text_family_id='other'), self.path, CHANGE,
                                        new_variant_id='child')
        for flag in (0, None):
            with self.subTest(flag=flag), closing(sqlite3.connect(self.ledger.db_path)) as db:
                db.execute('UPDATE clean_artifacts SET axis1_verified=?', (flag,))
                db.commit()
                with self.assertRaisesRegex(MockBackendPublishError, 'unauthenticated'):
                    self.branch()
        self.editor.edit.assert_not_called()
        self.assert_no_delivery()

    def test_authenticates_parent_bytes_and_both_ids(self):
        forged = self.root / 'forged.wav'
        forged.write_bytes(self.path.read_bytes() + b'changed')
        for sample, path in ((self.parent, forged), (replace(self.parent, sample_id='other', sample_variant_id='parent'), self.path),
                             (replace(self.parent, sample_variant_id='other'), self.path)):
            with self.subTest(sample=sample, path=path), self.assertRaises(MockBackendPublishError):
                self.runner.run_edit_branch(sample, path, CHANGE, new_variant_id='child')
        self.editor.edit.assert_not_called()
        self.assert_no_delivery()

    def test_retry_has_pristine_input(self):
        original = self.path.read_bytes()
        def transform(src, dst, spec, seed):
            master = self.runner.last_run_dir / 'parent.wav'
            self.assertNotEqual(src, master)
            self.assertEqual(master.stat().st_mode & 0o222, 0)
            self.assertEqual(src.read_bytes(), original)
            if self.editor.edit.call_count == 1:
                src.write_bytes(b'damaged')
                self.assertEqual(master.read_bytes(), original)
                raise BackendInfraError('retry')
            shutil.copyfile(src, dst)
        self.editor.transform_fn = transform
        result = self.branch()
        self.check_committed(result, CHANGE, NEW)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual([(a.attempt, a.status) for a in result.attempts if a.stage == 'speech_edit'],
                         [(1, 'infra_failure'), (2, 'accepted')])

    def test_verified_child_mutation_fails_closed(self):
        verify = self.runner._verify_edit_axis1
        def mutate(item, artifact, attempts, spec):
            report = verify(item, artifact, attempts, spec)
            self.assertEqual(report.status, 'accepted')
            Path(artifact.path).write_bytes(b'changed')
            return report
        with patch.object(self.runner, '_verify_edit_axis1', side_effect=mutate):
            self.assertEqual(self.branch().status, 'infra_failed')
        self.assert_no_delivery()

    def test_contradictory_editor_attestations(self):
        # Stand in for production backends and an authenticated production parent.
        self.runner.allow_mock_commit = False
        self.runner.tts_backend.is_mock = self.runner.asr_backend.is_mock = self.editor.is_mock = False
        with closing(sqlite3.connect(self.ledger.db_path)) as db:
            db.execute('UPDATE clean_artifacts SET actual_tts_is_mock=0')
            db.commit()
        with self.assertRaisesRegex(MockBackendPublishError, 'mock editor'):
            self.branch()
        self.editor.edit.assert_not_called()
        self.editor.runtime_metadata = Mock(return_value={'is_mock': False})
        self.editor.edit.return_value = {'is_mock': True}
        with self.assertRaisesRegex(MockBackendPublishError, 'mock edit result'):
            self.branch()
        self.editor.edit.assert_called_once()
        self.assert_no_delivery()

    def test_retry_budget(self):
        self.editor.edit.side_effect = BackendInfraError('offline')
        result = self.branch()
        self.assertEqual(result.status, 'infra_failed')
        self.assertEqual(self.editor.edit.call_count, self.policy.max_infra_attempts)
        self.assertEqual([(a.attempt, a.status) for a in result.attempts if a.stage == 'speech_edit'],
                         [(i + 1, 'infra_failure') for i in range(self.policy.max_infra_attempts)])
        self.assert_no_delivery()


class EditorContractTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.script = self.root / 'editor.py'
        self.command = ['/usr/bin/python3', str(self.script)]
        self.src = self.root / 'source.wav'
        write_wav(str(self.src), AudioData(16000, (.1,) * 4000))
        self.dst = self.root / 'edited.wav'

    def invoke(self, backend):
        return backend.edit(clean_audio_path=self.src, source_transcript=OLD, edit_spec=PAUSE,
                            output_path=self.dst, seed=7)

    @patch.dict(os.environ, {'PYTHONPATH': '/ambient-module-directory'})
    def test_command_flags_environment_and_placeholders(self):
        self.script.write_text('import json, os, shutil, sys\n'
            'env = os.environ\n'
            'assert "PYTHONPATH" not in env\n'
            'assert env["EDIT_SEED"] == "7" and json.loads(env["EDIT_SPEC_JSON"])["operation"] == "insert_pause"\n'
            'if sys.argv[1].startswith("--"):\n'
            '    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n'
            '    assert args["--source-transcript"] == env["EDIT_SOURCE_TRANSCRIPT"]\n'
            '    shutil.copyfile(args["--clean-audio"], args["--output-path"])\n'
            'else:\n'
            '    shutil.copyfile(*sys.argv[1:])\n')
        for tokens in ([], ['{clean_audio}', '{output_path}']):
            metadata = self.invoke(CommandSpeechEditBackend(self.command + tokens))
            self.assertEqual(metadata['script_sha256'], file_hash(str(self.script)))
            self.assertEqual(metadata['executable_sha256'], file_hash('/usr/bin/python3'))
            self.assertEqual(self.dst.read_bytes(), self.src.read_bytes())

    @patch.dict(os.environ, {'BASH_ENV': 'ambient', 'NODE_OPTIONS': 'ambient', 'LD_AUDIT': 'ambient'})
    def test_editor_launcher_environment_and_node_script(self):
        captured = self.root / 'env.json'
        self.script.write_text('import json, os, shutil, sys\n'
            'with open(sys.argv[3], "w") as out:\n'
            '    json.dump({k: os.environ[k] for k in ("BASH_ENV", "NODE_OPTIONS", "LD_AUDIT") if k in os.environ}, out)\n'
            'shutil.copyfile(*sys.argv[1:3])\n')
        for extra in ({}, {'BASH_ENV': 'explicit'}, {'NODE_OPTIONS': 'explicit'}):
            with self.subTest(extra=extra):
                self.invoke(CommandSpeechEditBackend(self.command + ['{clean_audio}', '{output_path}', str(captured)],
                                                     extra_env=extra))
                self.assertEqual(json.loads(captured.read_text()), extra)

        # Cover node installed as a symlink to a versioned binary, without requiring Node.
        binary = self.root / 'node-v20'
        binary.touch(mode=0o755)
        (self.root / 'node').symlink_to(binary)
        with self.assertRaisesRegex(ValueError, 'fixed file'):
            CommandSpeechEditBackend(['node', '{script}'], extra_env={'PATH': str(self.root)})

    def test_invalid_command_and_timeout(self):
        for command, timeout in (([], 1), (['/usr/bin/python3', '-c', 'pass'], 1), (self.command, False),
                                 (self.command, 0), (self.command, -1), (self.command, float('nan'))):
            with self.subTest(command=command, timeout=timeout), self.assertRaises(ValueError):
                CommandSpeechEditBackend(command, timeout_sec=timeout)

    def test_placeholders_cannot_select_executable_or_script(self):
        for tokens in (['{clean_audio}'], ['/usr/bin/python3', '-u', '{clean_audio}']):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                CommandSpeechEditBackend(tokens)

    def test_invalid_command_wav(self):
        wav = bytearray(self.src.read_bytes())
        wav[24:28] = bytes(4)  # PCM sample rate in the fmt chunk
        for payload in (b'not a wav', wav):
            self.src.write_bytes(payload)
            self.script.write_text('import shutil, sys; shutil.copyfile(*sys.argv[1:])')
            with self.subTest(size=len(payload)), self.assertRaises(BackendInfraError) as error:
                self.invoke(CommandSpeechEditBackend(self.command + ['{clean_audio}', '{output_path}']))
            self.assertEqual(error.exception.stage, 'speech_edit')

    def test_editor_wav_trailing_partial_frame(self):
        wav = bytearray(self.src.read_bytes())
        size = wav.index(b'data') + 4
        length = int.from_bytes(wav[size:size + 4], 'little')
        wav[size:size + 4] = (length + 1).to_bytes(4, 'little')
        wav.extend(bytes(2))  # One extra PCM byte and one RIFF padding byte.
        wav[4:8] = (len(wav) - 8).to_bytes(4, 'little')
        malformed = self.root / 'partial.wav'
        malformed.write_bytes(wav)
        self.script.write_text('import shutil, sys; shutil.copyfile(*sys.argv[1:])')
        with self.assertRaisesRegex(BackendInfraError, 'partial editor WAV frame'):
            self.invoke(CommandSpeechEditBackend(self.command + [str(malformed), '{output_path}']))

    def test_command_infra_failures(self):
        for body, timeout in [('import time; time.sleep(2)', .05), ('raise SystemExit(2)', 3), ('pass', 3)]:
            self.script.write_text(body)
            shutil.copyfile(self.src, self.dst)  # stale output must not count
            with self.subTest(body=body), self.assertRaises(BackendInfraError):
                self.invoke(CommandSpeechEditBackend(self.command, timeout))

    def test_config_and_production_editor_lockout(self):
        self.script.write_text('pass')
        backend = CommandSpeechEditBackend(self.command)
        digest = backend.runtime_metadata()['command_digest']
        config = self.root / 'config.json'
        config.write_text(json.dumps({'policy': {'language': 'en', 'domain': 'test', 'output_root': str(self.root),
                                                 'approved_editor_digests': [digest]}}))
        policy, _, _ = load_config(str(config))
        self.assertEqual(policy.approved_editor_digests, (digest,))
        PipelineRunner(policy, edit_backend=backend)
        with self.assertRaisesRegex(MockBackendPublishError, 'mock editor'):
            PipelineRunner(replace(policy, approved_editor_digests=()), edit_backend=MockSpeechEditBackend())
        for mock_ok in (False, True):
            with self.assertRaisesRegex(MockBackendPublishError, 'digest'):
                PipelineRunner(replace(policy, approved_editor_digests=('unapproved',)), edit_backend=backend,
                               allow_mock_commit=mock_ok)

    def test_migrates_existing_artifact_and_preserves_binding(self):
        path = self.root / 'old.sqlite3'
        with closing(sqlite3.connect(path)) as db:
            db.execute('''CREATE TABLE clean_artifacts(clean_audio_sha256 TEXT, sample_id TEXT, variant_id TEXT,
                run_id TEXT, clean_audio_path TEXT, actual_tts_adapter TEXT, actual_tts_is_mock INTEGER,
                actual_tts_digest TEXT, created_at TEXT, clean_gen_key TEXT,
                PRIMARY KEY(clean_audio_sha256,sample_id,variant_id))''')
            db.execute("INSERT INTO clean_artifacts VALUES ('hash','s','v','r','a.wav','adapter',0,'digest','now','key')")
            db.commit()
        ledger = SQLiteCommitLedger(path)
        row = ledger.get_clean_artifact('hash', sample_id='s', variant_id='v')
        self.assertEqual(row['clean_gen_key'], 'key')
        self.assertIsNone(row['parent_clean_audio_sha256'])
        self.assertIsNone(row['edit_provenance_json'])
        ledger.register_clean_artifact('new', 'child', 'v', 'r', 'b.wav', 'adapter', False, 'digest', 'key2',
                                       parent_clean_audio_sha256='hash', edit_provenance_json='{}')
        ledger.derive_clean_artifact_binding('new', source_sample_id='child', source_variant_id='v',
                                             target_sample_id='copy', target_variant_id='v', run_id='r')
        bound = ledger.get_clean_artifact('new', sample_id='copy', variant_id='v')
        self.assertEqual((bound['parent_clean_audio_sha256'], bound['edit_provenance_json']), ('hash', '{}'))


    def test_conflicting_lineage_is_not_idempotent(self):
        ledger = SQLiteCommitLedger(self.root / 'lineage.sqlite3')
        args = ('hash', 's', 'v', 'r', 'child.wav', 'adapter', False, 'digest', 'key')
        lineage = dict(parent_clean_audio_sha256='parent', edit_provenance_json='{}', text_family_id='family')
        ledger.register_clean_artifact(*args, **lineage)
        ledger.register_clean_artifact(*args, **lineage)
        for field in lineage:
            with self.subTest(field=field), self.assertRaises(LedgerIntegrityError):
                ledger.register_clean_artifact(*args, **{**lineage, field: 'different'})
        row = ledger.get_clean_artifact('hash', sample_id='s', variant_id='v')
        self.assertEqual({k: row[k] for k in lineage}, lineage)

    def test_conflicting_clean_tts_identity(self):
        ledger = SQLiteCommitLedger(self.root / 'identity.sqlite3')
        args = ('hash', 's', 'v', 'r', 'child.wav')
        identity = dict(actual_tts_adapter='adapter', actual_tts_digest='digest', actual_tts_is_mock=False)
        ledger.register_clean_artifact(*args, **identity)
        for field, value in [('actual_tts_adapter', 'other'), ('actual_tts_digest', 'different'),
                             ('actual_tts_is_mock', True)]:
            with self.subTest(field=field), self.assertRaises(LedgerIntegrityError):
                ledger.register_clean_artifact(*args, **{**identity, field: value})
        row = ledger.get_clean_artifact('hash', sample_id='s', variant_id='v')
        self.assertEqual({k: row[k] for k in identity}, identity)
