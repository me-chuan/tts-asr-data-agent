"""Phase 0 exit gates: exercise the real filesystem, WAL ledger and run receipts."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tts_asr_agent import BatchPlan, ConditionProfile, DatasetPolicy, MockBackendPublishError, PipelineRunner, SampleSpec
from tts_asr_agent.audio import AudioData, augment, file_hash, fsync_path_and_parents, read_wav, write_wav
from tts_asr_agent.backends import MockASRBackend
from tts_asr_agent.config import load_config
from tts_asr_agent.ledger import SQLiteCommitLedger
from tts_asr_agent.models import content_hash
from tts_asr_agent.errors import LedgerIntegrityError
from tts_asr_agent.pipeline import DatasetCommitter


def snapshot(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()}


def set_process_barrier(barrier):
    global writer_barrier
    writer_barrier = barrier


def write_pair(manifest, records):
    # Two independent writers per process; synchronize all six at the commit boundary.
    def write(record):
        committer = DatasetCommitter(manifest)
        writer_barrier.wait(timeout=30)
        return committer.commit(record).status

    with ThreadPoolExecutor(2) as threads:
        return list(threads.map(write, records))


def crash_at_commit_boundary(manifest, record, after_commit):
    committer = DatasetCommitter(manifest)
    def crash(*args):
        manifest.with_suffix('.crash').write_text('after commit' if after_commit else 'before commit')
        os._exit(1)

    if after_commit:
        committer.ledger.export_manifest = crash
    else:
        # Die after the INSERT has run but before SQLite commits its transaction.
        connect = committer.ledger._connect

        def crashable_connection():
            db = connect()
            db.create_function('crash', 0, crash)
            db.execute('CREATE TEMP TRIGGER crash AFTER INSERT ON committed_records BEGIN SELECT crash(); END')
            return db

        committer.ledger._connect = crashable_connection
    committer.commit(record)


class OutputTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / 'manifest.jsonl'

    def query(self, sql):
        with closing(sqlite3.connect(self.root / 'ledger.sqlite3')) as db:
            return db.execute(sql).fetchall()

    def projection(self):
        records = [json.loads(row) for row, in self.query(
            'SELECT record_json FROM committed_records ORDER BY dataset_id, sample_id, variant_id')]
        lines = self.manifest.read_text().splitlines() if self.manifest.exists() else []
        key = lambda r: (r['dataset_id'], r['sample_id'], r['variant_id'])
        self.assertEqual(sorted(map(json.loads, lines), key=key), records)
        for record in records:
            for prefix in ('audio', 'clean_audio'):
                self.assertEqual(file_hash(record[prefix + '_path']), record[prefix + '_sha256'])
        return records


class LedgerTest(OutputTest):
    def setUp(self):
        super().setUp()
        self.committer = DatasetCommitter(self.manifest)
        self.committer.ledger.start_run('run', 'dataset', 'batch', 'plan', 'policy', 'batch', self.root)
        self.record = dict(dataset_id='dataset', sample_id='sample', variant_id='variant', run_id='run',
                           spec_hash='spec', split='train', text_hash='text', training_transcript='Test.', acceptance_class='accepted_normal',
                           actual_tts_adapter="test-tts", actual_tts_digest="tts-v1",
                           actual_verifier_adapter="test-asr", actual_verifier_digest="asr-v1",
                           actual_tts_is_mock=False, actual_verifier_is_mock=False)
        for prefix, volume in [('audio', 0.1), ('clean_audio', 0.2)]:
            path = str(self.root / (prefix + '.wav'))
            write_wav(path, AudioData(16000, (volume, -volume) * 100))
            self.record.update({prefix + '_path': path, prefix + '_sha256': file_hash(path)})

    def race(self, records):
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(3, mp_context=ctx, initializer=set_process_barrier,
                                 initargs=(ctx.Barrier(6),)) as pool:
            pairs = [pool.submit(write_pair, self.manifest, records[i:i+2]) for i in (0, 2, 4)]
            return [status for pair in pairs for status in pair.result(timeout=60)]

    def test_race_identical(self):
        statuses = self.race([self.record] * 6)
        self.assertCountEqual(statuses, ['INSERTED'] + ['ALREADY_IDENTICAL'] * 5)
        self.assertEqual(self.projection(), [self.record])

    def test_race_distinct_projections(self):
        records = [dict(self.record, variant_id=str(i)) for i in range(6)]
        self.assertEqual(self.race(records), ['INSERTED'] * 6)
        # Inspect the last racing export; never repair before this assertion.
        self.assertEqual(self.projection(), records)

    def test_conflict_fields_independently_preserve_original(self):
        self.assertEqual(self.committer.commit(self.record).status, 'INSERTED')
        original = self.manifest.read_bytes()
        for change in [dict(split='dev'), dict(text_hash='other'), dict(spec_hash='other'), dict(training_transcript='Other.'),
                       dict(audio_path=self.record['clean_audio_path'], audio_sha256=self.record['clean_audio_sha256'])]:
            with self.subTest(change=change):
                result = self.committer.commit({**self.record, **change})
                self.assertEqual(result.status, 'CONFLICT')
                self.assertEqual(result.canonical_record, self.record)
                self.assertEqual(self.projection(), [self.record])
                self.assertEqual(self.manifest.read_bytes(), original)

    def test_fsync_through_output_root(self):
        path = self.root / 'runs' / 'run' / 'clean' / 'file.wav'
        path.parent.mkdir(parents=True)
        path.touch()
        synced = []
        with patch('os.fsync', side_effect=lambda fd: synced.append(os.fstat(fd).st_ino)):
            fsync_path_and_parents(path, self.root)
        self.assertEqual(synced, [p.stat().st_ino for p in (path, *list(path.parents)[:4])])

    def test_persisted_production_mode_survives_attribute_tampering(self):
        ledger = self.committer.ledger
        with self.assertRaises(AttributeError):
            ledger.allow_mock_commit = True
        ledger._allow_mock_commit = True
        mock = {**self.record, 'actual_tts_is_mock': True}
        with self.assertRaises(MockBackendPublishError):
            ledger.commit_variant(mock)
        self.assertEqual(ledger.count(), 0)
        ledger.commit_variant(self.record)
        with closing(sqlite3.connect(ledger.db_path)) as db, db:
            db.execute('UPDATE committed_records SET record_json=?', (json.dumps(mock),))
        with self.assertRaises(MockBackendPublishError):
            ledger.export_manifest(self.manifest)
        self.assertFalse(self.manifest.exists())

    def test_repair_manifest_from_sqlite(self):
        self.committer.commit(self.record)
        self.manifest.write_text('not even JSON\n')
        self.assertEqual(self.committer.ledger.export_manifest(self.manifest), 1)
        self.assertEqual(self.projection(), [self.record])
        self.manifest.unlink()
        second = dict(self.record, variant_id='z')
        self.assertEqual(self.committer.commit(second).status, 'INSERTED')
        self.assertEqual(self.projection(), [self.record, second])

    def test_invalid_artifacts_never_published(self):
        for prefix in ('audio', 'clean_audio'):
            path = Path(self.record[prefix + '_path'])
            original = path.read_bytes()
            for missing in (True, False):
                with self.subTest(prefix=prefix, missing=missing):
                    if missing:
                        path.unlink()
                    else:
                        path.write_bytes(original + b'changed')
                    with self.assertRaises(LedgerIntegrityError):
                        self.committer.commit(self.record)
                    self.assertEqual(self.projection(), [])
                    path.write_bytes(original)

    def test_production_rejects_incomplete_backend_identity(self):
        fields = [f'actual_{role}_{key}' for role in ('tts', 'verifier') for key in ('adapter', 'digest')]
        ledger = self.committer.ledger
        with self.assertRaises(MockBackendPublishError):
            ledger.commit_variant({k: v for k, v in self.record.items() if k not in fields})
        for field in fields:
            for invalid in (None, '', ' '):
                with self.subTest(field=field, invalid=invalid), self.assertRaises(MockBackendPublishError):
                    ledger.commit_variant({**self.record, field: invalid})
        self.assertEqual(ledger.count(), 0)

    def test_ledger_allowlist_never_overrides_mock_flags(self):
        approved = (self.record['actual_verifier_digest'],)
        ledger = self.committer.ledger
        for field in ('actual_tts_is_mock', 'actual_verifier_is_mock'):
            with self.subTest(field=field), self.assertRaises(MockBackendPublishError):
                ledger.commit_variant({**self.record, field: True}, approved)
        with self.assertRaises(MockBackendPublishError):
            ledger.commit_variant(self.record, ('different',))
        self.assertEqual(ledger.count(), 0)
        ledger.commit_variant(self.record, approved)
        with self.assertRaises(MockBackendPublishError):
            ledger.export_manifest(self.manifest, ('different',))
        with self.assertRaises(MockBackendPublishError):
            DatasetCommitter(self.manifest, approved_verifier_digests=('different',))
        self.assertFalse(self.manifest.exists())

    def test_reopen_and_export_reject_preexisting_mock_records(self):
        approved = (self.record['actual_verifier_digest'],)
        ledger = self.committer.ledger
        ledger.commit_variant(self.record, approved)
        for field in ('actual_tts_is_mock', 'actual_verifier_is_mock'):
            with self.subTest(field=field):
                # Simulate a production ledger written by the older, permissive publisher.
                with closing(sqlite3.connect(ledger.db_path)) as db, db:
                    db.execute('UPDATE committed_records SET record_json=?',
                               (json.dumps({**self.record, field: True}),))
                with self.assertRaises(MockBackendPublishError):
                    ledger.export_manifest(self.manifest, approved)
                with self.assertRaises(MockBackendPublishError):
                    SQLiteCommitLedger(ledger.db_path, approved_verifier_digests=approved)
                self.assertFalse(self.manifest.exists())

    def test_replay_checks_class_digest_and_canonical_file(self):
        self.committer.commit(self.record)
        for field in ('acceptance_class', 'actual_verifier_digest'):
            with self.subTest(field=field):
                self.assertEqual(self.committer.commit({**self.record, field: 'different'}).status, 'CONFLICT')
        old = self.manifest.read_bytes()
        canonical = Path(self.record['audio_path'])
        replay = canonical.rename(self.root / 'replay.wav')
        with self.assertRaises(LedgerIntegrityError):
            self.committer.commit({**self.record, 'audio_path': str(replay)})
        with self.assertRaises(LedgerIntegrityError):
            self.committer.ledger.export_manifest(self.manifest)
        self.assertEqual(self.manifest.read_bytes(), old)

    def test_process_death_at_commit_boundary(self):
        for after_commit in (False, True):
            with self.subTest(after_commit=after_commit):
                child = multiprocessing.get_context('spawn').Process(
                    target=crash_at_commit_boundary, args=(self.manifest, self.record, after_commit))
                child.start()
                child.join(timeout=30)
                self.assertEqual(child.exitcode, 1)
                self.assertEqual(self.manifest.with_suffix('.crash').read_text(),
                                 'after commit' if after_commit else 'before commit')
                self.assertFalse(self.manifest.exists())
                ledger = SQLiteCommitLedger(self.root / 'ledger.sqlite3')
                self.assertEqual(ledger.count(), int(after_commit))
        ledger.export_manifest(self.manifest)
        self.assertEqual(self.projection(), [self.record])
        self.assertEqual(self.committer.commit(self.record).status, 'ALREADY_IDENTICAL')
        self.assertEqual(self.projection(), [self.record])


class RecoveryTest(OutputTest):
    def setUp(self):
        super().setUp()
        self.policy = DatasetPolicy('en', 'test', str(self.root))
        self.text = 'A short test sentence.'
        self.sample = SampleSpec('one', 'batch', 'en', 'test', 'family', 'room', self.text, self.text)
        self.plan = BatchPlan('batch', self.policy.policy_version, ('room',), (self.sample,))

    def runner(self, text=None):
        return PipelineRunner(self.policy, asr_backend=MockASRBackend(text or self.text), allow_mock_commit=True)

    def clean_source(self):
        result, = self.runner().run_batch(self.plan, clean_only=True)
        self.assertEqual(result.status, 'clean_verified')
        return Path(result.clean_audio_path)

    def test_interrupted_batch_replays_without_duplicate_credit(self):
        plan = replace(self.plan, sample_specs=(self.sample, replace(self.sample, sample_id='two')))
        first = self.runner()
        commit = first.committer.commit

        def interrupt(record):
            if record['sample_id'] == 'two':
                raise RuntimeError('interrupted on two')
            return commit(record)

        with patch.object(first.committer, 'commit', side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, 'interrupted on two'):
                first.run_batch(plan)
        canonical, = self.projection()
        self.assertEqual((canonical['sample_id'], canonical['run_id']), ('one', first.last_run_id))
        self.assertEqual(self.query('SELECT status FROM runs'), [('failed',)])
        before = snapshot(first.last_run_dir)
        self.assertIn(Path('attempts/one.json'), before)
        self.assertIn(Path('preflight.json'), before)
        failed = json.loads(before[Path('batch_summary.json')])
        self.assertEqual([failed[k] for k in ('status', 'planned', 'inserted_count', 'unique_committed_count')],
                         ['failed', 2, 1, 1])
        self.assertEqual([r['sample_id'] for r in failed['results']], ['one'])

        replay = self.runner()
        one, two = replay.run_batch(plan)
        self.assertNotEqual(first.last_run_id, replay.last_run_id)
        self.assertEqual((one.commit_outcome, two.commit_outcome), ('already_identical', 'inserted'))
        self.assertEqual((one.clean_audio_path, one.augmented_audio_path),
                         (canonical['clean_audio_path'], canonical['audio_path']))
        self.assertEqual([replay.last_summary[k] for k in ('inserted_count', 'already_identical_count',
                                                            'unique_committed_count')], [1, 1, 2])
        original, added = self.projection()
        self.assertEqual(original, canonical)
        self.assertEqual((added['sample_id'], added['run_id']), ('two', replay.last_run_id))
        self.assertEqual(snapshot(first.last_run_dir), before)

    def test_pipeline_conflict_quarantined(self):
        self.assertEqual(self.runner().run_sample(self.sample).commit_outcome, 'inserted')
        original = self.manifest.read_bytes()
        other = 'This text has changed.'
        runner = self.runner(other)
        result = runner.run_sample(replace(self.sample, training_transcript=other, tts_input=other))
        self.assertEqual(result.status, 'commit_conflict')
        quarantine = json.loads((self.root / 'quarantine.jsonl').read_text())
        self.assertEqual((quarantine['run_id'], quarantine['status']), (runner.last_run_id, result.status))
        self.assertEqual([runner.last_summary[k] for k in ('conflict_count', 'inserted_count', 'committed')], [1, 0, 0])
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertEqual(len(self.projection()), 1)

    def test_resume_uses_resolved_profile_and_private_copy(self):
        source = self.clean_source()
        noise = str(self.root / 'noise.wav')
        write_wav(noise, AudioData(self.policy.sample_rate, (0.1, -0.1) * 64))
        sample = replace(self.sample, noise_path=noise)
        profile = ConditionProfile('room', 'background', noise_class='office', target_snr_db=12, rt60_sec=0.12)
        runner = self.runner()
        result = runner.resume_from_clean(sample, str(source), condition_profiles={'room': profile})
        self.assertEqual(result.commit_outcome, 'inserted')
        record, = self.projection()
        self.assertEqual((record['snr_db'], record['rt60_sec']), (12, 0.12))
        # Check actual PCM against the transform with the resolved arguments, not just metadata.
        expected, _ = augment(read_wav(str(source)), read_wav(noise), 12, 0.12, sample.augmentation_seed)
        expected_path = str(self.root / 'expected.wav')
        write_wav(expected_path, expected)
        self.assertEqual(file_hash(expected_path), record['audio_sha256'])
        copy = Path(record['clean_audio_path'])
        self.assertEqual(copy.parent, runner.last_run_dir / 'clean')
        self.assertFalse(copy.samefile(source))
        self.assertEqual(copy.read_bytes(), source.read_bytes())
        self.assertEqual(copy.with_suffix('.provenance.json').read_bytes(),
                         source.with_suffix('.provenance.json').read_bytes())
        source.unlink()
        self.assertEqual(self.projection(), [record])

    def test_resume_shared_clean_hash_requires_registered_pair(self):
        first = self.clean_source()
        other = replace(self.sample, sample_variant_id='second')
        second, = self.runner().run_batch(replace(self.plan, sample_specs=(other,)), clean_only=True)
        self.assertEqual(second.status, 'clean_verified')
        self.assertEqual(first.read_bytes(), Path(second.clean_audio_path).read_bytes())
        runner = self.runner()
        for sample in (self.sample, other):
            self.assertEqual(runner.resume_from_clean(sample, str(first)).commit_outcome, 'inserted')
        with self.assertRaises(MockBackendPublishError):
            runner.resume_from_clean(replace(self.sample, sample_variant_id='third'), str(first))
        self.assertEqual(len(self.projection()), 2)

    def test_resume_rejects_another_registered_sample_or_variant(self):
        source = self.clean_source()
        for sample in (replace(self.sample, sample_id='other', sample_variant_id=self.sample.variant_id),
                       replace(self.sample, sample_variant_id='other')):
            with self.subTest(sample=sample), self.assertRaisesRegex(MockBackendPublishError, 'another sample'):
                self.runner().resume_from_clean(sample, str(source))
        self.assertEqual(self.projection(), [])

    def test_augmentation_setup_storage_failure(self):
        source = self.clean_source()
        with patch('tts_asr_agent.pipeline.tempfile.mkdtemp', side_effect=OSError('storage')) as mkdir:
            result = self.runner().resume_from_clean(self.sample, str(source))
        self.assertEqual(mkdir.call_count, self.policy.max_infra_attempts)
        self.assertEqual([a.status for a in result.attempts if a.stage == 'augment'],
                         ['infra_failure'] * self.policy.max_infra_attempts)
        self.assertEqual(result.status, 'infra_failed')
        self.assertEqual(json.loads((self.root / 'infra_failures.jsonl').read_text())['run_id'], result.run_id)
        self.assertFalse((self.root / 'quarantine.jsonl').exists())

    def test_resume_copy_storage_failure(self):
        source = self.clean_source()
        with patch('tts_asr_agent.pipeline.shutil.copyfile', side_effect=OSError('storage')) as copy:
            result = self.runner().resume_from_clean(self.sample, str(source))
        self.assertEqual(copy.call_count, self.policy.max_infra_attempts)
        self.assertEqual(result.status, 'infra_failed')
        self.assertEqual(json.loads((self.root / 'infra_failures.jsonl').read_text())['run_id'], result.run_id)
        self.assertFalse((self.root / 'quarantine.jsonl').exists())

    def test_resume_rejects_mock_missing_or_hash_mismatch(self):
        source = self.clean_source()
        with self.assertRaises(MockBackendPublishError):
            PipelineRunner(self.policy).resume_from_clean(self.sample, str(source))
        self.assertEqual(self.projection(), [])
        original = source.read_bytes()
        for damage in ('missing', 'modified wav', 'wrong receipt'):
            with self.subTest(damage=damage):
                if damage == 'missing':
                    source.unlink()
                elif damage == 'modified wav':
                    source.write_bytes(original + b'changed')  # still decodes as PCM
                else:
                    # Unknown digest: authenticate via the sidecar, not the ledger.
                    source.write_bytes(original + b'unregistered')
                    source.with_suffix('.provenance.json').write_text('{"content_hash":"wrong"}')
                result = self.runner().resume_from_clean(self.sample, str(source))
                self.assertEqual(result.status, 'infra_failed' if damage == 'missing' else 'quarantined')
                self.assertEqual(self.projection(), [])

    def test_cli_replay_isolated_receipts_and_counters(self):
        demo = Path(__file__).resolve().parents[1] / 'examples/demo_config.json'
        cmd = [sys.executable, '-m', 'tts_asr_agent.cli', str(demo), '--output-root', str(self.root),
               '--allow-mock-commit']
        directories = []
        for inserted, identical in [(2, 0), (0, 2)]:
            summary = json.loads(subprocess.check_output(cmd, text=True, timeout=30))
            directory = self.root / 'runs' / summary['run_id']
            directories.append(directory)
            saved = json.loads((directory / 'batch_summary.json').read_text())
            for key, expected in [('planned', 2), ('committed', 2), ('unique_committed_count', 2),
                                  ('inserted_count', inserted), ('already_identical_count', identical),
                                  ('conflict_count', 0)]:
                self.assertEqual((summary[key], saved[key]), (expected, expected))
            self.assertTrue((directory / 'preflight.json').is_file())
            self.assertTrue(list(directory.rglob('*.provenance.json')))
            if inserted:
                before = snapshot(directory)
        self.assertNotEqual(*directories)
        self.assertCountEqual((self.root / 'runs').iterdir(), directories)
        self.assertEqual(snapshot(directories[0]), before)
        self.assertEqual(len(self.projection()), 2)

    def test_production_reopen_checks_mode_before_projection(self):
        self.assertEqual(self.runner().run_sample(self.sample).status, 'committed')
        self.manifest.unlink()
        with patch.object(SQLiteCommitLedger, 'export_manifest') as export:
            with self.assertRaises(MockBackendPublishError):
                DatasetCommitter(self.manifest)
            export.assert_not_called()
        self.assertFalse(self.manifest.exists())

    def test_context_is_exclusive_and_execution_single_use(self):
        runner = self.runner()
        with runner.run_context(self.plan.batch_id, content_hash(self.plan), 'batch') as directory:
            with self.assertRaises(RuntimeError):
                with runner.run_context(self.plan.batch_id, content_hash(self.plan), 'batch'):
                    self.fail('overlapping context entered')
            runner.execute_batch(self.plan, None, 'batch')
            receipts = snapshot(directory)
            with self.assertRaises(RuntimeError):
                runner.execute_batch(self.plan, None, 'batch')
        with self.assertRaises(RuntimeError):
            runner.execute_batch(self.plan, None, 'batch')
        self.assertEqual(snapshot(directory), receipts)
        self.assertEqual(self.query('SELECT status FROM runs'), [('finished',)])

    def test_cli_planner_records_input_and_executed_hashes(self):
        config = self.root / 'scenario.json'
        response = json.dumps({'samples': [{'text': self.text}]})
        config.write_text(json.dumps({
            'policy': {'language': 'en', 'domain': 'test', 'output_root': str(self.root)},
            'batch_plan': {'batch_id': 'batch', 'scenario': 'A test scenario'},
            'condition_profiles': [{'profile_id': 'clean', 'error_signature': 'test'}],
            'planner': {'model': 'fixture', 'revision': 'v1',
                        'command': [sys.executable, '-c', f'print({response!r})']},
        }))
        input_hash = content_hash(load_config(str(config))[1])
        summary = json.loads(subprocess.check_output([sys.executable, '-m', 'tts_asr_agent.cli', str(config),
                                                       '--plan-only'], text=True, timeout=30))
        frozen_hash = content_hash(load_config(summary['planned_config'])[1])
        self.assertNotEqual(input_hash, frozen_hash)
        saved = json.loads((Path(summary['run_dir']) / 'batch_summary.json').read_text())
        for report in (summary, saved):
            self.assertEqual((report['input_plan_hash'], report['plan_id']), (input_hash, frozen_hash))
        self.assertEqual(self.query('SELECT input_plan_hash, plan_id FROM runs'), [(input_hash, frozen_hash)])
