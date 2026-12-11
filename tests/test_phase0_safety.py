"""Publish boundary and failure classification at the public entry points."""
from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
import inspect
from io import StringIO
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tts_asr_agent import (ASRCommandError, ASRTimeoutError, BackendInfraError, BatchPlan,
                           DatasetPolicy, MockBackendPublishError, PipelineRunner, SampleSpec)
from tts_asr_agent.audio import AudioData, file_hash, write_wav
from tts_asr_agent.backends import (ASRBackend, CommandASRBackend, DotsTTSBackend,
                                   InProcessDotsTTSBackend, MockASRBackend, MockTTSBackend)
from tts_asr_agent.cli import main
from tts_asr_agent.pipeline import DatasetCommitter


class PublishSafetyTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.policy = DatasetPolicy('en', 'test', tmp.name, max_infra_attempts=3,
                                    max_attempts_per_stage={'tts': 1, 'clean_asr': 1, 'final_asr': 1})
        self.text = 'A short test sentence.'
        self.sample = SampleSpec('sample', 'batch', 'en', 'test', 'family', 'clean', self.text, self.text)
        self.plan = BatchPlan('batch', self.policy.policy_version, ('clean',), (self.sample,))

    def test_audio_only_call_boundary(self):
        command = CommandASRBackend([sys.executable, '-c', 'import sys; print(sys.argv[1:])'])
        for backend in (ASRBackend, MockASRBackend, CommandASRBackend):
            with self.subTest(backend=backend):
                signature = inspect.signature(backend.transcribe)
                self.assertEqual(list(signature.parameters), ['self', 'audio_path', 'language'])
                for args, kwargs in [((self.text,), {}), ((), {'expected_transcript': self.text})]:
                    with self.assertRaises(TypeError):
                        backend.transcribe(None, 'sample.wav', *args, **kwargs)
        self.assertEqual(MockASRBackend().transcribe('sample.wav'), '')
        self.assertEqual(command.transcribe('sample.wav', language='en'), "['sample.wav']")

    def test_wrapped_and_versioned_inline_commands_block_publication(self):
        for command in (['env', '-i', 'python3.11', '-c', 'print(1)'],
                        ['env', '-uNAME', 'python3.11', '-c', 'print(1)'],
                        ['env', '-C/tmp', '-i0', '-iv', 'sh', '-c', 'echo test'],
                        ['env', '-Spython3.11 -c "print(1)"'],
                        ['env', "-Srecognizer 'unterminated"],
                        ['env', '--future-option', 'recognizer'],
                        ['env', '-ivZ', 'recognizer'],
                        ['env', '--', '-', 'python3.11', '-c', 'print(1)'],
                        ['ksh93', '-c', 'echo test'],
                        ['env', '-S', "FLAG=1 pypy3.10 -c 'print(1)'"]):
            with self.subTest(command=command):
                asr = CommandASRBackend(command)
                self.assertIs(asr.is_mock, True)
                runner = PipelineRunner(self.policy, SimpleNamespace(is_mock=False), asr)
                with self.assertRaises(MockBackendPublishError):
                    runner.run_sample(self.sample)

    def test_known_env_options_allow_script_verifier(self):
        for flags in (['-i0', '-iv', '-uNAME', '-C/tmp'], ['-ivSrecognizer.py']):
            with self.subTest(flags=flags):
                command = ['env', *flags, 'recognizer.py']
                self.assertIs(CommandASRBackend(command).is_mock, False)

    def test_mock_or_unattested_backend_rejected_at_entry(self):
        attested = SimpleNamespace(is_mock=False)
        for tts, asr in [(None, None), (None, attested), (attested, None),
                         (object(), attested), (attested, object())]:
            runner = PipelineRunner(self.policy, tts, asr)
            with self.subTest(tts=tts, asr=asr):
                with self.assertRaises(MockBackendPublishError):
                    runner.run_batch(self.plan)
                with self.assertRaises(MockBackendPublishError):
                    runner.resume_from_clean(self.sample, 'missing.wav')
                with self.assertRaises(MockBackendPublishError):
                    runner.run_sample(self.sample)
        self.assertFalse(list(self.root.rglob('preflight.json')))
        self.assertFalse((self.root / 'manifest.jsonl').exists())

    def test_cli_demo_requires_explicit_opt_in(self):
        demo = Path(__file__).resolve().parents[1] / 'examples' / 'demo_config.json'
        args = [str(demo), '--output-root', str(self.root)]
        stderr = StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(main(args), 2)
        self.assertIn('--allow-mock-commit', stderr.getvalue())
        self.assertFalse((self.root / 'manifest.jsonl').exists())
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main([str(demo), '--output-root', str(self.root / 'test-mode'), '--allow-mock-commit']), 0)
        self.assertEqual(json.loads(stdout.getvalue())['committed'], 2)

    def test_cli_nonpublishing_modes_register_distinct_runs(self):
        demo = Path(__file__).resolve().parents[1] / 'examples' / 'demo_config.json'
        for mode in ('preflight', 'clean_only'):
            with redirect_stdout(StringIO()) as stdout:
                self.assertEqual(main([str(demo), '--output-root', str(self.root),
                                       '--' + mode.replace('_', '-')]), 0)
            summary = json.loads(stdout.getvalue())
            run_dir = self.root / 'runs' / summary['run_id']
            self.assertEqual(summary['run_dir'], str(run_dir))
            report = json.loads((run_dir / 'preflight.json').read_text())
            self.assertEqual(report['run_id'], summary['run_id'])
            if mode == 'preflight':
                self.assertEqual(summary['samples'], report['samples'])
            for key in ('inserted_count', 'already_identical_count', 'conflict_count',
                        'unique_committed_count', 'infra_failed'):
                self.assertEqual(summary[key], 0)
            with closing(sqlite3.connect(self.root / 'ledger.sqlite3')) as db:
                row = db.execute('SELECT mode, status, run_dir FROM runs WHERE run_id=?',
                                 (summary['run_id'],)).fetchone()
            self.assertEqual(row, (mode, 'finished', str(run_dir)))

    def test_committer_requires_both_nonmock_attestations(self):
        path = self.root / 'manifest.jsonl'
        committer = DatasetCommitter(path)
        run_dir = self.root / 'runs' / 'first'
        run_dir.mkdir(parents=True)
        committer.ledger.start_run('first', 'default', 'batch', 'plan', 'policy', 'batch', run_dir)
        wav = str(run_dir / 'sample.wav')
        write_wav(wav, AudioData(16000, (0.1, -0.1) * 80))
        digest = file_hash(wav)
        record = {'sample_id': 'sample', 'variant_id': 'sample', 'run_id': 'first',
                  'dataset_id': 'default', 'spec_hash': 'spec', 'training_transcript': self.text,
                  'acceptance_class': 'accepted_normal', 'audio_path': wav, 'audio_sha256': digest,
                  'clean_audio_path': wav, 'clean_audio_sha256': digest,
                  'actual_tts_adapter': 'test-tts', 'actual_tts_digest': 'tts-v1',
                  'actual_verifier_adapter': 'test-asr', 'actual_verifier_digest': 'asr-v1',
                  'actual_tts_is_mock': False, 'actual_verifier_is_mock': False}
        for key in ('actual_tts_is_mock', 'actual_verifier_is_mock'):
            for unsafe in [{**record, key: True}, {k: v for k, v in record.items() if k != key}]:
                with self.assertRaises(MockBackendPublishError):
                    committer.commit(unsafe)
        self.assertFalse(path.exists())
        self.assertEqual(committer.commit(record).status, 'INSERTED')
        committer.ledger.finish_run('first', 'finished')

    def test_real_command_failures_exhaust_only_infra_budget(self):
        cases = [([sys.executable, '-c', 'import time; time.sleep(1)'], 0.1, ASRTimeoutError),
                 ([sys.executable, '-c', 'raise SystemExit(7)'], 5, ASRCommandError),
                 ([str(self.root / 'absent')], 5, ASRCommandError)]
        for index, (tokens, timeout, error_type) in enumerate(cases):
            with self.subTest(tokens=tokens):
                root = self.root / str(index)
                backend = CommandASRBackend(tokens, timeout_sec=timeout)
                with self.assertRaises(error_type) as exc:
                    backend.transcribe('sample.wav')
                self.assertIsInstance(exc.exception, BackendInfraError)
                runner = PipelineRunner(replace(self.policy, output_root=str(root)), asr_backend=backend,
                                        allow_mock_commit=True)
                result, = runner.run_batch(self.plan)
                self.assertEqual(result.status, 'infra_failed')
                attempts = [a for a in result.attempts if a.stage == 'clean_asr']
                self.assertEqual([a.attempt for a in attempts], [1, 2, 3])
                for attempt in attempts:
                    self.assertEqual((attempt.status, attempt.error_kind), ('infra_failure', 'infra'))
                    self.assertEqual(attempt.report.failure_codes, (error_type.code,))
                self.assertEqual(json.loads((root / 'infra_failures.jsonl').read_text())['status'], 'infra_failed')
                summary = json.loads((root / 'batch_summaries.jsonl').read_text())
                self.assertEqual([summary[k] for k in ('infra_failed', 'quarantined', 'review_required')], [1, 0, 0])
                for name in ('manifest', 'quarantine', 'review_required'):
                    self.assertFalse((root / f'{name}.jsonl').exists())

    def test_transient_final_asr_failure_retries_same_artifact(self):
        backend = MockASRBackend()
        runner = PipelineRunner(self.policy, asr_backend=backend, allow_mock_commit=True)
        with patch.object(backend, 'transcribe', side_effect=[self.text, ASRTimeoutError(), self.text]) as calls:
            result, = runner.run_batch(self.plan)
        self.assertEqual(result.status, 'committed')
        self.assertEqual(calls.call_args_list[1], calls.call_args_list[2])
        self.assertEqual([a.status for a in result.attempts if a.stage == 'final_asr'], ['infra_failure', 'accepted'])

    def test_quality_rejection_is_not_an_infra_retry(self):
        asr = MockASRBackend(responses=[self.text, 'incorrect words', self.text])
        result = PipelineRunner(self.policy, asr_backend=asr, allow_mock_commit=True).run_sample(self.sample)
        self.assertEqual(result.status, 'quarantined')
        self.assertEqual(result.attempts[-1].error_kind, 'quality')
        self.assertFalse((self.root / 'infra_failures.jsonl').exists())

    def test_report_and_manifest_capture_executed_identity(self):
        script = self.root / 'recognize.py'
        script.write_text(f'print({self.text!r})')
        asr = CommandASRBackend([sys.executable, str(script)])
        tts = MockTTSBackend()
        runner = PipelineRunner(self.policy, tts, asr, allow_mock_commit=True)
        result, = runner.run_batch(self.plan)
        self.assertEqual(result.status, 'committed')
        record = json.loads((self.root / 'manifest.jsonl').read_text())
        for stage, role, adapter in [('tts', 'tts', tts), ('clean_asr', 'verifier', asr),
                                     ('final_asr', 'verifier', asr)]:
            metrics = next(a.report.metrics for a in result.attempts if a.stage == stage)
            metadata = adapter.runtime_metadata()
            self.assertEqual(metadata['adapter'], type(adapter).__name__)
            self.assertIs(metadata['is_mock'], adapter is tts)
            self.assertRegex(metadata['digest'], r'^[a-f0-9]{64}$')
            for field in ('adapter', 'is_mock', 'digest'):
                key = f'actual_{role}_{field}'
                self.assertEqual(metrics[key], metadata[field])
                self.assertEqual(record[key], metadata[field])
        script.write_text('# changed\n' + script.read_text())
        self.assertNotEqual(record['actual_verifier_digest'], asr.runtime_metadata()['digest'])

    def test_resume_cannot_relabel_mock_audio(self):
        producer = PipelineRunner(self.policy)
        clean, = producer.run_batch(self.plan, clean_only=True)
        tts = SimpleNamespace(is_mock=False, backend_id='external', backend_revision='v1')
        script = self.root / 'recognize.py'
        script.write_text(f'print({self.text!r})')
        asr = CommandASRBackend([sys.executable, str(script)])
        production = PipelineRunner(self.policy, tts, asr)
        with self.assertRaises(MockBackendPublishError):
            production.resume_from_clean(self.sample, clean.clean_audio_path)
        demo_root = self.root / 'test-mode'
        demo = PipelineRunner(replace(self.policy, output_root=str(demo_root)), tts, asr, allow_mock_commit=True)
        self.assertEqual(demo.resume_from_clean(self.sample, clean.clean_audio_path).status, 'committed')
        record = json.loads((demo_root / 'manifest.jsonl').read_text())
        self.assertEqual(record['actual_tts_adapter'], 'MockTTSBackend')
        self.assertIs(record['actual_tts_is_mock'], True)

    def test_dots_checkpoint_manifest_and_revision_affect_identity(self):
        (self.root / 'run.sh').touch()
        checkpoint = self.root / 'checkpoint'
        checkpoint.mkdir()
        (checkpoint / 'config.json').write_text('{}')
        weight = checkpoint / 'model.safetensors'
        weight.touch()
        backend = DotsTTSBackend(str(self.root), 'revision', str(checkpoint))
        identity = backend.runtime_metadata()
        self.assertIs(identity['is_mock'], False)
        self.assertEqual(identity['adapter'], 'DotsTTSBackend')
        self.assertEqual(identity, backend.runtime_metadata())
        other = DotsTTSBackend(str(self.root), 'other-revision', str(checkpoint))
        self.assertNotEqual(identity['digest'], other.runtime_metadata()['digest'])
        weight.write_bytes(b'updated')
        self.assertNotEqual(identity['digest'], backend.runtime_metadata()['digest'])

    def test_inprocess_dots_backend_identity_and_checkpoint_guard(self):
        checkpoint = self.root / 'dots-process'
        checkpoint.mkdir()
        (checkpoint / 'config.json').write_text('{}')
        (checkpoint / 'model.safetensors').touch()
        backend = InProcessDotsTTSBackend(str(self.root), 'revision', str(checkpoint))
        identity = backend.runtime_metadata()
        self.assertIs(identity['is_mock'], False)
        self.assertEqual(identity['adapter'], 'InProcessDotsTTSBackend')
        self.assertTrue(identity['in_process'])
        self.assertEqual(identity, backend.runtime_metadata())
        self.assertNotEqual(identity['digest'], InProcessDotsTTSBackend(
            str(self.root), 'other-revision', str(checkpoint)).runtime_metadata()['digest'])
        with self.assertRaisesRegex(ValueError, 'checkpoint_missing'):
            InProcessDotsTTSBackend(str(self.root), 'revision', str(self.root / 'absent'))

    def test_command_asr_env_is_applied_and_attested(self):
        command = [sys.executable, '-c', 'import os; print(os.environ["TTS_ASR_PROBE"])']
        backend = CommandASRBackend(command, env={'TTS_ASR_PROBE': 'ok'})
        self.assertEqual(backend.transcribe('unused.wav'), 'ok')
        metadata = backend.runtime_metadata()
        self.assertEqual(metadata['env'], {'TTS_ASR_PROBE': 'ok'})
        self.assertNotEqual(metadata['digest'], CommandASRBackend(command).runtime_metadata()['digest'])
        with self.assertRaisesRegex(ValueError, 'env'):
            CommandASRBackend(['echo'], env={'TTS_ASR_PROBE': 1})

    def script_backend(self):
        script = self.root / 'asr.py'
        script.write_text(f'print({self.text!r})')
        return CommandASRBackend([sys.executable, str(script)])

    def attested_test_runner(self, asr, approved=()):
        # Stand-in for a production synthesizer; exercise the real command ASR,
        # clean registry, and publication path without a model checkpoint.
        class FixtureTTS(MockTTSBackend):
            is_mock = False

        return PipelineRunner(replace(self.policy, approved_verifier_digests=approved), FixtureTTS(), asr)

    def test_command_publish_guard_and_additive_allowlist(self):
        for tokens in ([sys.executable, '-c', f'print({self.text!r})'], ['echo', self.text],
                       ['python3.11', '-c', 'pass'], ['/usr/bin/env', 'X=1', 'python3.11', '-c', 'pass']):
            with self.subTest(tokens=tokens):
                backend = CommandASRBackend(tokens)
                runner = self.attested_test_runner(backend, (backend.runtime_metadata()['digest'],))
                with self.assertRaises(MockBackendPublishError):
                    runner.run_batch(self.plan)
                self.assertFalse((runner.last_run_dir / 'preflight.json').exists())
        backend = self.script_backend()
        runner = self.attested_test_runner(backend, ('wrong',))
        with self.assertRaises(MockBackendPublishError):
            runner.run_batch(self.plan)
        self.assertFalse((runner.last_run_dir / 'preflight.json').exists())
        runner = self.attested_test_runner(backend, (backend.runtime_metadata()['digest'],))
        self.assertEqual(runner.run_sample(self.sample).status, 'committed')

    def test_resume_authenticates_registry_not_sidecar(self):
        runner = self.attested_test_runner(self.script_backend())
        result, = runner.run_batch(self.plan, clean_only=True)
        source = Path(result.clean_audio_path)
        receipt = source.with_suffix('.provenance.json')
        producer = json.loads(receipt.read_text())
        original = source.read_bytes()
        digest = file_hash(str(source))
        registered = runner.committer.ledger.get_clean_artifact(digest)
        self.assertEqual(registered['run_id'], result.run_id)
        self.assertIs(registered['actual_tts_is_mock'], False)
        source.write_bytes(original + b'edited')
        receipt.write_text(json.dumps({**producer, 'content_hash': file_hash(str(source))}))
        with self.assertRaises(MockBackendPublishError):
            runner.resume_from_clean(self.sample, str(source))
        source.write_bytes(original)
        receipt.unlink()
        self.assertEqual(runner.resume_from_clean(self.sample, str(source)).status, 'committed')

    def test_resume_rejects_unspecified_profile(self):
        runner = PipelineRunner(self.policy, allow_mock_commit=True)
        for profiles in ({}, {'other': None}):
            with self.subTest(profiles=profiles), self.assertRaisesRegex(ValueError, 'profile'):
                runner.resume_from_clean(self.sample, 'unused.wav', condition_profiles=profiles)

    def test_storage_failures_use_only_infra_budget(self):
        for target, stage in [('pipeline.write_wav', 'augment'), ('verifiers.read_wav', 'clean_audio'),
                              ('verifiers.file_hash', 'clean_audio')]:
            with self.subTest(target=target):
                root = self.root / target
                runner = PipelineRunner(replace(self.policy, output_root=str(root)),
                                        asr_backend=MockASRBackend(self.text), allow_mock_commit=True)
                with patch('tts_asr_agent.' + target, side_effect=OSError('storage unavailable')) as operation:
                    result = runner.run_sample(self.sample)
                self.assertEqual(operation.call_count, self.policy.max_infra_attempts)
                self.assertEqual([a.status for a in result.attempts if a.stage == stage],
                                 ['infra_failure'] * self.policy.max_infra_attempts)
                self.assertNotIn('quality', [a.error_kind for a in result.attempts])
                self.assertEqual(result.status, 'infra_failed')
                self.assertEqual(json.loads((root / 'infra_failures.jsonl').read_text())['status'], 'infra_failed')
                self.assertFalse((root / 'quarantine.jsonl').exists())

    def test_attempt_budgets_require_positive_integers(self):
        for value in (1.5, True):
            for kwargs in ({'max_infra_attempts': value}, {'max_attempts_per_stage': {'tts': value}}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    replace(self.policy, **kwargs)

    def test_backend_timeouts_reject_boolean(self):
        with self.assertRaisesRegex(ValueError, 'timeout'):
            CommandASRBackend(['echo'], timeout_sec=True)
        for name in ('run.sh', 'config.json', 'model.safetensors'):
            (self.root / name).touch()
        with self.assertRaisesRegex(ValueError, 'timeout'):
            DotsTTSBackend(str(self.root), 'v1', '.', timeout_sec=True)
