"""Exercise real subprocess transport, restart isolation and batch publication."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from tts_asr_agent import (BackendInfraError, BatchPlan, DatasetPolicy, MockBackendPublishError,
                           PersistentASRBackend, PersistentTTSBackend, PersistentWorkerPool,
                           PipelineRunner, SampleSpec)
from tts_asr_agent.text import TextEditor


# Append a line *at startup* for every simulated model load (including restarts).
WORKER = '''\
import json, os, signal, struct, subprocess, sys, time, wave
from pathlib import Path
loads = Path(__file__).with_suffix('.log')
with loads.open('a') as f:
    print(os.getpid(), file=f)
for line in sys.stdin:
    req = json.loads(line)
    op, data = req['op'], req['payload']
    if op == 'hang':
        print('{', end='', flush=True)  # partial frame: readable != complete
        time.sleep(10)
    elif op == 'spawn_child':
        # Inherit SIG_IGN across exec, so cleanup must escalate beyond SIGTERM.
        previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        signal.signal(signal.SIGTERM, previous)
        result = child.pid
    elif op == 'crash':
        os._exit(7)
    elif op == 'synthesize':
        seed = data['seed']
        if seed == 0:
            time.sleep(0.2)
        with wave.open(data['output_path'], 'wb') as f:
            f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            f.writeframes(struct.pack('<hh', 2000 + seed, -2000 - seed) * 4000)
        result = {'seed': seed, 'payload': data}
    elif op == 'transcribe':
        assert set(data) == {'audio_path', 'language'}
        with wave.open(data['audio_path']) as f:
            assert f.getnframes() > 0
        result = 'A short test sentence.'
    else:
        if op == 'rendezvous':
            # Neither worker can respond until the other has started.
            while len(loads.read_text().splitlines()) < 2:
                time.sleep(0.01)
        result = dict(pid=os.getpid(), device=os.getenv('CUDA_VISIBLE_DEVICES'),
                      load_count=len(loads.read_text().splitlines()))
    print(json.dumps(dict(request_id=req['request_id'], ok=True, result=result)), flush=True)
'''


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.script = self.root / 'worker.py'
        self.script.write_text(WORKER)
        self.loads = self.script.with_suffix('.log')
        self.command = [sys.executable, str(self.script)]
        self.policy = DatasetPolicy('en', 'test', str(self.root))
        sentence = 'A short test sentence.'
        samples = tuple(SampleSpec(name, 'batch', 'en', 'test', 'family', 'clean', sentence,
                                   sentence, augmentation_seed=i)
                        for i, name in enumerate(('third', 'first', 'second')))
        self.plan = BatchPlan('batch', self.policy.policy_version, ('clean',), samples)

    def pool(self, **kwargs):
        return PersistentWorkerPool(self.command, stage='test', **kwargs)

    def test_pid_reuse(self):
        with self.pool() as pool:
            first = pool.request('probe', {})
            self.assertEqual(pool.request('probe', {}), first)
            self.assertEqual(first['load_count'], 1)

    def test_concurrent_gpu_assignment(self):
        with self.pool(num_workers=2, gpu_ids=['0', '1'], timeout_sec=5) as pool:
            with ThreadPoolExecutor(2) as executor:
                replies = list(executor.map(lambda _: pool.request('rendezvous', {}), range(2)))
            self.assertEqual({r['device'] for r in replies}, {'0', '1'})
            self.assertEqual(len({r['pid'] for r in replies}), 2)

    def test_partial_line_timeout_reaps_and_recovers(self):
        with self.pool(timeout_sec=1) as pool:
            pid = pool.request('probe', {})['pid']
            start = time.monotonic()
            with self.assertRaisesRegex(BackendInfraError, 'timed out') as caught:
                pool.request('hang', {})
            self.assertEqual(caught.exception.stage, 'test')
            self.assertLess(time.monotonic() - start, 5)
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
            self.assertNotEqual(pool.request('probe', {})['pid'], pid)

    def test_crash_exhausts_restart_budget(self):
        with self.pool(max_restarts=1) as pool:
            for _ in range(2):
                with self.assertRaisesRegex(BackendInfraError, 'closed stdout'):
                    pool.request('crash', {})
            with self.assertRaisesRegex(BackendInfraError, 'exhausted'):
                pool.request('probe', {})
            self.assertEqual(len(set(self.loads.read_text().splitlines())), 2)

    def test_inline_blocked_before_launch(self):
        with PersistentTTSBackend(self.command) as tts, PersistentASRBackend(
                [sys.executable, '-c', 'print(1)']) as asr:
            self.assertTrue(asr.is_mock)
            with self.assertRaises(MockBackendPublishError):
                PipelineRunner(self.policy, tts, asr).run_batch(self.plan, max_workers=3)
            self.assertFalse((self.root / 'manifest.jsonl').exists())

    def test_parallel_publication_matches_ledger(self):
        asr_script = self.root / 'asr.py'
        asr_script.write_text(self.script.read_text())
        asr_command = [sys.executable, str(asr_script)]
        with PersistentTTSBackend(self.command, num_workers=3) as tts, PersistentASRBackend(
                asr_command, num_workers=3) as asr:
            approved = asr.runtime_metadata()['digest']
            runner = PipelineRunner(replace(self.policy, approved_verifier_digests=(approved,)), tts, asr)
            results = runner.run_batch(self.plan, max_workers=3)
        expected = [s.sample_id for s in self.plan.sample_specs]
        self.assertEqual([r.sample_id for r in results], expected)
        self.assertEqual([r.status for r in results], ['committed'] * 3)
        rows = (self.root / 'manifest.jsonl').read_text().splitlines()
        with closing(sqlite3.connect(self.root / 'ledger.sqlite3')) as db:
            self.assertEqual(rows, [row for row, in db.execute('SELECT record_json FROM committed_records '
                                                               'ORDER BY committed_at,dataset_id,sample_id,variant_id')])
        records = [json.loads(row) for row in rows]
        self.assertCountEqual([r['sample_id'] for r in records], expected)
        for record in records:
            self.assertEqual(record['actual_verifier_digest'], approved)
            self.assertEqual(record['actual_tts_adapter'], 'PersistentTTSBackend')
            self.assertEqual(record['actual_verifier_adapter'], 'PersistentASRBackend')

    def test_exhausted_slot_is_retired(self):
        with self.pool(num_workers=2, max_restarts=0, gpu_ids=['0', '1']) as pool:
            with self.assertRaisesRegex(BackendInfraError, 'closed stdout'):
                pool.request('crash', {})
            healthy = pool.request('probe', {})
            self.assertEqual(healthy['device'], '1')
            for _ in range(3):
                self.assertEqual(pool.request('probe', {}), healthy)

    def test_grandchild_terminated_on_timeout_and_close(self):
        for action in ('timeout', 'close'):
            with self.subTest(action=action), self.pool(timeout_sec=1) as pool:
                pid = pool.request('spawn_child', {})
                if action == 'timeout':
                    with self.assertRaisesRegex(BackendInfraError, 'timed out'):
                        pool.request('hang', {})
                else:
                    pool.close()
                # A terminated orphan may await reaping by PID 1 in a container.
                deadline = time.monotonic() + 2
                while True:
                    try:
                        state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
                    except FileNotFoundError:
                        break
                    if state == 'Z':
                        break
                    self.assertLess(time.monotonic(), deadline, f'grandchild {pid} still running')
                    time.sleep(.01)

    def test_environment_fingerprint(self):
        def digest(env):
            with self.pool(extra_env=env) as pool:
                return pool.runtime_metadata()['digest']
        self.assertEqual(digest({'A': 'x', 'B': 'y'}), digest({'B': 'y', 'A': 'x'}))
        self.assertNotEqual(digest({'A': 'x'}), digest({'A': 'y'}))

    def test_synthesis_payload(self):
        sample = self.plan.sample_specs[0]
        text = TextEditor().edit(sample)
        path = str(self.root / 'out.wav')
        with PersistentTTSBackend(self.command) as tts:
            result = tts.synthesize(text, sample, path, 3, sample_rate=24000)
        self.assertEqual(result['payload'], dict(tts_input=text.tts_input, language=sample.language,
            seed=3, output_path=path, reference_audio=None, reference_transcript=None, speaker_cache_key=None,
            target_duration_range_sec=list(sample.target_duration_range_sec), sample_rate=24000))
