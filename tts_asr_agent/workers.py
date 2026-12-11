"""Persistent JSON-lines subprocess adapters. Each leased slot has one in-flight request."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import os
from collections import deque
import select
import shutil
import signal
import subprocess
from threading import Condition, Event, Lock
import time
from typing import Any
from uuid import uuid4

from .audio import file_hash
from .backends import CommandASRBackend
from .cache import compute_speaker_conditioning_cache_key
from .errors import BackendInfraError
from .models import SampleSpec, TextArtifact, content_hash


@dataclass
class _Slot:
    index: int
    lock: Lock = field(default_factory=Lock)
    process: subprocess.Popen | None = None
    failures: int = 0

    def stop(self, graceful: bool = False) -> None:
        proc = self.process
        if proc is None:
            return
        try:
            proc.stdin.close()
            if graceful:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            # The leader may already have exited while descendants still hold the GPU.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                deadline = time.monotonic() + 0.25
                while time.monotonic() < deadline:
                    proc.poll()  # reap an exited leader before testing group existence
                    os.killpg(proc.pid, 0)
                    time.sleep(0.01)
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        finally:
            proc.stdout.close()
            self.process = None


def _exchange(proc, data: bytes, deadline: float) -> dict:
    """Wait for complete frames, not just the first byte of a line."""
    reader, writer = proc.stdout.fileno(), proc.stdin.fileno()
    pending = memoryview(data)
    response = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('worker request timed out')
        if pending:
            if select.select([], [writer], [], remaining)[1]:
                pending = pending[os.write(writer, pending):]
        elif select.select([reader], [], [], remaining)[0]:
            chunk = os.read(reader, 65536)
            if not chunk:
                raise EOFError('worker closed stdout')
            response.extend(chunk)
            if b'\n' in chunk:
                if not response.endswith(b'\n') or response.count(b'\n') != 1:
                    raise ValueError('unexpected extra worker response')
                return json.loads(response.decode('utf-8'))


class PersistentWorkerPool:
    def __init__(self, command: Sequence[str], *, stage: str, num_workers: int = 1,
                 gpu_ids: Sequence[str] | None = None, timeout_sec: float = 120.0,
                 max_restarts: int = 2, extra_env: Mapping[str, str] | None = None):
        if isinstance(command, (str, bytes)) or not isinstance(command, Sequence) or not command or not command[0]:
            raise ValueError('command must be a nonempty token sequence')
        if type(num_workers) is not int or num_workers < 1:
            raise ValueError('num_workers must be a positive integer')
        if type(max_restarts) is not int or max_restarts < 0:
            raise ValueError('max_restarts must be a non-negative integer')
        if gpu_ids is not None and not gpu_ids:
            raise ValueError('gpu_ids cannot be empty')
        # Delegate validation, inline detection and token/file hashing to the same
        # identity implementation used by the one-shot command verifier.
        self._identity = CommandASRBackend(list(command), timeout_sec)
        overrides = dict(extra_env or {})
        self._env = {**os.environ, **overrides}
        executable = self._identity.command[0]
        self._executable = shutil.which(executable, path=self._env.get('PATH'))
        if self._executable:
            self._executable = os.path.abspath(self._executable)
            self._identity.command[0] = self._executable
        self._metadata = self._identity.runtime_metadata()
        self._command_digest = self._metadata['digest']
        self._metadata['digest'] = content_hash([self._command_digest, list(command), self._executable,
                                                 sorted(overrides.items())])
        self.stage = stage
        self.timeout_sec = timeout_sec
        self.max_restarts = max_restarts
        self._gpu_ids = tuple(gpu_ids or ())
        self._slots = [_Slot(i) for i in range(num_workers)]
        self._available = deque(self._slots)
        self._healthy = num_workers
        self._condition = Condition()
        self._closed = Event()

    @property
    def is_mock(self) -> bool:
        return self._identity.is_mock

    def runtime_metadata(self) -> dict[str, Any]:
        return {**self._metadata, 'file_digests': dict(self._metadata['file_digests']),
                'adapter': type(self).__name__}

    def _spawn(self, slot: _Slot) -> None:
        if self._identity.runtime_metadata()['digest'] != self._command_digest:
            raise ValueError('worker command changed since initialization')
        env = self._env.copy()
        if self._gpu_ids:
            env['CUDA_VISIBLE_DEVICES'] = str(self._gpu_ids[slot.index % len(self._gpu_ids)])
        command = self._identity.command
        executable = self._executable
        if executable is None:
            raise FileNotFoundError(command[0])
        slot.process = subprocess.Popen(command, executable=executable, env=env, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, bufsize=0, start_new_session=True)
        os.set_blocking(slot.process.stdin.fileno(), False)
        os.set_blocking(slot.process.stdout.fileno(), False)

    def request(self, op: str, payload: Mapping[str, Any]) -> Any:
        deadline = time.monotonic() + self.timeout_sec
        rid = uuid4().hex
        data = (json.dumps(dict(request_id=rid, op=op, payload=payload)) + '\n').encode('utf-8')
        with self._condition:
            while not self._available:
                if self._closed.is_set():
                    raise BackendInfraError('worker pool is closed', stage=self.stage)
                if not self._healthy:
                    raise BackendInfraError('all_workers_exhausted', stage=self.stage)
                if not self._condition.wait(max(0, deadline - time.monotonic())):
                    raise BackendInfraError('timed out waiting for worker', stage=self.stage)
            slot = self._available.popleft()
        try:
            with slot.lock:
                if self._closed.is_set():
                    raise BackendInfraError('worker pool is closed', stage=self.stage)
                try:
                    if slot.process is None:
                        self._spawn(slot)
                    reply = _exchange(slot.process, data, deadline)
                    if not isinstance(reply, dict) or reply.get('request_id') != rid or type(reply.get('ok')) is not bool:
                        raise ValueError('invalid worker response or mismatched request_id')
                    if not reply['ok']:
                        raise BackendInfraError(str(reply['error']), stage=self.stage)
                    return reply['result']
                except (OSError, EOFError, ValueError, KeyError) as error:
                    slot.failures += 1
                    slot.stop()
                    raise BackendInfraError(str(error), stage=self.stage) from error
        finally:
            with self._condition:
                if slot.failures > self.max_restarts:
                    self._healthy -= 1
                else:
                    self._available.append(slot)
                self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed.set()
            self._condition.notify_all()
        for slot in self._slots:
            with slot.lock:
                slot.stop(graceful=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class PersistentASRBackend(PersistentWorkerPool):
    backend_id = 'persistent-asr'
    backend_revision = 'v1'

    def __init__(self, command: Sequence[str], **options):
        super().__init__(command, stage='asr', **options)

    def transcribe(self, audio_path: str, *, language: str = 'en') -> str:
        result = self.request('transcribe', {'audio_path': audio_path, 'language': language})
        if not isinstance(result, str):
            raise BackendInfraError('worker transcript must be a string', stage=self.stage)
        return result


class PersistentTTSBackend(PersistentWorkerPool):
    backend_id = 'persistent-tts'
    backend_revision = 'v1'

    def __init__(self, command: Sequence[str], **options):
        super().__init__(command, stage='tts', **options)

    def synthesize(self, text: TextArtifact, sample: SampleSpec, output_path: str, seed: int,
                   *, sample_rate: int = 16000) -> dict[str, Any]:
        payload = dict(tts_input=text.tts_input, language=sample.language, seed=seed, output_path=output_path,
                       reference_audio=sample.reference_audio, reference_transcript=sample.reference_transcript,
                       speaker_cache_key=None, target_duration_range_sec=sample.target_duration_range_sec,
                       sample_rate=sample_rate)
        if sample.reference_audio:
            payload['speaker_cache_key'] = compute_speaker_conditioning_cache_key(
                self._metadata['digest'], file_hash(sample.reference_audio))
        result = self.request('synthesize', payload)
        if not isinstance(result, dict):
            raise BackendInfraError('worker synthesis result must be an object', stage=self.stage)
        return result
