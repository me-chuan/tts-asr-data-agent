"""Durable, content-addressed storage for clean WAVs that passed both gates."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Any

from .audio import file_hash, fsync_path_and_parents
from .models import canonical_json, content_hash


def compute_clean_cache_key(*, tts_adapter: str, tts_digest: str, tts_input: str,
                            reference_audio_sha256: str | None, reference_transcript: str | None,
                            language: str, seed: int, gate_mode: str, clean_gate_version: str,
                            verifier_adapter: str, verifier_digest: str, clean_asr_min_accuracy: float,
                            asymmetric_routine_min_accuracy: float, min_words_per_sec: float,
                            max_words_per_sec: float, critical_spans: tuple, sample_rate: int,
                            target_duration_range_sec: tuple[float, float], min_rms: float,
                            max_clipping_ratio: float, max_silence_ratio: float,
                            extra_inputs: Mapping[str, Any] | None = None) -> str:
    """Hash the clean generation and acceptance contract, never variant/run IDs."""
    fields = locals().copy()
    if extra_inputs is None:
        del fields['extra_inputs']
    else:
        fields['extra_inputs'] = dict(extra_inputs)
    return content_hash(fields)


def compute_speaker_conditioning_cache_key(tts_digest: str, ref_audio_sha256: str,
                                           extract_params: Mapping[str, Any] | None = None) -> str:
    return content_hash(dict(tts_digest=tts_digest, ref_audio_sha256=ref_audio_sha256,
                             extract_params=dict(extract_params or {})))


@dataclass(frozen=True)
class CachedCleanEntry:
    clean_cache_key: str
    clean_audio_sha256: str
    cached_audio_path: str
    duration_sec: float
    sample_rate: int
    actual_tts_adapter: str
    actual_tts_is_mock: bool
    actual_tts_digest: str
    actual_verifier_adapter: str
    actual_verifier_is_mock: bool
    actual_verifier_digest: str
    clean_signal_metrics: dict
    clean_asr_metrics: dict


class VerifiedCleanCache:
    def __init__(self, output_root: str | Path) -> None:
        self.root = Path(output_root).resolve()
        self.store = self.root / 'cache' / 'clean'
        self.store.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / 'ledger.sqlite3'
        with closing(self._connect()) as db, db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('BEGIN IMMEDIATE')
            db.execute('''CREATE TABLE IF NOT EXISTS verified_clean_cache (
                clean_cache_key TEXT PRIMARY KEY, clean_audio_sha256 TEXT NOT NULL,
                cached_audio_path TEXT NOT NULL, duration_sec REAL NOT NULL, sample_rate INTEGER NOT NULL,
                actual_tts_adapter TEXT NOT NULL, actual_tts_is_mock INTEGER NOT NULL, actual_tts_digest TEXT NOT NULL,
                actual_verifier_adapter TEXT NOT NULL, actual_verifier_is_mock INTEGER NOT NULL, actual_verifier_digest TEXT NOT NULL,
                clean_signal_metrics_json TEXT NOT NULL, clean_asr_metrics_json TEXT NOT NULL, created_at TEXT NOT NULL)''')

    def _connect(self):
        db = sqlite3.connect(self.db_path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA synchronous=FULL')
        return db

    @staticmethod
    def _matches(path: Path, digest: str) -> bool:
        try:
            return path.is_file() and file_hash(str(path)) == digest
        except FileNotFoundError:
            return False

    def get(self, clean_cache_key: str, *, allow_mock_commit: bool,
            approved_verifier_digests: tuple[str, ...] = ()) -> CachedCleanEntry | None:
        with closing(self._connect()) as db:
            row = db.execute('SELECT * FROM verified_clean_cache WHERE clean_cache_key=?', (clean_cache_key,)).fetchone()
        if row is None:
            return None
        fields = dict(row)
        for role in ('tts', 'verifier'):
            name = f'actual_{role}_is_mock'
            fields[name] = bool(fields[name])
            if fields[name] and allow_mock_commit is not True:
                return None
        if allow_mock_commit is not True and approved_verifier_digests and fields['actual_verifier_digest'] not in approved_verifier_digests:
            return None
        digest = fields['clean_audio_sha256']
        path = Path(fields['cached_audio_path'])
        if path != self.store / f'{digest}.wav' or not self._matches(path, digest):
            return None
        del fields['created_at']
        for name in ('clean_signal_metrics', 'clean_asr_metrics'):
            fields[name] = json.loads(fields.pop(name + '_json'))
        return CachedCleanEntry(**fields)

    def put(self, clean_cache_key: str, audio_path: str, *, clean_audio_sha256: str, duration_sec: float,
            sample_rate: int, actual_tts_adapter: str, actual_tts_is_mock: bool, actual_tts_digest: str,
            actual_verifier_adapter: str, actual_verifier_is_mock: bool, actual_verifier_digest: str,
            clean_signal_metrics: dict, clean_asr_metrics: dict) -> bool:
        if not all(type(flag) is bool for flag in (actual_tts_is_mock, actual_verifier_is_mock)):
            raise ValueError('expected explicit producer and verifier mock attestations')
        with tempfile.NamedTemporaryFile(dir=self.store, delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            with open(audio_path, 'rb') as src, staged.open('wb') as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
            if not self._matches(staged, clean_audio_sha256):
                raise ValueError('verified clean WAV changed before cache insertion')
            target = self.store / f'{clean_audio_sha256}.wav'
            with closing(self._connect()) as db, db:
                db.execute('BEGIN IMMEDIATE')
                existing = db.execute('SELECT clean_audio_sha256 FROM verified_clean_cache WHERE clean_cache_key=?',
                                      (clean_cache_key,)).fetchone()
                if existing and existing[0] != clean_audio_sha256:
                    return False
                if not self._matches(target, clean_audio_sha256):
                    os.replace(staged, target)
                fsync_path_and_parents(target, self.root)
                db.execute('''INSERT OR IGNORE INTO verified_clean_cache VALUES
                              (?,?,?,?,?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)''',
                           (clean_cache_key, clean_audio_sha256, str(target), duration_sec, sample_rate,
                            actual_tts_adapter, actual_tts_is_mock, actual_tts_digest, actual_verifier_adapter,
                            actual_verifier_is_mock, actual_verifier_digest, canonical_json(clean_signal_metrics),
                            canonical_json(clean_asr_metrics)))
            return True
        finally:
            staged.unlink(missing_ok=True)
