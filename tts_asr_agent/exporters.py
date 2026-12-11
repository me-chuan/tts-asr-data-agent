"""Materialize whole-file, mono 16 kHz Qwen3 ASR training examples."""
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
import fcntl
import json
import math
import os
import wave
from pathlib import Path
import random

from ._json_io import atomic_text, dump_jsonl, read_jsonl
from .audio import compute_pcm_float32_sha256, file_hash, read_wav
from .errors import LedgerIntegrityError, MockBackendPublishError, SplitLeakageError
from .ledger import SQLiteCommitLedger
from .split_registry import GlobalSplitRegistry, _manifest_keys, committed_identities

_AUTO_REGISTRY = object()
PREFIX = 'language English<asr_text>'


@dataclass(frozen=True)
class ExportReceipt:
    export_id: str
    manifest_sha256: str
    total_rows: int
    real_rows: int
    synth_rows: int
    accepted_normal_rows: int
    accepted_hard_rows: int
    unique_clean_parents: int
    independent_clean_hours: float
    total_exposed_synth_hours: float
    real_hours: float
    real_share: float
    target_real_ratio: float | None
    realized_real_share: float
    ratio_feasible: bool
    hard_share_of_synth: float
    max_duplication_used: int
    split_checked: bool
    split: str
    mode: str


@dataclass
class _Candidate:
    row: dict
    kind: str
    parent: str
    clean_seconds: float


def _candidate(record, kind, directory, limit, registry):
    real = kind == 'real'
    if record.get('split', 'train' if real else None) != 'train':
        raise SplitLeakageError('non-train split in input')
    audio = record.get('audio_path') or record['audio']
    path = str((directory / audio).resolve())
    raw = record.get('training_transcript', record.get('transcript'))
    if raw is None and real:
        raw = record.get('text', '').removeprefix(PREFIX)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('missing or blank transcript')
    try:
        digest = compute_pcm_float32_sha256(path, require_16k=True)
        wav = read_wav(path)
        if not 0 < wav.duration_sec <= limit:
            raise ValueError(f'duration out of range: {path}')
    except (OSError, EOFError, ValueError, wave.Error) as exc:
        if real:
            raise LedgerIntegrityError(f'invalid real anchor {path}: {exc}') from exc
        raise
    if real:
        if (record.get('start_sample_16k', 0) != 0 or
                record.get('end_sample_16k', len(wav.samples)) != len(wav.samples) or
                record.get('audio_container') is not None):
            raise LedgerIntegrityError('real anchor must describe a whole audio file')
        for field in ('pcm_float32_sha256', 'pcm_sha256'):
            if field in record and record[field] != digest:
                raise LedgerIntegrityError(f'{field} mismatch: {path}')
    row = dict(audio=path, source_audio=path, audio_container=None, audio_byte_offset=None,
               audio_format='file', start_sample_16k=0, end_sample_16k=len(wav.samples), sample_rate=16000,
               channel_policy='mono_mean', preprocessing_id='tts_asr_agent_pcm16_to_f32_16k_v1',
               pcm_float32_sha256=digest, duration_sec=wav.duration_sec, text=PREFIX + raw, prompt='')
    if registry is not None:
        keys = (_manifest_keys if real else committed_identities)(record, directory)
        keys['pcm_float32_sha256'].add(digest)
        if not real:
            keys['reference_audio_hash'].add(record['clean_audio_sha256'])
        hits = registry.check_identities(keys, 'train')
        if hits:
            raise SplitLeakageError(hits)
    return _Candidate(row, kind, digest if real else record['clean_audio_sha256'],
                      0 if real else read_wav(record['clean_audio_path']).duration_sec)


def _select(candidates, real, ratio, hard_share, cap, rng):
    """Build bounded decks in passes (originals before copies). Every synth prefix
    respects the hard cap, so the majority deck may safely be downsampled.
    """
    rng.shuffle(candidates)
    rng.shuffle(real)
    candidates.sort(key=lambda c: c.kind == 'accepted_hard')
    parents, utterances = Counter(), Counter()
    def deck(pool):
        result = []
        hard = originals = 0
        for turn in range(1 if ratio is None else cap):
            before = len(result)
            for c in pool:
                utterance = c.row['pcm_float32_sha256']
                if max(parents[c.parent], utterances[utterance]) >= cap:
                    continue
                is_hard = c.kind == 'accepted_hard'
                if is_hard and (hard + 1) / (len(result) + 1) > hard_share:
                    continue
                result.append(c)
                hard += is_hard
                parents[c.parent] += 1
                utterances[utterance] += 1
            if turn == 0:
                originals = len(result)
            if before == len(result):
                break
        return result, originals
    synth, ns = deck(candidates if ratio != 1 else [])
    anchors, nr = deck(real if ratio != 0 else [])
    if ratio is None:
        return synth + anchors
    if ratio in (0, 1):
        return synth[:ns] + anchors[:nr]
    if not anchors or not synth:
        raise ValueError('mixed ratio requires both real and eligible synthetic audio')
    # Keep originals when possible. If bounded repeats cannot balance them,
    # reduce the majority side rather than exceeding the duplication cap.
    # ceil/floor (not round) keep the realized real share at or above the
    # target: 0.6/0.4 is 1.4999999999999998 in floating point, and rounding
    # 55.49999999999999 down silently produced 59.78% instead of 60%.
    odds = ratio / (1 - ratio)
    if nr < ns * odds:
        nr = min(len(anchors), max(1, math.ceil(ns * odds - 1e-9)))
        ns = min(ns, max(1, math.floor(nr / odds + 1e-9)))
    else:
        ns = min(len(synth), max(1, math.floor(nr / odds + 1e-9)))
        nr = min(nr, max(1, math.ceil(ns * odds - 1e-9)))
    return synth[:ns] + anchors[:nr]


class Qwen3ASRExporter:
    def export(self, ledger: SQLiteCommitLedger, output_jsonl: Path, *, real_anchor_jsonl: Path | None = None,
               target_real_ratio: float | None = None, max_hard_share: float = 0.25,
               max_duplication_factor: int = 3, max_duration_sec: float = 30.0,
               split_registry=_AUTO_REGISTRY, random_seed: int = 42,
               allow_mock_export: bool = False, approved_verifier_digests: tuple[str, ...] = ()) -> ExportReceipt:
        """Production by default. Ratios and shares denote fractions of exposed rows."""
        if not isinstance(ledger, SQLiteCommitLedger):
            raise TypeError('expected a SQLiteCommitLedger')
        if (not 0 < max_duration_sec <= 30 or not 0 <= max_hard_share <= 1 or
                type(max_duplication_factor) is not int or max_duplication_factor < 1 or
                target_real_ratio is not None and not 0 <= target_real_ratio <= 1):
            raise ValueError('invalid export limits')
        output_jsonl = Path(output_jsonl)
        receipt_path = output_jsonl.with_suffix('.export_receipt.json')
        if output_jsonl == receipt_path:
            raise ValueError('output path reserved for receipt')
        synth, real = [], []
        with closing(ledger._connect()) as db:
            db.execute('BEGIN')
            mode = db.execute("SELECT value FROM ledger_meta WHERE key='ledger_mode'").fetchone()
            mock = allow_mock_export is True and ledger._mock_allowed(db)
            if not mock and (mode != ('production',) or ledger.allow_mock_commit):
                raise MockBackendPublishError('production export requires a production ledger')
            if not mock:
                if max_duplication_factor > 3:
                    raise ValueError('production max_duplication_factor cannot exceed 3')
                if split_registry is None:
                    raise SplitLeakageError('production split checks cannot be disabled')
            if split_registry is _AUTO_REGISTRY:
                split_registry = None if mock else GlobalSplitRegistry(ledger.db_path)
            for blob, in db.execute('SELECT record_json FROM committed_records ORDER BY dataset_id,sample_id,variant_id'):
                record = json.loads(blob)
                ledger._check_provenance(record, approved_verifier_digests, mock_allowed=mock)
                ledger._check_files(record)
                kind = record['acceptance_class']
                if kind not in ('accepted_normal', 'accepted_hard'):
                    raise ValueError(f'unexpected committed acceptance class: {kind}')
                synth.append(_candidate(record, kind, Path.cwd(), max_duration_sec, split_registry))
        if real_anchor_jsonl is not None:
            path = Path(real_anchor_jsonl)
            for record in read_jsonl(path):
                real.append(_candidate(record, 'real', path.parent, max_duration_sec, split_registry))
            if split_registry is not None:
                split_registry.assert_safe_source_manifest(path, intended_split='train')
        rng = random.Random(random_seed)
        selected = _select(synth, real, target_real_ratio, max_hard_share, max_duplication_factor, rng)
        rng.shuffle(selected)
        rows, clean = [], {}
        parents, utterances, counts = Counter(), Counter(), Counter()
        real_sec = synth_sec = 0.
        for i, c in enumerate(selected):
            row = dict(c.row, id=f'qwen3-{i:09d}')
            if split_registry is not None:
                hits = split_registry.check_identities({'sample_id': [row['id']]}, 'train')
                if hits:
                    raise SplitLeakageError(hits)
            rows.append(row)
            counts[c.kind] += 1
            parents[c.parent] += 1
            utterances[row['pcm_float32_sha256']] += 1
            if c.kind == 'real':
                real_sec += row['duration_sec']
            else:
                clean[c.parent] = c.clean_seconds
                synth_sec += row['duration_sec']
        nr, nh = counts['real'], counts['accepted_hard']
        ns = len(rows) - nr
        share = nr / max(1, len(rows))
        feasible = target_real_ratio is None or (bool(rows) and math.isclose(share, target_real_ratio))
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        # Serialize the two renames among exporters targeting this directory.
        fd = os.open(output_jsonl.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with atomic_text(receipt_path) as companion, atomic_text(output_jsonl) as manifest:
                dump_jsonl(manifest, rows)
                manifest.flush()
                digest = file_hash(manifest.name)
                receipt = ExportReceipt(
                    digest, digest, len(rows), nr, ns, ns-nh, nh, len(clean), sum(clean.values())/3600,
                    synth_sec/3600, real_sec/3600, share, target_real_ratio, share, feasible, nh/max(1, ns),
                    max((*parents.values(), *utterances.values()), default=0), split_registry is not None,
                    'train', 'test_mock' if mock else 'production')
                json.dump(asdict(receipt), companion, indent=2)
        finally:
            os.close(fd)
        return receipt
