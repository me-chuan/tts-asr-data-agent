"""Persistent, split-exclusive ownership of corpus and synthesis identities."""
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from .audio import compute_pcm_float32_sha256, file_hash
from .errors import SplitLeakageError
from .text import normalize_text


@dataclass(frozen=True, order=True)
class SplitConflict:
    kind: str
    key: str
    existing_split: str
    target_split: str
    origin: str


def canonicalize_path(path: str) -> str:
    resolved = str(Path(path).expanduser().resolve())
    return resolved.removeprefix('/aistor') if resolved.startswith('/aistor/') else resolved


def text_digest(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode()).hexdigest()


def _rows(path):
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f'{path}:{number}: expected JSON object')
                yield row


_FAMILIES = ('ami', 'earnings22', 'gigaspeech', 'librispeech', 'spgispeech', 'voxpopuli')
# Recording hints used by RSI IdentityIndex when explicit metadata is absent.
_HINTS = {
    'ami': (r'(?<![A-Z])([A-Z]{2}\d{4}[a-z])', 'meeting'),
    'earnings22': (r'(?i)(?:Earnings22__|/)(\d{5,})(?:__|\.wav)', 'recording'),
    'gigaspeech': (r'([A-Z]+\d+)_S\d+', 'recording'),
    'voxpopuli': (r'(\d{8}-\d{4}-[A-Za-z]+(?:-[A-Za-z]+)?)', 'session'),
    'spgispeech': (r'(?i)([0-9a-f]{32})[_/]\d+', 'recording'),
    'monsoon': (r'(?<!\d)(\d{8}_\d+)_', 'recording'),
    'urgent': (r'(?i)(fileid_\d+)', 'recording'),
}


def _normalized_sid(row):
    return str(row.get('sample_id') or row.get('id') or '').removeprefix('rover__')


def _cache_metadata_hashes(row, pcm, audio):
    sid = _normalized_sid(row)
    if sid:
        if digest := row.get('pcm_sha256') or row.get('pcm_float32_sha256'):
            pcm[sid] = digest
        if digest := row.get('audio_sha256'):
            audio[sid] = digest.lower()


def _manifest_keys(row, directory, *, use_precomputed_hashes: bool = False, require_16k: bool = False,
                   precomputed_pcm=None, precomputed_audio=None):
    keys = defaultdict(set)
    names = ' '.join(str(row.get(k, '')) for k in ('family', 'dataset', 'sample_id', 'id', 'uttid')).lower()
    family = next((f for f in _FAMILIES if f in names), row.get('family') or row.get('dataset') or 'unknown')
    if row.get('uttid'):
        keys['sample_id'].add(f'{family}|uttid|{row["uttid"]}')
    metadata = row.get('source_metadata')
    if isinstance(metadata, dict) and metadata.get('hf_uttid'):
        keys['sample_id'].add(f'{family}|uttid|{metadata["hf_uttid"]}')
    paths = set()
    for data in (row, row.get('source'), row.get('source_metadata'), row.get('audio_source')):
        if not isinstance(data, dict):
            continue
        for field in ('id', 'sample_id', 'segment_id'):
            if data.get(field):
                keys['sample_id'].add(str(data[field]))
        for field in ('canonical_path', 'audio', 'source_audio', 'audio_path', 'ark_path', 'raw_path',
                      'path', 'source_path', 'reference_audio', 'reference_audio_path', 'source'):
            if isinstance(data.get(field), str) and data[field]:
                paths.add(directory / Path(data[field]).expanduser())
        for kind in ('source_family_id', 'speaker_id', 'norm_text_hash', 'reference_audio_hash'):
            if data.get(kind):
                keys[kind].add(str(data[kind]))
        for field in ('pcm_float32_sha256', 'pcm_sha256'):
            if data.get(field):
                keys['pcm_float32_sha256'].add(str(data[field]))
        for field in ('source_recording_id', 'recording_id', 'parent_id', 'group', 'groups', 'session',
                      'session_id', 'chapter', 'chapter_id', 'source_id'):
            values = data.get(field)
            for value in values if isinstance(values, list) else [values]:
                if value is not None and str(value):
                    keys['source_recording_id'].add(str(value).replace('librispeech|chapter|', 'librispeech|'))
                    if field not in ('group', 'groups'):
                        keys['source_recording_id'].add(f'{family}|{field}|{value}')
                    if family == 'earnings22' and str(value).isdigit():
                        keys['source_recording_id'].add(f'earnings22|recording|{value}')
        for field in ('training_transcript', 'transcript', 'text'):
            if data.get(field):
                keys['norm_text_hash'].add(text_digest(data[field].removeprefix('language English<asr_text>')))
    hints = ' '.join([*sorted(keys['sample_id']), *sorted(map(str, paths)), str(row.get('uttid', ''))])
    if family == 'librispeech':
        match = re.search(r'(?<!\d)(\d+)[-_](\d+)[-_]\d+(?!\d)', hints)
        if match:
            keys['source_recording_id'].add(f'librispeech|{match[1]}-{match[2]}')
    else:
        for prefix, (pattern, label) in _HINTS.items():
            if family.startswith(prefix) and (match := re.search(pattern, hints)):
                value = match[1].lower() if prefix in ('urgent', 'spgispeech') else match[1]
                keys['source_recording_id'].add(f'{prefix}|{label}|{value}')
    if use_precomputed_hashes:
        sid = _normalized_sid(row)
        if precomputed_pcm and sid in precomputed_pcm:
            keys['pcm_float32_sha256'].add(precomputed_pcm[sid])
        if precomputed_audio and sid in precomputed_audio:
            keys['reference_audio_hash'].add(precomputed_audio[sid])
    hash_audio = not (use_precomputed_hashes and keys.get('pcm_float32_sha256'))
    for path in paths:
        keys['canonical_path'].add(canonicalize_path(str(path)))
        if hash_audio and path.suffix.lower() == '.wav' and path.is_file():
            keys['reference_audio_hash'].add(file_hash(str(path)))
            keys['pcm_float32_sha256'].add(compute_pcm_float32_sha256(path, require_16k=require_16k))
    return keys


class GlobalSplitRegistry:
    canonicalize_path = staticmethod(canonicalize_path)

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute('PRAGMA journal_mode=WAL')
            with db:
                db.execute('BEGIN IMMEDIATE')
                self.initialize_identities(db)
                db.execute('''CREATE TABLE IF NOT EXISTS split_protected_manifests (
                    manifest_sha256 TEXT PRIMARY KEY, manifest_path TEXT NOT NULL, split TEXT NOT NULL,
                    role TEXT NOT NULL, row_count INTEGER NOT NULL, imported_at TEXT NOT NULL)''')

        backfill_from_committed_ledger(self.db_path)

    @staticmethod
    def initialize_identities(db):
        db.execute('''CREATE TABLE IF NOT EXISTS split_identities (
                    kind TEXT NOT NULL, key TEXT NOT NULL, split TEXT NOT NULL, origin TEXT NOT NULL,
                    registered_at TEXT NOT NULL, PRIMARY KEY(kind,key))''')

    def has_protected_pcm_holdouts(self) -> bool:
        with self._transaction() as db:
            return db.execute("""SELECT 1 FROM split_identities WHERE kind='pcm_float32_sha256'
                AND split IN ('dev','test','val','validation','audit','diag') LIMIT 1""").fetchone() is not None

    def _connect(self):
        db = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        db.execute('PRAGMA busy_timeout=30000')
        return db

    @contextmanager
    def _transaction(self, *, write=False):
        with closing(self._connect()) as db, db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db

    @staticmethod
    def identity_pairs(identities):
        pairs = set()
        for kind, values in identities.items():
            for key in values:
                if not key:
                    continue
                if kind == 'sample_id':
                    key = key.removeprefix('rover__')
                elif kind == 'canonical_path':
                    key = canonicalize_path(key)
                pairs.add((kind, key))
        return sorted(pairs)

    @staticmethod
    def _conflicts(db, pairs, split):
        hits = []
        for kind, key in pairs:
            row = db.execute('SELECT split,origin FROM main.split_identities WHERE kind=? AND key=? AND split!=?',
                             (kind, key, split)).fetchone()
            if row:
                hits.append(SplitConflict(kind, key, row[0], split, row[1]))
        return hits

    def check_identities(self, identities: dict[str, set[str] | list[str]], target_split: str) -> list[SplitConflict]:
        with self._transaction() as db:
            return self._conflicts(db, self.identity_pairs(identities), target_split)

    @classmethod
    def claim_in_transaction(cls, db, identities, split, origin):
        pairs = cls.identity_pairs(identities)
        hits = cls._conflicts(db, pairs, split)
        if hits:
            raise SplitLeakageError(hits)
        db.executemany('INSERT OR IGNORE INTO main.split_identities VALUES(?,?,?,?,CURRENT_TIMESTAMP)',
                       ((kind, key, split, origin) for kind, key in pairs))

    def register_identities(self, identities, split: str, origin: str) -> None:
        with self._transaction(write=True) as db:
            self.claim_in_transaction(db, identities, split, origin)

    @staticmethod
    def _guard_name(path, split):
        banned = {'dev_small.jsonl', 'test_all.jsonl', 'audit_manifest.jsonl', 'audit_small.jsonl'}
        for name in (path, path.resolve()):
            if split in ('diag', 'train') and (name.name in banned or
                    name.parts[-3:] == ('openasr_rsi_v2', 'data', 'dev.jsonl')):
                raise SplitLeakageError(f'{path}: protected RSI manifest cannot be used for {split}')

    def assert_safe_source_manifest(self, manifest_path: Path, *, intended_split: str) -> None:
        self._guard_name(manifest_path, intended_split)
        with self._transaction() as db:
            owner = db.execute('SELECT split FROM split_protected_manifests WHERE manifest_sha256=?',
                               (file_hash(str(manifest_path)),)).fetchone()
            if owner and owner[0] != intended_split:
                raise SplitLeakageError(f'{manifest_path}: protected manifest belongs to {owner[0]}')
            for row in _rows(manifest_path):
                pairs = self.identity_pairs(_manifest_keys(row, manifest_path.parent))
                hits = self._conflicts(db, pairs, intended_split)
                if hits:
                    raise SplitLeakageError(hits)

    def _import(self, path, split, origin, role, joins, *, use_precomputed_hashes: bool = False):
        self._guard_name(path, split)
        precomputed_pcm, precomputed_audio = {}, {}
        if use_precomputed_hashes:
            for upstream, _ in joins:
                self._guard_name(upstream, split)
                for row in _rows(upstream):
                    _cache_metadata_hashes(row, precomputed_pcm, precomputed_audio)
        selected = set()
        with self._transaction(write=True) as db:
            count = 0
            for row in _rows(path):
                sid = _normalized_sid(row)
                if joins and sid:
                    selected.add(sid)
                elif role == 'rover':
                    raise ValueError('ROVER row missing sample_id')
                keys = _manifest_keys(row, path.parent, use_precomputed_hashes=use_precomputed_hashes,
                                      precomputed_pcm=precomputed_pcm, precomputed_audio=precomputed_audio)
                self.claim_in_transaction(db, keys, split, origin)
                count += 1
            # Claim upstream identities only for selected IDs.
            for upstream, required in joins:
                self._guard_name(upstream, split)
                missing = selected.copy() if required else set()
                for row in _rows(upstream):
                    sid = _normalized_sid(row)
                    if sid in selected:
                        keys = _manifest_keys(row, upstream.parent, use_precomputed_hashes=use_precomputed_hashes)
                        self.claim_in_transaction(db, keys, split, origin)
                        missing.discard(sid)
                if missing:
                    raise ValueError(f'{upstream}: missing candidate for {min(missing)}')
            db.execute('INSERT OR IGNORE INTO split_protected_manifests VALUES(?,?,?,?,?,CURRENT_TIMESTAMP)',
                       (file_hash(str(path)), str(path.resolve()), split, role, count))
        return count

    def import_holdout_manifest(self, manifest_path: Path, *, split: str = 'test', metadata_path: Path | None = None,
                                origin: str | None = None, use_precomputed_hashes: bool = False) -> int:
        joins = [(metadata_path, False)] if metadata_path else []
        return self._import(manifest_path, split, origin or str(manifest_path), 'holdout', joins,
                            use_precomputed_hashes=use_precomputed_hashes)

    def import_rover_manifest(self, rover_path: Path, *, split: str = 'train', candidates_path: Path,
                              train_metadata_path: Path | None = None, allow_missing_metadata: bool = False) -> int:
        if train_metadata_path is None and not allow_missing_metadata:
            raise ValueError('train_metadata_path required')
        joins = [(candidates_path, True)]
        if train_metadata_path:
            joins.append((train_metadata_path, True))
        return self._import(rover_path, split, str(rover_path), 'rover', joins)


def committed_identities(row, directory):
    keys = _manifest_keys(row, directory, require_16k=True)
    for kind, values in row.get('split_identities', {}).items():
        keys[kind].update(values)
    for field, kind in [('text_family_id', 'source_family_id'), ('source_id', 'source_recording_id')]:
        if row.get(field):
            keys[kind].add(row[field])
    if row.get('clean_audio_path'):
        path = directory / row['clean_audio_path']
        keys['canonical_path'].add(str(path))
        keys['pcm_float32_sha256'].add(compute_pcm_float32_sha256(path))
    for attempt in row.get('attempts', []):
        if attempt.get('stage') == 'preflight':
            assets = attempt['report']['metrics'].get('asset_hashes', {})
            if assets.get('reference_audio'):
                keys['reference_audio_hash'].add(assets['reference_audio'])
    return keys


def backfill_from_committed_ledger(db_path: Path) -> None:
    """Index each immutable ledger row once, atomically with its migration marker."""
    with closing(sqlite3.connect(db_path, timeout=30)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='committed_records'").fetchone():
            return
        db.execute('CREATE TABLE IF NOT EXISTS split_indexed_records (ledger_rowid INTEGER PRIMARY KEY)')
        records = db.execute("""SELECT rowid, record_json FROM committed_records
            WHERE rowid NOT IN (SELECT ledger_rowid FROM split_indexed_records)""")
        for rowid, blob in records:
            row = json.loads(blob)
            split = row.get('split')
            if not isinstance(split, str) or not split.strip():
                raise SplitLeakageError(f'committed record {rowid} lacks a valid split')
            keys = committed_identities(row, Path(db_path).parent)
            GlobalSplitRegistry.claim_in_transaction(db, keys, split, f'ledger:{rowid}')
            db.execute('INSERT INTO split_indexed_records VALUES(?)', (rowid,))
