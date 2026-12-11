"""Stratified listening audits. Give reviewers the worksheet and audio, not the key."""
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import secrets
import shutil
import sqlite3
import tempfile
import wave

from ._json_io import atomic_text, read_jsonl, write_jsonl
from .asr_normalizer import normalize_for_asr_scoring
from .ledger import SQLiteCommitLedger
from .verifiers import _edit_distance

STRATA = ('accepted', 'review_required', 'quarantined')


@dataclass(frozen=True)
class StratumAuditMetrics:
    population_size: int
    sampled_count: int
    scored_count: int
    exact_match_rate: float | None
    error_rate: float | None
    canonical_wer: float | None
    openasr_wer: float | None


@dataclass(frozen=True)
class BlindAuditSummary:
    strata: dict[str, StratumAuditMetrics]
    false_accept_rate: float | None
    false_reject_rate: float | None
    population_weighted_error_rate: float | None
    compound_alignment: bool
    excluded_counts: dict[str, int]


class _NonAuditable(ValueError):
    """Expected absence of listening evidence in an attempt record."""


def _item(record, stratum):
    path = (record.get('audio_path') or record.get('augmented_audio_path') or
            record.get('clean_audio_path'))
    metrics = next((a['report']['metrics'] for a in reversed(record.get('attempts', []))
                    if a.get('stage') in ('clean_asr', 'final_asr') and
                    (not a.get('artifact_path') or a['artifact_path'] == path)), {})
    reference = record.get('training_transcript', metrics.get('reference_transcript'))
    if not path or not Path(path).is_file():
        raise _NonAuditable('missing_audio')
    if not isinstance(reference, str) or not reference.strip():
        raise _NonAuditable('missing_transcript')
    span = metrics.get('critical_span')
    return dict(stratum=stratum, sample_id=record['sample_id'], variant_id=record['variant_id'],
                audio_path=path, training_transcript=reference,
                verifier_transcript=record.get('verifier_transcript', metrics.get('auxiliary_asr_transcript', '')),
                critical_spans=record.get('critical_spans', [span] if span else []))


def _write(items, output_dir, size, seed, presentation_seed, excluded_counts):
    if type(size) is not int or size < 1:
        raise ValueError('sample_per_stratum must be a positive integer')
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    selected = []
    for stratum in STRATA:
        pool = [item for item in items if item['stratum'] == stratum]
        for item in rng.sample(pool, min(size, len(pool))):
            selected.append(dict(item, population_size=len(pool)))
    presentation = random.Random(secrets.randbits(64) if presentation_seed is None else presentation_seed)
    presentation.shuffle(selected)
    worksheet, key = [], {}
    # Original paths can themselves contain a routing decision or transcript.
    audio_dir = directory / 'blind_audio'
    audio_dir.mkdir(exist_ok=True)
    for item in selected:
        opaque = hashlib.sha256(f'{presentation.getrandbits(128)}:{item["audio_path"]}'.encode()).hexdigest()[:32]
        target = audio_dir / (opaque + '.wav')
        with tempfile.NamedTemporaryFile(dir=audio_dir, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            shutil.copyfile(item['audio_path'], tmp_path)
            with wave.open(str(tmp_path), 'rb') as wav:
                duration = wav.getnframes() / wav.getframerate()
            tmp_path.replace(target)
        finally:
            tmp_path.unlink(missing_ok=True)
        worksheet.append(dict(audit_item_id=opaque, audio_path=str(target.resolve()), duration_sec=duration,
                              blind_transcript='', critical_span_recoverable=None, audio_intelligible=None, notes=''))
        key[opaque] = item
    sheet_path, key_path = directory / 'blind_worksheet.jsonl', directory / 'answer_key.json'
    with atomic_text(key_path) as stream:
        json.dump(dict(items=key, excluded_counts=excluded_counts), stream, ensure_ascii=False, indent=2)
    write_jsonl(sheet_path, worksheet)
    return sheet_path, key_path


def _ratio(num, den):
    return num / den if den else None


class BlindAuditKit:
    @staticmethod
    def build_worksheet_from_attempts(attempts_paths, *, output_dir, sample_per_stratum=10, seed=42,
                                      presentation_seed: int | None = None):
        excluded = Counter()
        items = []
        for path in sorted(map(Path, attempts_paths)):
            record = json.loads(path.read_text(encoding='utf-8'))
            status = record['status']
            if status in ('committed', 'accepted', 'accepted_normal', 'accepted_hard'):
                status = 'accepted'
            if status in ('infra_failed', 'clean_verified', 'commit_conflict', 'preflight_failed', 'surplus_verified'):
                excluded[status] += 1
                continue
            if status not in STRATA:
                raise ValueError(f'{path}: unknown audit status {status}')
            try:
                items.append(_item(record, status))
            except _NonAuditable as exc:
                excluded[str(exc)] += 1
        return _write(items, output_dir, sample_per_stratum, seed, presentation_seed, dict(excluded))

    @staticmethod
    def build_worksheet_from_ledger(ledger: SQLiteCommitLedger, *, quarantine_path=None, output_dir,
                                    sample_per_stratum=10, seed=42, presentation_seed: int | None = None):
        items = []
        with closing(ledger._connect()) as db:
            db.row_factory = sqlite3.Row
            db.execute('BEGIN')
            for row in db.execute('SELECT record_json FROM committed_records ORDER BY dataset_id,sample_id,variant_id'):
                items.append(_item(json.loads(row[0]), 'accepted'))
            for row in db.execute("SELECT * FROM review_queue WHERE status='pending' ORDER BY review_id"):
                items.append(_item({**json.loads(row['record_json']), **row}, 'review_required'))
        excluded = Counter()
        if quarantine_path is not None:
            for row in read_jsonl(quarantine_path):
                if row['status'] == 'quarantined':
                    try:
                        items.append(_item(row, 'quarantined'))
                    except _NonAuditable as exc:
                        excluded[str(exc)] += 1
        return _write(items, output_dir, sample_per_stratum, seed, presentation_seed, dict(excluded))

    @staticmethod
    def score_worksheet(worksheet_path, answer_key_path, *, language='en') -> BlindAuditSummary:
        """Blank transcripts without an intelligibility judgment are unscored. Error is a canonical mismatch or an
        explicit negative listening judgment. A false rejection additionally
        requires affirmative intelligibility. Undefined rates are None, not 0.
        WERs are micro-averaged over normalized reference words.
        """
        try:
            from kaldialign import edit_distance
        except ImportError:
            edit_distance = None
        key = json.loads(Path(answer_key_path).read_text(encoding='utf-8'))
        # Older answer keys were bare item maps without exclusion metadata.
        excluded = key.get('excluded_counts', {})
        key = key.get('items', key)
        counts = {s: Counter() for s in STRATA}
        seen = set()
        for row in read_jsonl(worksheet_path):
            item_id = row['audit_item_id']
            if item_id in seen or item_id not in key:
                raise ValueError('duplicate or unknown audit_item_id')
            seen.add(item_id)
            item = key[item_id]
            c = counts[item['stratum']]
            c['population'] = item['population_size']
            c['sampled'] += 1
            for field in ('critical_span_recoverable', 'audio_intelligible'):
                if row[field] is not None and type(row[field]) is not bool:
                    raise ValueError(f'{field} must be boolean or null')
            if not row['blind_transcript'].strip() and row['audio_intelligible'] is None:
                continue
            ref, hyp = (normalize_for_asr_scoring(t, language).split() for t in
                        (item['training_transcript'], row['blind_transcript']))
            errors = _edit_distance(ref, hyp)
            merged = edit_distance(ref, hyp, merge_compounds=True) if edit_distance and ref else None
            c['words'] += len(ref)
            c['merged_words'] += merged['ref_len'] if merged else len(ref)
            c['errors'] += errors
            c['merged_errors'] += merged['total'] if merged else errors
            c['scored'] += 1
            c['exact'] += ref == hyp
            ok = ref == hyp and row['critical_span_recoverable'] is not False and row['audio_intelligible'] is not False
            c['bad'] += not ok
            c['recoverable'] += ok and row['audio_intelligible'] is True
        if seen != key.keys():
            raise ValueError('worksheet missing sampled audit_item_ids')
        strata = {s: StratumAuditMetrics(c['population'], c['sampled'], c['scored'], _ratio(c['exact'], c['scored']),
                                         _ratio(c['bad'], c['scored']), _ratio(c['errors'], c['words']),
                                         _ratio(c['merged_errors'], c['merged_words'])) for s, c in counts.items()}
        population = sum(m.population_size for m in strata.values())
        weighted = None
        if population and all(not m.population_size or m.scored_count for m in strata.values()):
            weighted = sum(m.population_size * (m.error_rate or 0) for m in strata.values()) / population
        rejected = [counts[s] for s in ('review_required', 'quarantined') if counts[s]['population']]
        frr = None
        if all(c['scored'] for c in rejected):
            frr = _ratio(sum(c['population'] * c['recoverable'] / c['scored'] for c in rejected),
                         sum(c['population'] for c in rejected))
        return BlindAuditSummary(strata, strata['accepted'].error_rate, frr, weighted, edit_distance is not None,
                                 excluded)
