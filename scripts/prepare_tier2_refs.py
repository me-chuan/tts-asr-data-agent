#!/usr/bin/python3
"""Select and convert diverse Tier 2 reference voices from the Yodas pool.

The Round 1 minimal worker originally cloned a single reference speaker for
every synthetic utterance. This script prepares a small, dialect-balanced set
of clean reference clips (24 kHz mono WAV + transcript) that the worker rotates
across samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

DIALECT_ORDER = ('American', 'British', 'Australian', 'Indian', 'Canadian', 'European', 'Other')
GENDER_WORDS = ('female', 'male')


def dialect_bucket(dialect):
    text = (dialect or '').lower()
    if 'american' in text:
        return 'American'
    if 'british' in text:
        return 'British'
    if 'australian' in text:
        return 'Australian'
    if 'indian' in text:
        return 'Indian'
    if 'canadian' in text:
        return 'Canadian'
    if any(word in text for word in ('european', 'german', 'hochdeutsch', 'non-native', 'eastern')):
        return 'European'
    return 'Other'


def gender_of(row):
    description = ((row.get('gemini_res') or {}).get('speaker_description') or '').lower()
    for gender in GENDER_WORDS:
        if gender in description:
            return gender
    return 'unknown'


def is_eligible(row):
    meta = row.get('gemini_res') or {}
    text = (meta.get('asr') or row.get('text') or '').strip()
    duration = row.get('duration')
    dnsmos = row.get('dnsmos')
    return (
        meta.get('noise_level') == 0
        and isinstance(dnsmos, (int, float)) and dnsmos >= 3.0
        and meta.get('naturalness') is not None and meta.get('naturalness') >= 3
        and isinstance(duration, (int, float)) and 4.0 <= duration <= 8.0
        and len(text.split()) >= 5
        and (meta.get('maybe_ai') or 0) <= 0.5
        and (meta.get('language') or 'en').startswith('en')
        and bool(row.get('_id') or row.get('speaker_id'))
    )


def _row_identity(row):
    return str(row.get('_id') or row.get('speaker_id') or row.get('pool_wav_path') or '')


def select_refs(rows, count=12):
    """Pick a deterministic, dialect- and gender-balanced reference set."""
    eligible = [row for row in rows if is_eligible(row)]
    buckets = {name: {'female': [], 'male': [], 'unknown': []} for name in DIALECT_ORDER}
    for row in eligible:
        buckets[dialect_bucket((row.get('gemini_res') or {}).get('dialect'))][gender_of(row)].append(row)
    for groups in buckets.values():
        for gender in groups:
            groups[gender].sort(key=lambda row: (-float(row.get('dnsmos') or 0), _row_identity(row)))
    selected, seen = [], set()
    turn = 0
    while len(selected) < count:
        added = False
        for name in DIALECT_ORDER:
            if len(selected) >= count:
                break
            order = ('female', 'male', 'unknown') if turn % 2 == 0 else ('male', 'female', 'unknown')
            for gender in order:
                pool = [row for row in buckets[name][gender] if _row_identity(row) not in seen]
                if not pool:
                    continue
                row = pool[0]
                seen.add(_row_identity(row))
                selected.append(row)
                added = True
                turn += 1
                break
        if not added:
            break
    return selected


def _load_rows(metadata_dir):
    for path in sorted(Path(metadata_dir).glob('*.json')):
        try:
            row = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        row['_metadata_path'] = str(path)
        yield row


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _convert(source, destination, sample_rate=24000):
    import numpy as np
    import soundfile as sf
    import soxr

    audio, rate = sf.read(str(source), dtype='float32', always_2d=True)
    mono = audio.mean(axis=1)
    if rate != sample_rate:
        mono = soxr.resample(mono, rate, sample_rate, quality='HQ')
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination), mono, sample_rate, subtype='PCM_16')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--pool', required=True, type=Path, help='Yodas pool language directory')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--manifest-name', default='refs.json')
    args = parser.parse_args(argv)
    if args.count < 1:
        raise SystemExit('--count must be positive')
    rows = list(_load_rows(args.pool / 'metadata'))
    refs = select_refs(rows, args.count)
    if len(refs) < args.count:
        raise SystemExit(f'only {len(refs)} eligible references, need {args.count}')
    output_dir = args.output_dir.expanduser().resolve()
    audio_dir = output_dir / 'audio'
    entries = []
    for row in refs:
        relative = row.get('pool_wav_path') or f"wavs/{row['speaker_id']}.mp3"
        candidates = (args.pool / relative, args.pool.parent / relative)
        source = next((path.resolve() for path in candidates if path.is_file()), None)
        if source is None:
            raise SystemExit(f'missing reference audio for {row.get("speaker_id")}: {candidates[0]}')
        speaker_id = re.sub(r'[^A-Za-z0-9_.-]+', '-', str(row.get('speaker_id') or row['_id']))
        destination = audio_dir / f'{speaker_id}.wav'
        _convert(source, destination)
        meta = row.get('gemini_res') or {}
        entries.append(dict(
            speaker_id=speaker_id,
            wav=str(destination),
            transcript=(meta.get('asr') or row.get('text') or '').strip(),
            dialect=meta.get('dialect'),
            gender=gender_of(row),
            dnsmos=row.get('dnsmos'),
            duration_sec=round(float(row.get('duration') or 0), 3),
            source_sha256=_file_sha256(source),
            wav_sha256=_file_sha256(destination),
        ))
    manifest = dict(pool=str(args.pool.expanduser().resolve()), count=len(entries),
                    sample_rate=24000, refs=entries)
    path = output_dir / args.manifest_name
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    for entry in entries:
        print(f"{entry['speaker_id']:24s} {entry['dialect']:28s} {entry['gender']:7s} "
              f"{entry['duration_sec']:.2f}s  {entry['transcript'][:60]}")
    print(f'wrote {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
