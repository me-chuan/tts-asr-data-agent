#!/usr/bin/env python3
"""Materialize whole-file 16 kHz target-domain anchors from the RSI GT pool.

The GT manifest stores GigaSpeech/SPGISpeech audio inside ``.ark`` shards as
``path.ark:byte_offset``. The Tier 2 anchor selector needs plain whole-file
16 kHz WAVs, so this script decodes a deterministic sample, writes PCM16 WAVs
and a manifest that ``scripts/vc_tier2_worker.py`` can consume directly.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import sys

RSI_PIPELINE = Path(os.environ.get('RSI_ROOT', str(Path.home() / 'rsi' / 'RSI-sure-tagger-base'))) / 'pipeline'
DATASET_KEYS = ('gigaspeech', 'spgispeech', 'voxpopuli')


def dataset_of(row, datasets):
    path = str(row.get('audio') or row.get('source_audio') or row.get('audio_path') or '').lower()
    return next((name for name in datasets if name in path), None)


def speaker_of(row, dataset):
    identifier = str(row.get('id') or '')
    if dataset == 'gigaspeech':
        match = re.search(r'__(AUD\d+)_S\d+__', identifier)
        if match:
            return match.group(1)
    # Fall back to the recording portion of the identifier/ark path.
    return identifier or str(row.get('audio') or '')


def select_rows(gt_path, datasets, count, *, min_duration=2.0, max_duration=30.0,
                max_candidates=60000):
    selected, speakers = [], set()
    with open(gt_path, encoding='utf-8') as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            dataset = dataset_of(row, datasets)
            if dataset is None or row.get('start_sample_16k') != 0:
                continue
            end = row.get('end_sample_16k')
            if type(end) is not int or end <= 0:
                continue
            duration = end / 16000
            if not min_duration <= duration <= max_duration:
                continue
            text = str(row.get('text') or '').removeprefix('language English<asr_text>').strip()
            if not text:
                continue
            speaker = speaker_of(row, dataset)
            if not speaker or speaker in speakers:
                continue
            speakers.add(speaker)
            selected.append(dict(row, _dataset=dataset, _speaker=speaker, _text=text, _duration=duration))
            if len(selected) >= max_candidates:
                break
    if len(selected) < count:
        raise SystemExit(f'only {len(selected)} eligible rows, need {count}')
    step = max(1, len(selected) // count)
    return selected[::step][:count]


def materialize(rows, output_dir):
    output_dir = Path(output_dir).expanduser().resolve()
    audio_dir = output_dir / 'audio'
    audio_dir.mkdir(parents=True, exist_ok=True)
    if str(RSI_PIPELINE) not in sys.path:
        sys.path.insert(0, str(RSI_PIPELINE))
    from rsi_audio import read_wave
    import soundfile as sf

    manifest = output_dir / 'anchors.jsonl'
    written = []
    with manifest.open('w', encoding='utf-8') as out:
        for index, row in enumerate(rows):
            waveform = read_wave(row)
            path = audio_dir / f"{row['_dataset']}-{index:05d}.wav"
            sf.write(str(path), waveform, 16000, subtype='PCM_16')
            frames = len(waveform)
            record = dict(
                id=str(row.get('id') or path.stem), audio=str(path), audio_path=str(path),
                text=row['_text'], training_transcript=row['_text'], transcript=row['_text'],
                speaker_id=row['_speaker'], dataset=row['_dataset'], domain=row['_dataset'],
                duration_sec=frames / 16000, start_sample_16k=0, end_sample_16k=frames,
                split='train',
            )
            out.write(json.dumps(record, ensure_ascii=False) + '\n')
            written.append(record)
            if (index + 1) % 25 == 0:
                print(f'[anchors] {index + 1}/{len(rows)}', flush=True)
    print(f'[anchors] wrote {len(written)} anchors to {manifest}')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--gt-jsonl', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--count', type=int, default=340)
    parser.add_argument('--datasets', default='gigaspeech',
                        help='comma-separated path keywords (default: gigaspeech)')
    parser.add_argument('--min-duration', type=float, default=2.0)
    parser.add_argument('--max-duration', type=float, default=30.0)
    args = parser.parse_args(argv)
    datasets = tuple(part.strip().lower() for part in args.datasets.split(',') if part.strip())
    if not datasets or args.count < 1:
        raise SystemExit('datasets and a positive count are required')
    rows = select_rows(args.gt_jsonl, datasets, args.count,
                       min_duration=args.min_duration, max_duration=args.max_duration)
    manifest = materialize(rows, args.output_dir)
    print(f'[anchors] dataset counts: '
          f'{ {name: sum(r["_dataset"] == name for r in rows) for name in datasets} }')
    print(f'[anchors] distinct speakers: {len({r["_speaker"] for r in rows})}')
    return 0 if manifest.is_file() else 1


if __name__ == '__main__':
    raise SystemExit(main())
