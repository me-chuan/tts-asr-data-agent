#!/usr/bin/python3
"""Join RSI decode shards to a Dev manifest in manifest order."""
import argparse
import glob
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA = Path(os.environ.get('RSI_ROOT', str(Path.home() / 'rsi' / 'RSI-sure-tagger-base'))) / 'runs/openasr_rsi_upstream_train_v1/data'


def rows(path):
    with open(path, 'rb') as probe:
        compressed = probe.read(2) == b'\x1f\x8b'
    with (gzip.open if compressed else open)(path, 'rt', encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            record = json.loads(line)
            sid = record.get('sample_id')
            if not isinstance(sid, str) or not sid.strip():
                raise ValueError(f'{path}:{number}: missing sample_id')
            yield sid, record


def unique(index, sid, value, path):
    if sid in index:
        raise ValueError(f'{path}: duplicate sample_id {sid}')
    index[sid] = value


def convert(args):
    predictions = {}
    for patterns in args.predictions:
        for pattern in patterns:
            paths = [pattern] if Path(pattern).is_file() else sorted(glob.glob(pattern))
            if not paths:
                raise FileNotFoundError(pattern)
            for path in paths:
                for sid, row in rows(path):
                    hyp = row['prediction']
                    if not isinstance(hyp, str) or row.get('status', 'ok') not in ('ok', 'empty'):
                        raise ValueError(f'{path}: invalid prediction for {sid}')
                    unique(predictions, sid, hyp, path)
    metadata = {}
    for sid, row in rows(args.test_metadata):
        unique(metadata, sid, {k: row[k] for k in ('speaker_id', 'parent_id', 'chunk_index', 'group', 'source_id') if k in row}, args.test_metadata)

    out = args.output_jsonl
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with NamedTemporaryFile('w', encoding='utf-8', dir=out.parent, delete=False) as tmp:
        try:
            for sid, row in rows(args.dev_manifest):
                if sid in seen:
                    raise ValueError(f'{args.dev_manifest}: duplicate sample_id {sid}')
                seen.add(sid)
                if sid not in metadata or sid not in predictions:
                    raise ValueError(f'missing metadata or prediction for {sid}')
                meta = metadata[sid]
                ref = row.get('reference', row.get('text'))
                if not isinstance(ref, str):
                    raise ValueError(f'missing reference for {sid}')
                result = dict(domain=row['dataset'], uttid=row['uttid'], sample_id=sid,
                              reference=ref, hypothesis=predictions.pop(sid))
                result.update({k: meta.get(k, row.get(k)) for k in ('parent_id', 'chunk_index')})
                result['speaker_id'] = (row.get('speaker_id') or meta.get('speaker_id')
                                        or meta.get('group') or meta.get('source_id'))
                tmp.write(json.dumps(result, ensure_ascii=False) + '\n')
            if not seen or predictions:
                raise ValueError(f'empty Dev manifest or unexpected prediction IDs: {next(iter(predictions), None)}')
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, out)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True, action='append', nargs='+')
    parser.add_argument('--dev-manifest', type=Path, default=DATA / 'dev.jsonl')
    parser.add_argument('--test-metadata', type=Path, default=DATA / 'test_metadata.jsonl')
    parser.add_argument('--output-jsonl', type=Path, required=True)
    convert(parser.parse_args())
