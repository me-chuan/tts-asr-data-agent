"""Split a frozen plan into independent output-rooted batch plans."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--chunks", type=int, default=10)
    args = parser.parse_args()
    if args.chunks < 1:
        raise SystemExit("--chunks must be positive")

    source = json.loads(args.plan.read_text(encoding="utf-8"))
    samples = list(source.get("samples", []))
    if not samples:
        raise SystemExit("plan has no samples")
    args.output_root.mkdir(parents=True, exist_ok=True)
    chunk_size = (len(samples) + args.chunks - 1) // args.chunks
    records = []
    for chunk_index, start in enumerate(range(0, len(samples), chunk_size), 1):
        rows = copy.deepcopy(samples[start : start + chunk_size])
        batch_id = f"{source['batch_plan']['batch_id']}-chunk-{chunk_index:02d}"
        for row in rows:
            row["batch_id"] = batch_id
        config = copy.deepcopy(source)
        config["policy"]["target_sample_count"] = len(rows)
        config["policy"]["output_root"] = str((args.output_root / f"chunk-{chunk_index:02d}").resolve())
        config["batch_plan"]["batch_id"] = batch_id
        config["samples"] = rows
        path = args.output_root / f"chunk-{chunk_index:02d}.json"
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        records.append({"chunk": chunk_index, "config": str(path.resolve()), "count": len(rows)})
    (args.output_root / "index.json").write_text(
        json.dumps({"source_plan": str(args.plan.resolve()), "chunks": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"chunks": len(records), "samples": len(samples), "index": str((args.output_root / 'index.json').resolve())}))


if __name__ == "__main__":
    main()
