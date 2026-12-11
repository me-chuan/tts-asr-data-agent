"""CLI for the reference TTS-ASR data pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

from .backends import DotsTTSBackend, MockTTSBackend
from .errors import MockBackendPublishError
from .config import build_asr_backend, load_backend_config, load_config
from .models import content_hash, write_json
from .pipeline import PipelineRunner
from .planner import freeze_config, plan_samples
from .preflight import prepare_batch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a frozen TTS-ASR data BatchPlan")
    parser.add_argument("config", help="JSON policy, condition profiles, and sample specs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="Validate inputs and print the resolved samples as JSON")
    mode.add_argument("--clean-only", action="store_true", help="Generate and check dry audio only")
    mode.add_argument("--plan-only", action="store_true", help="Generate and validate a replayable config with the LLM")
    parser.add_argument("--max-workers", type=int, default=1, help="Number of concurrent samples")
    parser.add_argument("--output-root", help="Override the output directory in the policy")
    parser.add_argument("--enable-clean-cache", action="store_true",
                        help="Reuse previously verified clean audio across variants")
    parser.add_argument("--allow-mock-commit", action="store_true",
                        help="Test-only: allow mock publication for local smoke tests and demos")
    args = parser.parse_args(argv)
    try:
        policy, plan, profiles = load_config(args.config)
        if args.output_root:
            policy = replace(policy, output_root=args.output_root)
        backend_config = load_backend_config(args.config)
        tts_config = dict(backend_config["tts"])
        tts_type = tts_config.pop("type")
        if tts_type == "dots-tts":
            repo_path = (Path(args.config).resolve().parent / Path(tts_config.pop("repo_path")).expanduser()).resolve()
            tts_backend = DotsTTSBackend(str(repo_path), **tts_config)
            backend_config["tts"] = {**backend_config["tts"], "repo_path": str(repo_path)}
        elif tts_type == "mock":
            tts_backend = MockTTSBackend(policy.sample_rate)
        else:
            raise ValueError(f"unknown_tts_backend: {tts_type}")
        planner = backend_config["planner"]
        if args.plan_only and planner is None:
            raise ValueError("--plan-only requires a planner configuration")
        run_mode = ('plan_only' if args.plan_only else 'preflight' if args.preflight else
                    'clean_only' if args.clean_only else 'batch')
        asr_backend = build_asr_backend(backend_config["asr"]) if run_mode == 'batch' else None
        runner = PipelineRunner(policy, tts_backend=tts_backend, asr_backend=asr_backend,
                                allow_mock_commit=args.allow_mock_commit, enable_clean_cache=args.enable_clean_cache)
        extra = {"output_root": policy.output_root}
        input_plan_hash = content_hash(plan)
        with runner.run_context(plan.batch_id, input_plan_hash, run_mode) as run_dir:
            if planner is not None:
                plan, receipt = plan_samples(
                    policy, plan, profiles, tts_backend, planner, Path(args.config).resolve().parent,
                )
                prepared = prepare_batch(policy, plan, profiles, tts_backend.backend_id, tts_backend.backend_revision)
                rejected = [item for item in prepared if item.report.status != "accepted"]
                if rejected:
                    failures = ", ".join(code for item in rejected for code in item.report.failure_codes)
                    raise ValueError(f"LLM plan failed preflight: {failures}")
                plan_path = run_dir / "planned_config.json"
                write_json(str(run_dir / "planner_receipt.json"), receipt)
                write_json(str(plan_path), freeze_config(policy, plan, profiles, backend_config))
                runner.update_run_plan(plan, input_plan_hash)
                extra["planned_config"] = str(plan_path)
            runner.execute_batch(plan, profiles, run_mode, max_workers=args.max_workers)
            if args.preflight:
                report = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))
                extra["samples"] = report["samples"]
    except (MockBackendPublishError, KeyError, TypeError, ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    except subprocess.SubprocessError as error:
        print(f"Planner command failed: {type(error).__name__}", file=sys.stderr)
        return 2
    summary = {k: v for k, v in runner.last_summary.items() if k != "results"}
    print(json.dumps({**summary, **extra}, ensure_ascii=False, sort_keys=True))
    if args.plan_only:
        return 0
    if args.preflight:
        return 0 if all(item["report"]["status"] == "accepted" for item in extra["samples"]) else 2
    completed = "clean_verified" if args.clean_only else "committed"
    return 0 if summary[completed] == summary["planned"] else 2


if __name__ == "__main__":
    sys.exit(main())
