"""JSON configuration loading for the command line entry point."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .backends import ASRBackend, CommandASRBackend, MockASRBackend
from .models import (
    BatchPlan, ConditionProfile, CriticalSpanSpec, DatasetPolicy, SampleSpec, SemanticSpec,
    TargetPhenomenonSpec,
)


def _range(value: Any) -> tuple[float, float]:
    low, high = value
    return float(low), float(high)


def load_config(path: str) -> tuple[DatasetPolicy, BatchPlan, dict[str, ConditionProfile]]:
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    policy_raw = dict(raw["policy"])
    if "target_duration_range_sec" in policy_raw:
        policy_raw["target_duration_range_sec"] = _range(policy_raw["target_duration_range_sec"])
    for field in ("target_acoustic_clusters", "approved_aligner_digests", "approved_tagger_digests", "approved_editor_digests"):
        if field in policy_raw:
            if not isinstance(policy_raw[field], list):
                raise ValueError(f"{field} must be a JSON array")
            policy_raw[field] = tuple(policy_raw[field])
    policy = DatasetPolicy(**policy_raw)
    policy.validate()
    conditions = {}
    for item in raw.get("condition_profiles", []):
        profile_raw = dict(item)
        for field in ("target_snr_db_range", "rt60_sec_range", "speaking_rate_range"):
            if field in profile_raw and profile_raw[field] is not None:
                profile_raw[field] = _range(profile_raw[field])
        terms = profile_raw.get("target_terms", [])
        if not isinstance(terms, list) or not all(isinstance(term, str) for term in terms):
            raise ValueError("target_terms must be an array of strings")
        pairs = profile_raw.get("minimal_pairs", [])
        if not isinstance(pairs, list) or not all(
            isinstance(p, list) and len(p) == 2 and all(isinstance(s, str) for s in p) for p in pairs
        ):
            raise ValueError("minimal_pairs must contain pairs of strings")
        profile_raw.update(target_terms=tuple(terms), minimal_pairs=tuple(tuple(p) for p in pairs))
        profile = ConditionProfile(**profile_raw)
        if profile.profile_id in conditions:
            raise ValueError(f"duplicate_condition_profile_id: {profile.profile_id}")
        conditions[profile.profile_id] = profile
    samples = []
    config_dir = Path(path).resolve().parent
    for row in raw.get("samples", []):
        item = dict(row)
        if item.get("target_phenomenon") is not None:
            target = dict(item["target_phenomenon"])
            target["critical_spans"] = tuple(
                CriticalSpanSpec(**span, language=item["language"]) for span in target.get("critical_spans", ())
            )
            item["target_phenomenon"] = TargetPhenomenonSpec(**target)
        if item.get("semantic_spec") is not None:
            semantic = dict(item["semantic_spec"])
            semantic["accepted_spoken_forms"] = tuple(semantic.get("accepted_spoken_forms", ()))
            item["semantic_spec"] = SemanticSpec(**semantic)
            if item["semantic_spec"].sentence_template is not None:
                item.setdefault("tts_input", "")
                item.setdefault("training_transcript", "")
        for field in ("reference_audio", "noise_path", "rir_path"):
            if item.get(field):
                item[field] = str(config_dir / Path(item[field]).expanduser())
        item["target_duration_range_sec"] = (
            _range(item["target_duration_range_sec"]) if "target_duration_range_sec" in item
            else policy.target_duration_range_sec
        )
        samples.append(SampleSpec(**item))
    plan_raw = dict(raw.get("batch_plan", {}))
    plan_raw.setdefault("batch_id", samples[0].batch_id if samples else "batch-unknown")
    plan_raw.setdefault("policy_version", policy.policy_version)
    plan_raw["condition_profile_ids"] = tuple(plan_raw.get("condition_profile_ids", conditions))
    plan = BatchPlan(sample_specs=tuple(samples), **plan_raw)
    return policy, plan, conditions


def build_asr_backend(config: dict[str, Any]) -> ASRBackend:
    options = dict(config)
    kind = options.pop("type")
    if kind == "command":
        return CommandASRBackend(**options)
    if kind == "mock":
        return MockASRBackend(**options)
    raise ValueError(f"unknown_asr_backend: {kind}")


def load_backend_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {
        "tts": raw.get("tts_backend", {"type": "mock"}),
        "asr": raw.get("asr_backend", {"type": "mock"}),
        "planner": raw.get("planner"),
    }
