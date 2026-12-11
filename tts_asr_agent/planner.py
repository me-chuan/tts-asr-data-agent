"""Expand a manually specified scenario into samples using a text LLM."""

from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import re
import subprocess
import urllib.error
import urllib.request

from .backends import TTSBackend
from .models import (
    PHENOMENON_TYPES, BatchPlan, ConditionProfile, CriticalSpanSpec, DatasetPolicy,
    SampleSpec, TargetPhenomenonSpec, content_hash, to_dict,
)
from .text import normalize_text


def _needs_noise(profile):
    return profile.noise_class != "clean" or profile.overlap_speech


def _structured(profile):
    return bool(profile.required_phenomenon or profile.target_terms or profile.minimal_pairs)


def _utterance(value):
    if not isinstance(value, str):
        raise ValueError("Planner utterance must be a string")
    text = value.strip()
    if not text or len(text) > 480 or len(text.splitlines()) != 1:
        raise ValueError("Planner produced an empty or invalid utterance")
    return text


def _parse_item(row, profile, language, structured):
    if isinstance(row, dict) and set(row) == {"text"} and not _structured(profile):
        text = _utterance(row["text"])
        return text, text, None
    keys = {"training_transcript", "tts_input", "phenomenon_type", "critical_spans"}
    if not structured or not isinstance(row, dict) or set(row) != keys:
        raise ValueError("Invalid planner sample fields for assigned profile")
    spans = row["critical_spans"]
    if not isinstance(spans, list) or (_structured(profile) and not spans):
        raise ValueError("Invalid or missing critical_spans for assigned profile")
    required = {"span_id", "category", "canonical_written", "accepted_spoken_forms"}
    parsed = []
    for span in spans:
        if not isinstance(span, dict) or not required <= span.keys() <= required | {"confusable_alternatives"}:
            raise ValueError("Invalid planner critical span fields")
        parsed.append(CriticalSpanSpec(**span, language=language))
    terms = (*profile.target_terms, *(item for pair in profile.minimal_pairs for item in pair))
    readings = {normalize_text(form) for span in parsed
                for form in (span.canonical_written, *span.accepted_spoken_forms)}
    if terms and not any(normalize_text(term) in readings for term in terms):
        raise ValueError("Planner critical_spans do not reference an assigned target")
    target = TargetPhenomenonSpec(row["phenomenon_type"], tuple(parsed))
    if profile.required_phenomenon and profile.required_phenomenon != target.phenomenon_type:
        raise ValueError("Planner phenomenon_type does not match assigned profile")
    return _utterance(row["training_transcript"]), _utterance(row["tts_input"]), target


def plan_samples(
    policy: DatasetPolicy,
    plan: BatchPlan,
    profiles: dict[str, ConditionProfile],
    tts: TTSBackend,
    planner: dict,
    config_dir: Path,
) -> tuple[BatchPlan, dict]:
    policy.validate()
    if plan.sample_specs or not plan.scenario or not plan.scenario.strip():
        raise ValueError("LLM planning requires a scenario and an empty samples list")
    if not plan.condition_profile_ids:
        raise ValueError("Scenario planning requires at least one condition profile")
    for profile_id in plan.condition_profile_ids:
        if profile_id not in profiles:
            raise ValueError(f"unknown_condition_profile: {profile_id}")

    planner_type = planner.get("type", "command")
    model, revision = planner["model"], planner["revision"]
    if not all(isinstance(value, str) and value.strip() for value in (model, revision)):
        raise ValueError("Planner model and revision are required")
    defaults = dict(planner.get("sample_defaults", {}))
    allowed = {
        "speaker_id", "reference_audio", "reference_transcript", "noise_id", "noise_path",
        "snr_db", "rir_id", "rir_path", "rt60_sec", "rir_keep_tail", "speaking_rate",
    }
    if defaults.keys() - allowed:
        raise ValueError("Unsupported fields in planner.sample_defaults")
    defaults = _resolve_asset_paths(defaults, config_dir)
    pools = _load_sample_pools(planner.get("sample_pools", {}), config_dir)
    if policy.random_seed is None:
        raise ValueError("Scenario planning requires a random_seed")
    rng = random.Random(policy.random_seed)

    assignments = _balanced_assignments(policy.target_sample_count, plan.condition_profile_ids, profiles, pools, rng)
    structured = any(_structured(profiles[key]) for key in plan.condition_profile_ids)
    schema = (
        'Follow sample_profile_order and each profile’s target terms and minimal pairs. '
        'Keep wording identical except for written spans expanded in tts_input. '
        'Use nonempty critical_spans for targeted phenomena. Allowed phenomenon types: '
        + ', '.join(PHENOMENON_TYPES) + '. Return only JSON of this shape: '
        '{"samples":[{"training_transcript":"...","tts_input":"...","phenomenon_type":"...",'
        '"critical_spans":[{"span_id":"...","category":"...","canonical_written":"...",'
        '"accepted_spoken_forms":["..."],"confusable_alternatives":[]}]}]}.'
        if structured else 'Return only JSON with this shape: {"samples":[{"text":"An utterance."}]}.'
    )
    request = {
        "messages": [
            {
                "role": "system",
                "content": (
                    'Generate natural, single-speaker utterances for text-to-speech. '
                    'Use the requested language and scenario. Write numbers as spoken words. '
                    'Use only speech, with no speaker labels, transcripts of background sounds, '
                    'stage directions or markdown. ' + schema
                ),
            },
            {
                "role": "user",
                "content": json.dumps({
                    "scenario": plan.scenario,
                    "language": policy.language,
                    **({"sample_profile_order": [key for key, _ in assignments]} if structured else {}),
                    "count": policy.target_sample_count,
                    "duration_sec": list(policy.target_duration_range_sec),
                    "condition_profiles": [
                        {
                            "profile_id": profile_id,
                            **({name: getattr(profiles[profile_id], name) for name in
                                ("entity_type", "phenomenon_type", "target_terms", "minimal_pairs")} if structured else {}),
                            "noise_class": profiles[profile_id].noise_class,
                            "target_snr_db": profiles[profile_id].target_snr_db,
                            "target_snr_db_range": profiles[profile_id].target_snr_db_range,
                            "rt60_sec": profiles[profile_id].rt60_sec,
                            "rt60_sec_range": profiles[profile_id].rt60_sec_range,
                        }
                        for profile_id in plan.condition_profile_ids
                    ],
                }, ensure_ascii=False),
            },
        ],
    }
    timeout = planner.get("timeout_sec", 120)
    if isinstance(timeout, bool):
        raise ValueError("Planner timeout must not be boolean")
    timeout = float(timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Planner timeout must be finite and positive")
    if planner_type == "command":
        command = planner["command"]
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) and arg for arg in command):
            raise ValueError("planner.command must be a non-empty list of arguments")
        response = subprocess.run(
            command, input=json.dumps(request), text=True, stdout=subprocess.PIPE, timeout=timeout, check=True,
        ).stdout.strip()
    elif planner_type == "api":
        response = _call_chat_api(request, planner, config_dir, timeout)
    else:
        raise ValueError(f"Unsupported planner type: {planner_type}")
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]+?)\s*```", response)
    output = json.loads(fenced[1] if fenced else response)
    if not isinstance(output, dict) or set(output) != {"samples"}:
        raise ValueError("Planner output must contain only the samples field")
    rows = output["samples"]
    if not isinstance(rows, list) or len(rows) != policy.target_sample_count:
        raise ValueError("Planner sample count does not match policy")

    specs = []
    seen = set()
    materialized_conditions = []
    for index, row in enumerate(rows, 1):
        profile_id, assets = assignments[index - 1]
        profile = profiles[profile_id]
        text, spoken, target = _parse_item(row, profile, policy.language, structured)
        normalized = normalize_text(text)
        if normalized in seen:
            raise ValueError("Planner produced a duplicated utterance")
        seen.add(normalized)
        selected = {**defaults, **assets}
        selected["snr_db"] = _sample_range(
            rng, profile.target_snr_db, profile.target_snr_db_range, "target_snr_db"
        ) if profile.target_snr_db is not None or profile.target_snr_db_range is not None else selected.get("snr_db")
        selected["rt60_sec"] = _sample_range(
            rng, profile.rt60_sec, profile.rt60_sec_range, "rt60_sec"
        ) if profile.rt60_sec is not None or profile.rt60_sec_range is not None else selected.get("rt60_sec")
        if profile.speaking_rate_range is not None:
            selected["speaking_rate"] = _sample_range(
                rng, None, profile.speaking_rate_range, "speaking_rate"
            )
        if not _needs_noise(profile):
            selected.pop("noise_id", None)
            selected.pop("noise_path", None)
            selected.pop("snr_db", None)
        elif not selected.get("noise_path"):
            raise ValueError(f"condition_profile_requires_noise_asset: {profile_id}")
        materialized_conditions.append({"sample_index": index, "condition_profile_id": profile_id, **selected})
        sample_id = f"planned-{index:04d}-{content_hash([plan.batch_id, normalized])[:12]}"
        specs.append(SampleSpec(
            sample_id=sample_id, batch_id=plan.batch_id, language=policy.language,
            domain=policy.domain, text_family_id=sample_id, condition_profile_id=profile_id,
            training_transcript=text, tts_input=spoken, target_phenomenon=target, source_id="llm-scenario",
            tts_backend_id=tts.backend_id, tts_backend_revision=tts.backend_revision,
            target_duration_range_sec=policy.target_duration_range_sec,
            augmentation_seed=index - 1, **selected,
        ))
    expanded = replace(
        plan, sample_specs=tuple(specs), planner_id=model,
        planner_revision=revision, prompt_hash=content_hash(request),
    )
    receipt = {"request": request, "response": output, "planner_id": model,
               "planner_revision": revision, "prompt_hash": expanded.prompt_hash,
               "random_seed": policy.random_seed, "sample_pools": pools,
               "plan_balance_report": _balance_report(specs, plan.condition_profile_ids, profiles, pools["noises"]),
               "materialized_conditions": materialized_conditions}
    return expanded, receipt


def _resolve_asset_paths(values: dict, config_dir: Path) -> dict:
    resolved = dict(values)
    for key in ("reference_audio", "noise_path", "rir_path"):
        if resolved.get(key):
            resolved[key] = str((config_dir / Path(resolved[key]).expanduser()).resolve())
    return resolved


def _load_sample_pools(raw: dict, config_dir: Path) -> dict[str, list[dict]]:
    if raw is None:
        return {"references": [], "noises": [], "rirs": []}
    if not isinstance(raw, dict):
        raise ValueError("planner.sample_pools must be an object")
    allowed = {"references", "noises", "rirs"}
    if set(raw) - allowed:
        raise ValueError("Unsupported planner.sample_pools field")
    pools = {}
    fields = {
        "references": {"speaker_id", "reference_audio", "reference_transcript"},
        "noises": {"noise_id", "noise_path"},
        "rirs": {"rir_id", "rir_path", "rir_keep_tail"},
    }
    for name, allowed_fields in fields.items():
        values = raw.get(name, [])
        if not isinstance(values, list):
            raise ValueError(f"planner.sample_pools.{name} must be a list")
        pool = []
        for item in values:
            if not isinstance(item, dict) or not item or set(item) - allowed_fields:
                raise ValueError(f"Invalid planner.sample_pools.{name} entry")
            value = _resolve_asset_paths(dict(item), config_dir)
            if name == "references" and not {"speaker_id", "reference_audio", "reference_transcript"} <= value.keys():
                raise ValueError("Reference pool entries require speaker_id, reference_audio and reference_transcript")
            if name == "noises" and not {"noise_id", "noise_path"} <= value.keys():
                raise ValueError("Noise pool entries require noise_id and noise_path")
            if name == "rirs" and not {"rir_id", "rir_path"} <= value.keys():
                raise ValueError("RIR pool entries require rir_id and rir_path")
            pool.append(value)
        pools[name] = pool
    return pools


class _BalancedAssets:
    """Balance assets within each profile; break ties by speaker collisions."""

    def __init__(self, pool, id_field, rng):
        self.pool = pool
        self.id_field = id_field
        self.rng = rng
        self.by_profile = defaultdict(Counter)
        self.by_speaker = defaultdict(Counter)
        self.total = Counter()

    def select(self, profile_id, speaker):
        profile_counts = self.by_profile[profile_id]
        speaker_counts = self.by_speaker[speaker]

        def score(asset):
            key = asset[self.id_field]
            return profile_counts[key], speaker_counts[key], self.total[key], self.rng.random()

        asset = min(self.pool, key=score)
        key = asset[self.id_field]
        profile_counts[key] += 1
        speaker_counts[key] += 1
        self.total[key] += 1
        return asset


def _balanced_assignments(count, profile_ids, profiles, pools, rng):
    # Each speaker gets a contiguous slice of ONE continuous profile cycle.
    # Both each slice and the whole prefix thus have floor/ceil profile counts.
    cycle = list(profile_ids)
    rng.shuffle(cycle)
    references = defaultdict(list)
    for ref in pools["references"]:
        references[ref["speaker_id"]].append(ref)
    if not references:
        references["default"].append({})  # preserve sample_defaults
    speakers = list(references)
    rng.shuffle(speakers)
    base, extra = divmod(count, len(speakers))
    noises = _BalancedAssets(pools["noises"], "noise_id", rng)
    rirs = _BalancedAssets(pools["rirs"], "rir_id", rng)
    assignments = []
    for rank, speaker in enumerate(speakers):
        refs = references[speaker]
        rng.shuffle(refs)
        quota = base + (rank < extra)
        selected_refs = [refs[i % len(refs)] for i in range(quota)]
        rng.shuffle(selected_refs)
        for ref in selected_refs:
            profile_id = cycle[len(assignments) % len(cycle)]
            profile = profiles[profile_id]
            assets = dict(ref)
            if pools["noises"] and _needs_noise(profile):
                assets.update(noises.select(profile_id, speaker))
            if pools["rirs"] and profile.rir_id is None and (
                profile.rt60_sec is not None or profile.rt60_sec_range is not None
            ):
                assets.update(rirs.select(profile_id, speaker))
            assignments.append((profile_id, assets))
    rng.shuffle(assignments)  # decouple speaker blocks from utterance order
    return assignments


def _balance_report(specs, profile_ids, profiles, noises):
    by_profile = Counter()
    by_speaker = Counter()
    speaker_x_profile = defaultdict(Counter)
    profile_x_noise = defaultdict(Counter)
    for spec in specs:
        profile = spec.condition_profile_id
        by_profile[profile] += 1
        by_speaker[spec.speaker_id] += 1
        speaker_x_profile[spec.speaker_id][profile] += 1
        profile_x_noise[profile][spec.noise_id or ("<unlabeled>" if spec.noise_path else "none")] += 1
    noise_ids = {noise["noise_id"] for noise in noises}

    def balanced(row, keys):
        counts = [row[key] for key in keys]
        return max(counts) - min(counts) <= 1 and set(row) <= set(keys)

    return {
        "total_samples": len(specs), "by_profile": dict(by_profile), "by_speaker": dict(by_speaker),
        "speaker_x_profile": {key: dict(row) for key, row in speaker_x_profile.items()},
        "profile_x_noise": {key: dict(row) for key, row in profile_x_noise.items()},
        "crossing_checks": {
            "all_multi_sample_speakers_crossed": all(
                balanced(row, profile_ids) for row in speaker_x_profile.values()
            ),
            "all_multi_sample_noisy_profiles_use_multiple_noises": all(
                balanced(row, noise_ids)
                for profile, row in profile_x_noise.items()
                if _needs_noise(profiles[profile]) and noise_ids
            ),
        },
    }


def _sample_range(rng: random.Random, fixed: float | None, bounds: tuple[float, float] | None, field: str) -> float:
    if fixed is not None and bounds is not None:
        raise ValueError(f"{field} cannot define both fixed value and range")
    if fixed is not None:
        return fixed
    assert bounds is not None
    low, high = bounds
    if not math.isfinite(low) or not math.isfinite(high) or low > high:
        raise ValueError(f"invalid_{field}_range")
    return round(rng.uniform(low, high), 3)


def _call_chat_api(request: dict, planner: dict, config_dir: Path, timeout: float) -> str:
    base_url = planner.get("base_url")
    key_file = planner.get("api_key_file")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("API planner base_url is required")
    if not isinstance(key_file, str) or not key_file.strip():
        raise ValueError("API planner api_key_file is required")
    key_path = (config_dir / Path(key_file).expanduser()).resolve()
    try:
        api_key = key_path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise ValueError(f"API planner key file is unreadable: {key_path}") from error
    if not api_key:
        raise ValueError("API planner key file is empty")
    payload = {
        "model": planner["model"], "messages": request["messages"],
        "temperature": float(planner.get("temperature", 0.0)),
        "max_tokens": int(planner.get("max_tokens", 512)),
    }
    endpoint = base_url.rstrip("/") + "/chat/completions"
    http_request = urllib.request.Request(
        endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(http_request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise ValueError(f"Planner API returned HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise ValueError(f"Planner API request failed: {type(error).__name__}") from error
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Planner API response has no assistant content") from error
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Planner API assistant content is empty")
    return content.strip()


def freeze_config(policy: DatasetPolicy, plan: BatchPlan, profiles: dict, backends: dict) -> dict:
    batch = to_dict(plan)
    samples = batch.pop("sample_specs")
    return {
        "policy": to_dict(policy), "batch_plan": batch, "samples": samples,
        "condition_profiles": [to_dict(profile) for profile in profiles.values()],
        "tts_backend": backends["tts"], "asr_backend": backends["asr"],
    }
