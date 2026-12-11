"""Validate a static batch and prepare its inputs before loading a TTS model."""

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import re
import wave

from .audio import compute_pcm_float32_sha256, file_hash, read_wav
from .errors import SplitLeakageError
from .split_registry import GlobalSplitRegistry, canonicalize_path, text_digest
from .models import BatchPlan, ConditionProfile, DatasetPolicy, SampleSpec, StageReport, TextArtifact, content_hash
from .text import TextEditor, TextVerifier, normalize_text


@dataclass(frozen=True)
class PreparedSample:
    sample: SampleSpec
    report: StageReport
    text: TextArtifact | None = None
    identities: dict[str, list[str]] = field(default_factory=dict)


def _validate_id(value: str, field: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}", value):
        raise ValueError(f"invalid_{field}: {value!r}")


def _register_split(groups: dict[str, str], value: str | None, split: str, field: str) -> None:
    if value and groups.setdefault(value, split) != split:
        raise ValueError(f"{field}_split_conflict: {value}")


def prepare_batch(
    policy: DatasetPolicy,
    plan: BatchPlan,
    profiles: dict[str, ConditionProfile] | None,
    backend_id: str,
    backend_revision: str,
    split_registry: GlobalSplitRegistry | None = None,
) -> tuple[PreparedSample, ...]:
    policy.validate()
    _validate_id(plan.batch_id, "batch_id")
    if plan.policy_version != policy.policy_version:
        raise ValueError("plan_policy_version_mismatch")
    if not plan.sample_specs:
        raise ValueError("empty_batch")
    if len(set(plan.condition_profile_ids)) != len(plan.condition_profile_ids):
        raise ValueError("duplicate_condition_profile_in_plan")
    if profiles is not None:
        missing = set(plan.condition_profile_ids) - profiles.keys()
        if missing:
            raise ValueError(f"unknown_condition_profiles: {', '.join(sorted(missing))}")

    variants: set[str] = set()
    family_splits: dict[str, str] = {}
    source_splits: dict[str, str] = {}
    speaker_splits: dict[str, str] = {}
    local_owners = {}
    asset_cache: dict[Path, str] = {}
    prepared = []
    for sample in plan.sample_specs:
        _validate_sample_ids(sample)
        if sample.variant_id in variants:
            raise ValueError(f"duplicate_sample_variant_id: {sample.variant_id}")
        variants.add(sample.variant_id)
        if sample.batch_id != plan.batch_id:
            raise ValueError(f"sample_batch_id_mismatch: {sample.variant_id}")
        if sample.condition_profile_id not in plan.condition_profile_ids:
            raise ValueError(f"condition_profile_not_in_plan: {sample.condition_profile_id}")
        _register_split(family_splits, sample.text_family_id, sample.split, "text_family")
        _register_split(source_splits, sample.source_id, sample.split, "source")
        if sample.reference_audio or sample.speaker_id != "default":
            _register_split(speaker_splits, sample.speaker_id, sample.split, "speaker")
        profile = profiles[sample.condition_profile_id] if profiles is not None else None
        item = prepare_sample(policy, sample, profile, backend_id, backend_revision, asset_cache, split_registry)
        prepared.append(item)
        for kind, key in GlobalSplitRegistry.identity_pairs(item.identities):
            if local_owners.setdefault((kind, key), sample.split) != sample.split:
                raise SplitLeakageError(f"{kind}_split_conflict: {key}")
    return tuple(prepared)


def _validate_sample_ids(sample: SampleSpec) -> None:
    _validate_id(sample.sample_id, "sample_id")
    _validate_id(sample.variant_id, "sample_variant_id")
    _validate_id(sample.text_family_id, "text_family_id")
    _validate_id(sample.condition_profile_id, "condition_profile_id")
    if sample.split not in {"train", "dev", "validation", "val", "test"}:
        raise ValueError(f"invalid_split: {sample.split!r}")


def _resolve_profile(sample: SampleSpec, profile: ConditionProfile | None, failures: list[str]) -> SampleSpec:
    if profile is None:
        return sample
    inherited = {}
    for field, planned in (
        ("snr_db", profile.target_snr_db), ("rir_id", profile.rir_id), ("rt60_sec", profile.rt60_sec),
    ):
        supplied = getattr(sample, field)
        if planned is not None and supplied is not None and planned != supplied:
            failures.append(f"condition_{field}_conflict")
        if planned is not None and supplied is None:
            inherited[field] = planned
    if profile.target_snr_db_range is not None:
        low, high = profile.target_snr_db_range
        if sample.snr_db is None:
            failures.append("condition_snr_db_required")
        elif not low <= sample.snr_db <= high:
            failures.append("condition_snr_db_out_of_range")
    if profile.rt60_sec_range is not None:
        low, high = profile.rt60_sec_range
        if sample.rt60_sec is None:
            failures.append("condition_rt60_sec_required")
        elif not low <= sample.rt60_sec <= high:
            failures.append("condition_rt60_sec_out_of_range")
    if profile.noise_class != "clean" or profile.overlap_speech:
        if not sample.noise_path:
            failures.append("condition_noise_asset_required")
    elif sample.noise_path or sample.noise_id:
        failures.append("condition_clean_noise_conflict")
    if profile.speaking_rate_range is not None:
        lower, upper = profile.speaking_rate_range
        if sample.speaking_rate is None or not lower <= sample.speaking_rate <= upper:
            failures.append("condition_speaking_rate_out_of_range")
    target = sample.target_phenomenon
    if target is not None and profile.required_phenomenon:
        if target.phenomenon_type != profile.required_phenomenon or not target.critical_spans:
            failures.append("condition_phenomenon_type_mismatch")
    elif profile.entity_type is not None:
        if sample.semantic_spec is None or sample.semantic_spec.entity_type != profile.entity_type:
            failures.append("condition_entity_type_mismatch")
    elif profile.required_phenomenon:
        failures.append("condition_phenomenon_type_mismatch")
    return replace(sample, **inherited)


def prepare_sample(
    policy: DatasetPolicy,
    sample: SampleSpec,
    profile: ConditionProfile | None,
    backend_id: str,
    backend_revision: str,
    asset_cache: dict[Path, str] | None = None,
    split_registry: GlobalSplitRegistry | None = None,
) -> PreparedSample:
    _validate_sample_ids(sample)
    cache = asset_cache if asset_cache is not None else {}
    failures: list[str] = []
    sample = _resolve_profile(sample, profile, failures)
    # Preflight capability matrix: ASR scoring currently supports English only.
    if sample.language.split("-", 1)[0].casefold() != "en":
        failures.append("unsupported_language_capability")
    if (sample.language, sample.domain) != (policy.language, policy.domain):
        failures.append("sample_language_or_domain_mismatch")
    if backend_id == "dots-tts" or sample.tts_backend_id != "mock-tts":
        if (sample.tts_backend_id, sample.tts_backend_revision) != (backend_id, backend_revision):
            failures.append("tts_backend_mismatch")
    if backend_id == "dots-tts" and sample.speaking_rate is not None:
        failures.append("dots_tts_speaking_rate_unsupported")
    low, high = sample.target_duration_range_sec
    policy_low, policy_high = policy.target_duration_range_sec
    if not policy_low <= low <= high <= policy_high:
        failures.append("sample_duration_range_invalid")
    if sample.speaking_rate is not None and not 0 < sample.speaking_rate < math.inf:
        failures.append("speaking_rate_invalid")
    if sample.rt60_sec is not None and not 0 < sample.rt60_sec < math.inf:
        failures.append("rt60_invalid")
    if sample.snr_db is not None and not math.isfinite(sample.snr_db):
        failures.append("snr_invalid")
    if bool(sample.noise_path) != (sample.snr_db is not None) or (sample.noise_id and not sample.noise_path):
        failures.append("noise_path_and_snr_required_together")
    if sample.rir_id and not sample.rir_path:
        failures.append("rir_asset_required")
    if type(sample.rir_keep_tail) is not bool or (sample.rir_keep_tail and not sample.rir_path):
        failures.append("rir_keep_tail_requires_rir_path")
    if sample.reference_transcript is not None and (not sample.reference_transcript.strip() or not sample.reference_audio):
        failures.append("reference_transcript_invalid")
    asset_hashes = {}
    for field in ("reference_audio", "noise_path", "rir_path"):
        value = getattr(sample, field)
        if value is None:
            continue
        path = Path(value).expanduser().resolve()
        try:
            if path not in cache:
                if not path.is_file():
                    raise FileNotFoundError(path)
                signal = read_wav(str(path))
                if not any(signal.samples):
                    raise ValueError("empty or silent audio")
                cache[path] = file_hash(str(path))
            if split_registry is not None and field in ("noise_path", "rir_path"):
                asset_ids = {"canonical_path": [str(path)]}
                try:
                    asset_ids["pcm_float32_sha256"] = [compute_pcm_float32_sha256(path)]
                except ValueError as exc:
                    if split_registry.has_protected_pcm_holdouts():
                        raise SplitLeakageError(f"Cannot verify {field} against protected PCM holdouts: {path}") from exc
                hits = split_registry.check_identities(asset_ids, "augmentation")
                protected = [hit for hit in hits if hit.existing_split in
                             {"dev", "test", "val", "validation", "audit", "diag"}]
                if protected:
                    raise SplitLeakageError(protected)
            asset_hashes[field] = cache[path]
            sample = replace(sample, **{field: str(path)})
        except SplitLeakageError:
            raise
        except (OSError, ValueError, EOFError, wave.Error):
            failures.append(f"{field}_unreadable")

    text, text_report = None, None
    if not failures:
        try:
            text = TextEditor().edit(sample)
        except ValueError as error:
            failures.append(str(error))
        if text is not None:
            text_report = TextVerifier().verify(text, sample, policy)
            failures.extend(text_report.failure_codes)
    input_hashes = (content_hash(sample), *asset_hashes.values())
    report = StageReport(
        stage="preflight",
        status="rejected" if failures else "accepted",
        metrics={"asset_hashes": asset_hashes, **(text_report.metrics if text_report else {})},
        warnings=text_report.warnings if text_report else (),
        failure_codes=tuple(failures),
        input_hashes=input_hashes,
        module_id="preflight",
    )
    identities = {
        "sample_id": [sample.sample_id],
        "source_family_id": [sample.text_family_id],
        "source_recording_id": [sample.source_id] if sample.source_id else [],
        "speaker_id": [sample.speaker_id],
        "norm_text_hash": [text_digest(text.training_transcript if text else sample.training_transcript)],
    }
    if sample.reference_audio:
        identities["canonical_path"] = [canonicalize_path(sample.reference_audio)]
        if "reference_audio" in asset_hashes:
            identities["reference_audio_hash"] = [asset_hashes["reference_audio"]]
            identities["pcm_float32_sha256"] = [compute_pcm_float32_sha256(Path(sample.reference_audio), require_16k=False)]
    if split_registry is not None:
        conflicts = split_registry.check_identities(identities, sample.split)
        if conflicts:
            raise SplitLeakageError(conflicts)
    return PreparedSample(sample, report, text, identities)
