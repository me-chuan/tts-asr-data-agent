"""Versioned records passed between pipeline stages.

The records intentionally use dataclasses and JSON-compatible values. A real
backend can therefore be added without changing the workflow contract.
"""

from __future__ import annotations

from dataclasses import InitVar, asdict, dataclass, field, is_dataclass
import hashlib
import json
import math
import re
from typing import Any

from .asr_normalizer import OPEN_ASR_NORMALIZER_VERSION, normalize_for_asr_scoring


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _json_value(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(_json_value(value), ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


PHENOMENON_TYPES = (
    "plain_utterance", "amount_currency", "number_date_time", "acronym_spelling",
    "domain_term_oov", "minimal_pair_confusion", "function_word_deletion",
    "disfluency_spoken",
)


def filler_preserving_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def canonical_span_text(text: str, language: str) -> str:
    if language.split("-", 1)[0].lower() == "en":
        return normalize_for_asr_scoring(text, language)
    return " ".join(text.lower().split())


@dataclass(frozen=True)
class CriticalSpanSpec:
    span_id: str
    category: str
    canonical_written: str
    accepted_spoken_forms: tuple[str, ...]
    confusable_alternatives: tuple[str, ...] = ()
    semantic_value: dict[str, Any] = field(default_factory=dict)
    language: InitVar[str] = "en"

    def __post_init__(self, language: str) -> None:
        for name in ("span_id", "category", "canonical_written"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonblank string")
        for name in ("accepted_spoken_forms", "confusable_alternatives"):
            forms = getattr(self, name)
            if not isinstance(forms, (tuple, list)) or any(
                not isinstance(form, str) or not form.strip() for form in forms
            ):
                raise ValueError(f"{name} must contain nonblank strings")
            object.__setattr__(self, name, tuple(forms))
        if not self.accepted_spoken_forms:
            raise ValueError("accepted_spoken_forms must not be empty")
        if self.confusable_alternatives:
            def canonical(form: str) -> str:
                # ASR scoring removes fillers; two distinct fillers are not aliases.
                return canonical_span_text(form, language) or " ".join(filler_preserving_tokens(form))

            accepted = {canonical(f) for f in self.accepted_spoken_forms}
            if any(canonical(f) in accepted for f in self.confusable_alternatives):
                raise ValueError("confusable_alternative duplicates accepted_spoken_form")


@dataclass(frozen=True)
class TargetPhenomenonSpec:
    phenomenon_type: str
    critical_spans: tuple[CriticalSpanSpec, ...] = ()
    normalizer_version: str = "openasr-en-v1"

    def __post_init__(self) -> None:
        if self.phenomenon_type not in PHENOMENON_TYPES:
            raise ValueError(f"unknown phenomenon_type: {self.phenomenon_type}")
        ids = [span.span_id.strip() for span in self.critical_spans]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate span_id")
        object.__setattr__(self, "critical_spans", tuple(self.critical_spans))


@dataclass(frozen=True)
class ConditionProfile:
    profile_id: str
    error_signature: str
    noise_class: str = "clean"
    target_snr_db: float | None = None
    target_snr_db_range: tuple[float, float] | None = None
    overlap_speech: bool = False
    rir_id: str | None = None
    rt60_sec: float | None = None
    rt60_sec_range: tuple[float, float] | None = None
    speaker_group: str | None = None
    speaking_rate_range: tuple[float, float] | None = None
    entity_type: str | None = None
    source_diagnostic_snapshot: str | None = None
    tagger_version: str = "manual-v1"
    tagger_threshold: float | None = None
    phenomenon_type: str | None = None
    target_terms: tuple[str, ...] = ()
    minimal_pairs: tuple[tuple[str, str], ...] = ()

    @property
    def required_phenomenon(self) -> str | None:
        if self.phenomenon_type not in (None, "plain_utterance"):
            return self.phenomenon_type
        return "amount_currency" if self.entity_type == "amount" else self.entity_type


@dataclass(frozen=True)
class SemanticSpec:
    entity_type: str
    value: dict[str, str]
    accepted_spoken_forms: tuple[str, ...] = ()
    critical_span: str | None = None
    target_reading: str | None = None
    schema_version: str = "semantic-v1"
    sentence_template: str | None = None


@dataclass(frozen=True)
class DatasetPolicy:
    language: str
    domain: str
    output_root: str
    target_sample_count: int = 1
    sample_rate: int = 16000
    target_duration_range_sec: tuple[float, float] = (0.2, 30.0)
    min_rms: float = 0.005
    max_clipping_ratio: float = 0.001
    max_silence_ratio: float = 0.98
    expected_snr_tolerance_db: float = 1.0
    max_attempts_per_stage: dict[str, int] = field(
        default_factory=lambda: {"text": 1, "tts": 2, "clean_audio": 1, "augment": 2, "final_asr": 1}
    )
    target_asr_id: str = "target-asr-unknown"
    target_asr_revision: str = "unknown"
    verifier_asr_id: str = "mock-asr"
    verifier_asr_revision: str = "v1"
    clean_asr_min_word_accuracy: float = 0.95
    augmented_asr_min_word_accuracy: float = 0.80
    acceptance_policy_version: str = "acceptance-v2-thresholds"
    transcript_equivalence_version: str = OPEN_ASR_NORMALIZER_VERSION
    random_seed: int = 0
    policy_version: str = "policy-v1"
    max_infra_attempts: int = 2

    dataset_id: str = "default"

    approved_verifier_digests: tuple[str, ...] = ()
    gate_mode: str = "legacy_v3"
    min_words_per_sec: float = 0.8
    max_words_per_sec: float = 6.0
    min_critical_span_snr_db: float = 3.0
    asymmetric_routine_min_accuracy: float = 0.90
    target_acoustic_clusters: tuple[int, ...] = ()
    approved_aligner_digests: tuple[str, ...] = ()
    approved_tagger_digests: tuple[str, ...] = ()
    approved_editor_digests: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self._validate_counts()
        if self.gate_mode not in ("legacy_v3", "asymmetric_v4"):
            raise ValueError("unknown gate_mode")
        for name in ("min_words_per_sec", "max_words_per_sec", "min_critical_span_snr_db",
                     "asymmetric_routine_min_accuracy"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 < self.min_words_per_sec <= self.max_words_per_sec:
            raise ValueError("word-rate bounds must be positive and ordered")
        if not 0 <= self.asymmetric_routine_min_accuracy <= 1:
            raise ValueError("asymmetric_routine_min_accuracy must be between zero and one")
        clusters = self.target_acoustic_clusters
        if not isinstance(clusters, (tuple, list)) or any(type(c) is not int or c < 0 for c in clusters):
            raise ValueError("target_acoustic_clusters must contain nonnegative integer IDs")
        if len(set(clusters)) != len(clusters):
            raise ValueError("duplicate target acoustic cluster ID")
        object.__setattr__(self, "target_acoustic_clusters", tuple(clusters))
        for name in ("approved_verifier_digests", "approved_aligner_digests", "approved_tagger_digests", "approved_editor_digests"):
            digests = getattr(self, name)
            if not isinstance(digests, (tuple, list)) or any(
                not isinstance(item, str) or not item.strip() for item in digests
            ):
                raise ValueError(f"{name} must be a list or tuple of nonblank strings")
            object.__setattr__(self, name, tuple(digests))

    def _validate_counts(self) -> None:
        def positive_integer(v: Any) -> bool:
            return isinstance(v, int) and not isinstance(v, bool) and v >= 1

        for name in ("max_infra_attempts", "target_sample_count", "sample_rate"):
            if not positive_integer(getattr(self, name)):
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.max_attempts_per_stage, dict) or not all(
            positive_integer(v) for v in self.max_attempts_per_stage.values()
        ):
            raise ValueError("stage attempt limits must be positive integers")

    def validate(self) -> None:
        self._validate_counts()
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ValueError("dataset_id is required")
        if not self.language or not self.domain:
            raise ValueError("language and domain are required")
        low, high = self.target_duration_range_sec
        if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
            raise ValueError("target_duration_range_sec is invalid")
        for field_name, value in (
            ("clean_asr_min_word_accuracy", self.clean_asr_min_word_accuracy),
            ("augmented_asr_min_word_accuracy", self.augmented_asr_min_word_accuracy),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be between zero and one")


@dataclass(frozen=True)
class SampleSpec:
    sample_id: str
    batch_id: str
    language: str
    domain: str
    text_family_id: str
    condition_profile_id: str
    training_transcript: str
    tts_input: str
    semantic_spec: SemanticSpec | None = None
    speaker_id: str = "default"
    reference_audio: str | None = None
    split: str = "train"
    tts_backend_id: str = "mock-tts"
    tts_backend_revision: str = "v1"
    target_duration_range_sec: tuple[float, float] = (0.2, 30.0)
    speaking_rate: float | None = None
    noise_id: str | None = None
    noise_path: str | None = None
    snr_db: float | None = None
    rir_id: str | None = None
    rir_path: str | None = None
    rt60_sec: float | None = None
    augmentation_seed: int = 0
    sample_variant_id: str | None = None
    reference_transcript: str | None = None
    source_id: str | None = None
    rir_keep_tail: bool = False
    target_phenomenon: TargetPhenomenonSpec | None = None

    @property
    def variant_id(self) -> str:
        return self.sample_variant_id or self.sample_id


@dataclass(frozen=True)
class BatchPlan:
    batch_id: str
    policy_version: str
    condition_profile_ids: tuple[str, ...]
    sample_specs: tuple[SampleSpec, ...]
    planner_id: str = "deterministic-v1"
    planner_revision: str = "v1"
    diagnostic_snapshot_id: str | None = None
    prompt_hash: str | None = None
    rationale: str = ""
    scenario: str | None = None


@dataclass(frozen=True)
class TextArtifact:
    sample_id: str
    variant_id: str
    original_text: str
    tts_input: str
    training_transcript: str
    normalized_tts_input: str
    semantic_spec: SemanticSpec | None
    edit_operations: tuple[dict[str, Any], ...]
    input_hash: str
    module_id: str = "text-editor"
    module_version: str = "v1"
    critical_span: str | None = None
    critical_spans: tuple[CriticalSpanSpec, ...] = ()
    phenomenon_type: str = "plain_utterance"


@dataclass(frozen=True)
class AudioArtifact:
    sample_id: str
    variant_id: str
    path: str
    sample_rate: int
    duration_sec: float
    content_hash: str
    parent_artifact_hash: str
    backend_id: str
    backend_revision: str
    attempt: int
    module_id: str
    module_version: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageReport:
    stage: str
    status: str
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    failure_codes: tuple[str, ...] = ()
    input_hashes: tuple[str, ...] = ()
    module_id: str = "unknown"
    module_version: str = "v1"


@dataclass(frozen=True)
class StageAttempt:
    stage: str
    attempt: int
    status: str
    report: StageReport
    artifact_path: str | None = None
    error_kind: str | None = None


def to_dict(value: Any) -> dict[str, Any] | list[Any] | Any:
    return _json_value(value)


def write_json(path: str, value: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_json_value(value), handle, ensure_ascii=True, indent=2, sort_keys=True)
        handle.write("\n")
