"""Audio and ASR quality gates."""

from __future__ import annotations

from collections.abc import Sequence
from difflib import SequenceMatcher
import wave

from .acoustic_tagger import AcousticTagReport
from .asr_normalizer import OPEN_ASR_NORMALIZER_VERSION, normalize_for_asr_scoring
from .audio import audio_metrics, file_hash, read_wav
from .backends import ASRBackend, actual_identity
from .errors import BackendInfraError
from .models import AudioArtifact, DatasetPolicy, StageReport, TextArtifact, filler_preserving_tokens
from .text import normalize_text


def _edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_item in enumerate(left, 1):
        current = [left_index]
        for right_index, right_item in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[right_index] + 1, previous[right_index - 1] + (left_item != right_item)))
        previous = current
    return previous[-1]


class CleanAudioVerifier:
    module_id = "clean-audio-verifier"
    module_version = "v1"

    def verify(self, artifact: AudioArtifact, policy: DatasetPolicy, target_duration_range: tuple[float, float] | None = None,
               text: TextArtifact | None = None) -> StageReport:
        failures: list[str] = []
        try:
            audio = read_wav(artifact.path)
            metrics = audio_metrics(audio, policy.min_rms)
            metrics["content_hash"] = file_hash(artifact.path)
        except OSError as error:
            raise BackendInfraError(stage="clean_signal", code="storage_io_error", message=str(error)) from error
        except (wave.Error, ValueError, EOFError) as error:
            return StageReport("clean_audio", "rejected", failure_codes=(f"unreadable_audio:{type(error).__name__}",), module_id=self.module_id, module_version=self.module_version)
        low, high = target_duration_range or policy.target_duration_range_sec
        if policy.gate_mode == "asymmetric_v4" and text is not None:
            duration = metrics["duration_sec"]
            rate = len(text.tts_input.split()) / duration if duration else 0.0
            metrics["words_per_sec"] = rate
            if not policy.min_words_per_sec <= rate <= policy.max_words_per_sec:
                failures.append("speaking_rate_out_of_range")
        if not low <= metrics["duration_sec"] <= high:
            failures.append("duration_out_of_range")
        if metrics["rms"] < policy.min_rms:
            failures.append("near_silence")
        if metrics["clipping_ratio"] > policy.max_clipping_ratio:
            failures.append("clipping")
        if metrics["silence_ratio"] > policy.max_silence_ratio:
            failures.append("excessive_silence")
        if audio.sample_rate != policy.sample_rate:
            failures.append("sample_rate_mismatch")
        return StageReport(
            "clean_audio",
            "accepted" if not failures else "rejected",
            metrics=metrics,
            failure_codes=tuple(failures),
            input_hashes=(artifact.content_hash,),
            module_id=self.module_id,
            module_version=self.module_version,
        )


def _canonical_positions(filler: list[str], canonical: list[str], language: str) -> list[range]:
    """Project scoring tokens onto reference occurrences in spoken order."""
    expanded = [(word, i) for i, token in enumerate(filler)
                for word in normalize_for_asr_scoring(token, language).split()]
    if [word for word, _ in expanded] == canonical:
        return [range(i, i + 1) for _, i in expanded]

    # Contextual rewrites (e.g. numbers) need not equal per-token expansions.
    # Anchor each match at its first remaining occurrence, never a later block.
    positions = []
    cursor = 0
    filler_start = 0
    for k, token in enumerate(canonical):
        match = next((j for j in range(cursor, len(expanded)) if expanded[j][0] == token), None)
        if match is None:
            continue
        i = expanded[match][1]
        _reserve_rewrite(positions, k, filler_start, i, len(filler))
        positions.append(range(i, i + 1))
        cursor = match + 1
        filler_start = i + 1
    _reserve_rewrite(positions, len(canonical), filler_start, len(filler), len(filler))
    return positions


def _reserve_rewrite(positions: list[range], end: int, start: int, stop: int, filler_size: int) -> None:
    # Unmatched canonical tokens share the intervening rewritten source block.
    # If none exists, give each inserted token its own non-source position.
    for k in range(len(positions), end):
        positions.append(range(start, stop) if start < stop else range(filler_size + k, filler_size + k + 1))


def _span_evidence(text: TextArtifact, recognized: str, language: str):
    """Compare each reference occurrence only to its aligned hypothesis window."""
    hits, missing = {}, []
    alignments = {}
    filler = filler_preserving_tokens(text.tts_input)
    used_positions: set[int] = set()
    for span in text.critical_spans:
        preserve = span.category == "disfluency" or text.phenomenon_type == "disfluency_spoken"

        def tokens(value):
            return filler_preserving_tokens(value) if preserve else normalize_for_asr_scoring(value, language).split()

        if preserve not in alignments:
            ref, hyp = tokens(text.tts_input), tokens(recognized)
            ops = SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes()
            positions = ([range(i, i + 1) for i in range(len(ref))] if preserve
                         else _canonical_positions(filler, ref, language))
            alignments[preserve] = ref, hyp, ops, positions
        ref, hyp, ops, positions = alignments[preserve]
        accepted = {tuple(tokens(form)) for form in (*span.accepted_spoken_forms, span.canonical_written)} - {()}
        forms = sorted(accepted, key=len, reverse=True)
        window = next(((i, i + len(form)) for i in range(len(ref))
                       for form in forms
                       if tuple(ref[i:i + len(form)]) == form
                       and all(used_positions.isdisjoint(group) for group in positions[i:i + len(form)])), None)
        if window is not None:
            start, end = window
            for group in positions[start:end]:
                used_positions.update(group)
            aligned = []
            for tag, i, j, k, l in ops:
                if tag == "insert":
                    if start <= i < end:
                        aligned.extend(hyp[k:l])
                elif i < end and start < j:
                    if tag == "equal":
                        aligned.extend(hyp[k + max(start-i, 0):l - max(j-end, 0)])
                    else:
                        aligned.extend(hyp[k:l])
            if tuple(aligned) in accepted:
                continue
            for form in span.confusable_alternatives:
                alt = tokens(form)
                if alt and any(aligned[n:n+len(alt)] == alt for n in range(len(aligned))):
                    hits.setdefault(span.span_id, set()).add(form)
        missing.append(span.span_id)
    return {sid: sorted(forms) for sid, forms in hits.items()}, missing


class FinalASRVerifier:
    module_id = "final-asr-verifier"
    module_version = "v4"

    def __init__(self, backend: ASRBackend) -> None:
        self.backend = backend

    def verify(self, artifact: AudioArtifact, text: TextArtifact, policy: DatasetPolicy, stage: str = "final_asr",
               local_span_snr_db: dict[str, float | None] | None = None,
               acoustic_tag: AcousticTagReport | None = None,
               expected_span_ids: Sequence[str] | None = None,
               missing_or_truncated_span_ids: Sequence[str] | None = None,
               actual_aligner_adapter: str | None = None, actual_aligner_digest: str | None = None) -> StageReport:
        identity = actual_identity(self.backend, "verifier")
        recognized = self.backend.transcribe(artifact.path, language=policy.language)
        expected = normalize_text(text.training_transcript)
        actual = normalize_text(recognized)
        exact = actual == expected
        canonical_expected = normalize_for_asr_scoring(text.training_transcript, policy.language)
        canonical_actual = normalize_for_asr_scoring(recognized, policy.language)
        critical_span = text.semantic_spec.critical_span if text.semantic_spec else None
        canonical_critical_span = (
            normalize_for_asr_scoring(critical_span, policy.language)
            if critical_span
            else None
        )
        critical_span_match = (
            canonical_critical_span is None
            or f" {canonical_critical_span} " in f" {canonical_actual} "
        )
        semantic_exact = canonical_actual == canonical_expected and critical_span_match
        canonical_expected_words = canonical_expected.split()
        canonical_actual_words = canonical_actual.split()
        canonical_error_count = _edit_distance(canonical_expected_words, canonical_actual_words)
        canonical_word_error_rate = canonical_error_count / max(1, len(canonical_expected_words))
        canonical_word_accuracy = max(0.0, 1.0 - canonical_word_error_rate)
        minimum_word_accuracy = (
            policy.clean_asr_min_word_accuracy
            if stage == "clean_asr"
            else policy.augmented_asr_min_word_accuracy
        )
        expected_words = expected.split()
        actual_words = actual.split()
        expected_chars = list(expected.replace(" ", ""))
        actual_chars = list(actual.replace(" ", ""))
        word_error_rate = _edit_distance(expected_words, actual_words) / max(1, len(expected_words))
        char_error_rate = _edit_distance(expected_chars, actual_chars) / max(1, len(expected_chars))
        extra = {}
        if policy.gate_mode == "asymmetric_v4":
            hits, missing = _span_evidence(text, recognized, policy.language)
            if text.critical_spans:
                critical_span_match = not missing
            canonical_exact = canonical_actual == canonical_expected
            semantic_exact = canonical_exact and critical_span_match
            routine = critical_span_match and (canonical_exact or
                                               canonical_word_accuracy >= policy.asymmetric_routine_min_accuracy)
            extra.update(confusable_hits=hits, missing_span_ids=missing, canonical_exact=canonical_exact,
                         canonical_accuracy=canonical_word_accuracy)
            try:
                import kaldialign
            except ImportError:
                pass
            else:
                distance = kaldialign.edit_distance(canonical_expected_words, canonical_actual_words, merge_compounds=True)
                wer = distance["total"] / max(1, len(canonical_expected_words))
                extra.update(openasr_compound_wer=wer, openasr_compound_accuracy=max(0.0, 1 - wer))

            failure_codes = []
            if hits:
                failure_codes.append("confusable_alternative_detected")
            if not critical_span_match:
                failure_codes.append("critical_span_mismatch")
            if stage == "clean_asr":
                if canonical_word_accuracy < minimum_word_accuracy:
                    failure_codes.append("asr_accuracy_below_threshold")
                if failure_codes:
                    status, route = "rejected", "clean_rejected"
                elif routine:
                    status, route = "accepted", "clean_pass"
                else:
                    status, route = "review_required", "clean_suspect"
            else:
                snrs = {sid: snr for sid, snr in (local_span_snr_db or {}).items() if snr is not None}
                masked = [sid for sid, snr in snrs.items() if snr < policy.min_critical_span_snr_db]
                cluster = acoustic_tag.cluster_id if acoustic_tag else None
                extra.update(local_span_snr_db=snrs, local_span_masked_ids=masked, acoustic_cluster_id=cluster,
                             acoustic_cluster_in_target=cluster in policy.target_acoustic_clusters)
                expected_ids = (expected_span_ids if expected_span_ids is not None else
                                [span.span_id for span in text.critical_spans])
                incomplete = (set(expected_ids) - snrs.keys()) | set(missing_or_truncated_span_ids or ())
                extra.update(actual_aligner_adapter=actual_aligner_adapter, actual_aligner_digest=actual_aligner_digest,
                             actual_tagger_adapter=acoustic_tag.actual_tagger_adapter if acoustic_tag else None,
                             actual_tagger_digest=acoustic_tag.actual_tagger_digest if acoustic_tag else None)
                if hits:
                    status, route = "rejected", "rejected"
                elif local_span_snr_db is not None and incomplete:
                    failure_codes.append("local_span_coverage_incomplete")
                    extra["missing_or_truncated_span_ids"] = sorted(incomplete)
                    status, route = "review_required", "suspect"
                elif masked:
                    failure_codes.append("local_span_masked")
                    status, route = "review_required", "suspect"
                elif routine:
                    status, route = "accepted", "routine"
                else:
                    status, route = "review_required", "suspect"
            if status == "review_required" and not failure_codes:
                failure_codes.append("transcript_mismatch")
            extra["route"] = route
        else:
            failure_codes: list[str] = []
            if not critical_span_match:
                failure_codes.append("critical_span_mismatch")
            if canonical_word_accuracy < minimum_word_accuracy:
                failure_codes.append("asr_accuracy_below_threshold")
            if not semantic_exact and not failure_codes:
                failure_codes.append("transcript_mismatch")
            if semantic_exact:
                status = "accepted"
            elif failure_codes and any(code != "transcript_mismatch" for code in failure_codes):
                status = "rejected"
            else:
                status = "review_required"
        return StageReport(
            stage=stage,
            status=status,
            metrics={**extra, **identity, "reference_transcript": text.training_transcript, "auxiliary_asr_transcript": recognized, "exact_match": exact, "semantic_exact_match": semantic_exact, "equivalence_applied": semantic_exact and not exact, "transcript_equivalence_version": OPEN_ASR_NORMALIZER_VERSION, "wer": word_error_rate, "cer": char_error_rate, "raw_wer": word_error_rate, "raw_cer": char_error_rate, "normalized_reference": expected, "normalized_prediction": actual, "raw_normalized_reference": expected, "raw_normalized_prediction": actual, "canonical_reference": canonical_expected, "canonical_prediction": canonical_actual, "canonical_wer": canonical_word_error_rate, "canonical_word_accuracy": canonical_word_accuracy, "minimum_word_accuracy": minimum_word_accuracy, "accuracy_stage": stage, "critical_span": critical_span, "canonical_critical_span": canonical_critical_span, "critical_span_match": critical_span_match, "verifier_asr_id": policy.verifier_asr_id, "verifier_asr_revision": policy.verifier_asr_revision},
            failure_codes=tuple(failure_codes),
            input_hashes=(artifact.content_hash, text.input_hash),
            module_id=self.module_id,
            module_version=self.module_version,
        )
