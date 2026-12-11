"""Text editing and semantic validation stages."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

from .amounts import USD, render_usd
from .models import (
    CriticalSpanSpec, DatasetPolicy, SampleSpec, SemanticSpec, StageReport, TargetPhenomenonSpec,
    TextArtifact, content_hash,
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def _words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def _amount_errors(artifact: TextArtifact, language: str) -> list[str]:
    semantic = artifact.semantic_spec
    assert semantic is not None
    if semantic.entity_type != "amount" or language.split("-")[0].lower() != "en":
        return ["semantic_type_or_language_unsupported"]
    try:
        amount, _, spoken = render_usd(semantic)
    except ValueError as error:
        return [str(error)]
    forms = [*semantic.accepted_spoken_forms, semantic.target_reading, semantic.critical_span]
    if any(form is not None and _words(form) != spoken for form in forms):
        return ["amount_reading_spec_mismatch"]

    label = unicodedata.normalize("NFKC", artifact.training_transcript)
    matches = list(USD.finditer(label))
    if len(matches) != 1 or label.count("$") != 1:
        return ["amount_label_missing_or_ambiguous"]
    match = matches[0]
    if match.start() and label[match.start() - 1] in "-−":
        return ["amount_label_mismatch"]
    dollars = match["amount"].replace(",", "")
    if Decimal(f"{dollars}.{match['cents'] or '00'}") != amount:
        return ["amount_label_mismatch"]
    expected = _words(label[:match.start()] + " " + spoken + " " + label[match.end():])
    if _words(artifact.tts_input) != expected:
        return ["amount_tts_input_mismatch"]
    return []


def _phrase(text: str) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)" + re.escape(text) + r"(?!\w)", re.IGNORECASE)


_USD_EXPRESSION = re.compile(r"\$\d+(?:,\d+)*(?:\.\d+)?")
_SCALE_SUFFIX = re.compile(r"\s*(?:thousand|million|billion|trillion)\b", re.IGNORECASE)
_VALUE_SYMBOLS = "$€£¥%"


def _spoken_usd(match: re.Match[str]) -> str:
    value = match["amount"].replace(",", "") + "." + (match["cents"] or "00")
    return render_usd(SemanticSpec("amount", {"currency": "USD", "amount": value}))[2]


def _label_usd_errors(label: str, spoken: str) -> list[str]:
    # Consume one spoken occurrence per supported, unscaled label amount.
    cursor = 0
    for expr in _USD_EXPRESSION.finditer(label):
        match = USD.fullmatch(expr.group())
        if not match or _SCALE_SUFFIX.match(label, expr.end()):
            continue
        try:
            reading = _spoken_usd(match)
        except ValueError as error:
            return [str(error)]
        found = _phrase(reading).search(spoken, cursor)
        if not found:
            return ["amount_tts_input_mismatch"]
        cursor = found.end()
    return []


def _whole_span(part: str, match: re.Match[str]) -> bool:
    start, end = match.span()
    if (start and part[start - 1] in _VALUE_SYMBOLS) or (end < len(part) and part[end] in _VALUE_SYMBOLS):
        return False
    return not any(expr.start() < start < expr.end() or expr.start() < end < expr.end() for expr in _USD_EXPRESSION.finditer(part))


def _target_errors(artifact: TextArtifact, target: TargetPhenomenonSpec) -> list[str]:
    errors = []
    numeric_symbol = re.compile(r"[0-9$€£¥%:]")
    numeric = target.phenomenon_type in {"amount_currency", "number_date_time"} or any(
        re.search(r"amount|currency|number|numeric|percent|date|time", span.category, re.IGNORECASE)
        or numeric_symbol.search(span.canonical_written)
        for span in target.critical_spans
    )
    if numeric and numeric_symbol.search(artifact.tts_input):
        errors.append("unexpanded_numeric_symbol")

    spoken = _words(artifact.tts_input)
    # Keep replacements separate so a later span cannot match an earlier reading.
    parts = [unicodedata.normalize("NFKC", artifact.training_transcript).casefold()]
    replacements = []
    for span in target.critical_spans:
        if USD.search(span.canonical_written):
            try:
                rendered, count = USD.subn(_spoken_usd, span.canonical_written)
            except ValueError as error:
                errors.append(str(error))
            else:
                if count and any(_words(form) != _words(rendered) for form in span.accepted_spoken_forms):
                    errors.append("amount_reading_spec_mismatch")
        forms = sorted(span.accepted_spoken_forms, key=len, reverse=True)
        reading = next((form for form in forms if (
            (norm := _words(form)) and f" {norm} " in f" {spoken} "
        ) or _phrase(form).search(artifact.tts_input)), None)
        if reading is None:
            errors.append("critical_span_spoken_missing")
            continue

        for normalized in (False, True):
            needle = unicodedata.normalize("NFKC", span.canonical_written).casefold()
            if normalized:
                # Match punctuation-insensitively without losing original value-symbol boundaries.
                tokens = _words(needle).split()
                if not tokens or any(c in _VALUE_SYMBOLS for c in needle):
                    continue
                pattern = re.compile(r"(?<!\w)" + r"[\W_]+".join(map(re.escape, tokens)) + r"(?!\w)")
            else:
                pattern = _phrase(needle)
            for i, part in enumerate(parts):
                match = next((m for m in pattern.finditer(part) if _whole_span(part, m)
                              and not (normalized and any(c in _VALUE_SYMBOLS for c in m.group()))), None)
                if match:
                    parts[i:i + 1] = [part[:match.start()], part[match.end():]]
                    replacements.insert(i, reading)
                    break
            else:
                continue
            break
        else:
            errors.append("critical_span_written_missing")

    expected = " ".join(fragment for pair in zip(parts, [*replacements, ""]) for fragment in pair)
    if not errors and _words(expected) != spoken:
        errors.append("target_text_label_mismatch")
    return errors


class TextEditor:
    module_id = "text-editor"
    module_version = "v2"

    def edit(self, sample: SampleSpec) -> TextArtifact:
        tts_input, label = sample.tts_input.strip(), sample.training_transcript.strip()
        operation = "use_input_text"
        semantic = sample.semantic_spec
        if semantic and semantic.sentence_template is not None:
            template = semantic.sentence_template
            if template.count("{amount}") != 1 or re.search(r"[{}]", template.replace("{amount}", "")):
                raise ValueError("invalid_amount_template")
            _, written_amount, spoken_amount = render_usd(semantic)
            rendered_label = template.replace("{amount}", written_amount).strip()
            rendered_tts = template.replace("{amount}", spoken_amount).strip()
            if (label and label != rendered_label) or (tts_input and _words(tts_input) != _words(rendered_tts)):
                raise ValueError("amount_template_text_mismatch")
            tts_input, label = rendered_tts, rendered_label
            operation = "render_amount_template"
        target = sample.target_phenomenon
        spans = target.critical_spans if target else ()
        phenomenon_type = target.phenomenon_type if target else "plain_utterance"
        if target is None and semantic and semantic.entity_type == "amount":
            try:
                _, written, spoken = render_usd(semantic)
            except ValueError:
                # Non-template legacy errors are reported by the verifier.
                pass
            else:
                label_amount = USD.search(unicodedata.normalize("NFKC", label))
                spans = (CriticalSpanSpec(
                    span_id="amount", category="amount_currency",
                    canonical_written=label_amount.group() if label_amount else written,
                    accepted_spoken_forms=(spoken,), semantic_value=dict(semantic.value),
                ),)
                phenomenon_type = "amount_currency"
        return TextArtifact(
            sample_id=sample.sample_id,
            variant_id=sample.variant_id,
            original_text=sample.training_transcript,
            tts_input=tts_input,
            training_transcript=label,
            normalized_tts_input=normalize_text(tts_input),
            semantic_spec=semantic,
            phenomenon_type=phenomenon_type,
            critical_spans=spans,
            critical_span=spans[0].accepted_spoken_forms[0] if spans else None,
            edit_operations=({"operation": operation, "source": "SampleSpec"},),
            input_hash=content_hash({"sample": sample, "tts_input": tts_input, "training_transcript": label}),
            module_id=self.module_id,
            module_version=self.module_version,
        )


class TextVerifier:
    module_id = "text-verifier"
    module_version = "v2"

    def verify(self, artifact: TextArtifact, sample: SampleSpec, policy: DatasetPolicy) -> StageReport:
        failures: list[str] = []
        warnings: list[str] = []
        if not _words(artifact.tts_input):
            failures.append("empty_tts_input")
        if not _words(artifact.training_transcript):
            failures.append("empty_training_transcript")
        if any(unicodedata.category(character) == "Cc" and character not in "\t\r\n"
               for text in (artifact.tts_input, artifact.training_transcript) for character in text):
            failures.append("invalid_text_character")
        if len(artifact.tts_input) > 4000:
            failures.append("text_too_long")
        words = _words(artifact.tts_input).split()
        cjk_count = sum("\u3040" <= char <= "\u30ff" or "\u3400" <= char <= "\u9fff"
                        for char in artifact.tts_input)
        estimated_duration = max(0.08, max(len(words) * 0.26, cjk_count * 0.20))
        estimated_duration /= sample.speaking_rate or 1.0
        low, high = sample.target_duration_range_sec or policy.target_duration_range_sec
        if estimated_duration < low * 0.45 or estimated_duration > high * 1.8:
            failures.append("estimated_duration_out_of_range")
        failures.extend(_label_usd_errors(unicodedata.normalize("NFKC", artifact.training_transcript),
                                          _words(artifact.tts_input)))
        if sample.target_phenomenon is not None:
            failures.extend(_target_errors(artifact, sample.target_phenomenon))
        if artifact.semantic_spec:
            failures.extend(_amount_errors(artifact, sample.language))
        elif sample.target_phenomenon is None and normalize_text(unicodedata.normalize("NFKC", artifact.tts_input)) != normalize_text(
            unicodedata.normalize("NFKC", artifact.training_transcript)
        ):
            failures.append("plain_text_label_mismatch")
        return StageReport(
            stage="text",
            status="accepted" if not failures else "rejected",
            metrics={"estimated_duration_sec": estimated_duration, "character_count": len(artifact.tts_input), "word_count": len(words)},
            warnings=tuple(warnings),
            failure_codes=tuple(failures),
            input_hashes=(artifact.input_hash,),
            module_id=self.module_id,
            module_version=self.module_version,
        )
