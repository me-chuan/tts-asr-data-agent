"""Read-only replay of the ASR gates on paired evidence (no retries or publication)."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Sequence

from ._json_io import atomic_text, read_jsonl
from .acoustic_tagger import AcousticTaggerBackend
from .aligners import ForcedAlignerBackend, locate_critical_spans
from .asr_normalizer import normalize_for_asr_scoring
from .audio import measure_local_span_snr_db
from .backends import ASRBackend, MockASRBackend
from .models import AudioArtifact, CriticalSpanSpec, DatasetPolicy, SemanticSpec, TextArtifact
from .verifiers import FinalASRVerifier

_DISPOSITION = {'accepted': 'accepted_normal', 'review_required': 'review_required', 'rejected': 'quarantined'}


@dataclass(frozen=True)
class ShadowClip:
    sample_id: str
    variant_id: str
    training_transcript: str
    clean_transcript: str
    final_transcript: str | None = None  # None means this attempt stopped at clean ASR.
    clean_audio_path: Path | None = None
    final_audio_path: Path | None = None
    condition_profile_id: str = 'unknown'
    phenomenon_type: str = 'unknown'
    critical_spans: tuple[CriticalSpanSpec, ...] = ()
    critical_span: str | None = None  # historical semantic-v1 single span
    tts_input: str | None = None
    local_span_snr_db: dict[str, float] | None = None
    missing_or_truncated_span_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShadowClipComparison:
    sample_id: str
    variant_id: str
    legacy_stage: str
    shadow_stage: str
    shadow_route: str
    legacy_disposition: str
    shadow_disposition: str
    local_span_snr_db: dict[str, float]
    openasr_compound_accuracy: float | None


@dataclass(frozen=True)
class ShadowBlindCalibration:
    """Population-weighted estimates and unweighted matched listening sample; undefined denominators yield None.

    FAR: erroneous among accepted. FRR: correct and affirmatively intelligible
    among non-accepted. Delta: shadow minus legacy count of such recoverable
    items routed to review, rather than accepted or quarantined.
    """
    legacy_false_accept_rate: float | None
    shadow_false_accept_rate: float | None
    legacy_false_reject_rate: float | None
    shadow_false_reject_rate: float | None
    hard_examples_routed_to_review_delta: int
    matched_blind_items: int
    unweighted_matched_legacy_far: float | None
    unweighted_matched_shadow_far: float | None
    unweighted_matched_legacy_frr: float | None
    unweighted_matched_shadow_frr: float | None


@dataclass(frozen=True)
class ShadowComparisonReport:
    total_evaluated: int
    excluded_counts: dict[str, int]
    legacy_counts: dict[str, int]
    shadow_counts: dict[str, int]
    transition_matrix: dict[str, dict[str, int]]
    by_condition: dict[str, dict[str, dict[str, int]]]
    by_phenomenon: dict[str, dict[str, dict[str, int]]]
    changed_items: list[ShadowClipComparison]
    blind_calibration: ShadowBlindCalibration | None

    def to_dict(self):
        return asdict(self)

    def write_report(self, path: Path, *, overwrite: bool = False) -> None:
        path = Path(path)
        if path.is_symlink() and not overwrite:
            raise FileExistsError(path)
        path = path.resolve()
        if path.suffix.lower() != '.json' or 'attempts' in path.parts:
            raise ValueError('choose a JSON report path outside attempts directories')
        if not overwrite and path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / 'report'
            with atomic_text(tmp) as stream:
                json.dump(self.to_dict(), stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write('\n')
            if overwrite:
                os.replace(tmp, path)
            else:
                os.link(tmp, path)  # Atomic no-clobber publication.


def _score(clip, policy, backend=None, aligner=None, tagger=None):
    ref = clip.training_transcript
    semantic = SemanticSpec('unknown', {}, critical_span=clip.critical_span) if clip.critical_span else None
    text = TextArtifact(clip.sample_id, clip.variant_id, ref, clip.tts_input or ref, ref, ref, semantic, (), '',
                        critical_spans=clip.critical_spans, phenomenon_type=clip.phenomenon_type)
    for stage, path, transcript in [('clean_asr', clip.clean_audio_path, clip.clean_transcript),
                                    ('final_asr', clip.final_audio_path, clip.final_transcript)]:
        if transcript is None:
            if stage == 'clean_asr':
                raise ValueError('missing clean transcript')
            break
        if path is None and (backend is not None or (stage == 'final_asr' and tagger is not None)):
            raise ValueError(f'{stage} audio path required for live backend')
        artifact = AudioArtifact(clip.sample_id, clip.variant_id, str(path or ''), policy.sample_rate,
                                 0, '', '', 'replay', '', 1, 'shadow', '1')
        evidence = {}
        if stage == 'final_asr':
            evidence.update(local_span_snr_db=clip.local_span_snr_db,
                            missing_or_truncated_span_ids=clip.missing_or_truncated_span_ids)
            if aligner is not None and clip.critical_spans and clip.clean_audio_path and path:
                words = aligner.align(str(clip.clean_audio_path), text.tts_input, policy.language)
                spans = locate_critical_spans(words, clip.critical_spans, policy.language,
                                              phenomenon_type=clip.phenomenon_type)
                evidence['local_span_snr_db'] = measure_local_span_snr_db(clip.clean_audio_path, path, spans)
            if tagger is not None:
                evidence['acoustic_tag'] = tagger.tag(str(path))
        verifier = FinalASRVerifier(backend if backend is not None else MockASRBackend(transcript))
        report = verifier.verify(artifact, text, policy, stage, **evidence)
        if report.status != 'accepted':
            break
    return report


def _disposition(report):
    if report.stage == 'clean_asr' and report.status == 'accepted':
        return 'clean_passed_no_final'
    return _DISPOSITION[report.status]


def _counts():
    return dict.fromkeys((*_DISPOSITION.values(), 'clean_passed_no_final'), 0)


def _calibrate(comparisons, worksheet, answer_key, language):
    index = {(c.sample_id, c.variant_id): c for c in comparisons}
    if len(index) != len(comparisons):
        raise ValueError('ambiguous sample_id/variant_id for blind calibration')
    key = json.loads(Path(answer_key).read_text(encoding='utf-8'))
    key = key.get('items', key)
    seen = set()
    populations = {}
    scored = Counter()
    # A replay policy can split one original sampling stratum across dispositions.
    groups = defaultdict(Counter)
    contributors = defaultdict(set)
    matched = 0
    for row in read_jsonl(worksheet):
        item_id = row['audit_item_id']
        if item_id in seen or item_id not in key:
            raise ValueError('duplicate or unknown audit_item_id')
        seen.add(item_id)
        item = key[item_id]
        comparison = index.get((item['sample_id'], item['variant_id']))
        stratum = item.get('stratum')
        population = item.get('population_size')
        if populations.setdefault(stratum, population) != population:
            raise ValueError('inconsistent stratum population_size')
        dispositions = ((comparison.legacy_disposition, comparison.shadow_disposition) if comparison else
                        (_DISPOSITION.get(stratum, stratum),) * 2)
        for policy, disposition in enumerate(dispositions):
            contributors[policy, 'accepted' if disposition == 'accepted_normal' else 'nonaccepted'].add(stratum)
        hyp = row['blind_transcript']
        intelligible, recoverable = row['audio_intelligible'], row['critical_span_recoverable']
        if any(v is not None and type(v) is not bool for v in (intelligible, recoverable)):
            raise ValueError('listening judgments must be boolean or null')
        if comparison is None or (not hyp.strip() and intelligible is None):
            continue
        matched += 1
        scored[stratum] += 1
        exact = normalize_for_asr_scoring(hyp, language) == normalize_for_asr_scoring(item['training_transcript'], language)
        ok = exact and intelligible is not False and recoverable is not False
        for policy, disposition in enumerate(dispositions):
            counts = groups[policy, stratum]
            if disposition == 'accepted_normal':
                counts['accepted'] += 1
                counts['bad'] += not ok
            else:
                counts['nonaccepted'] += 1
                if ok and intelligible is True:
                    counts['good'] += 1
                    counts['review'] += disposition == 'review_required'
    if seen != key.keys():
        raise ValueError('worksheet missing sampled audit_item_ids')

    def rate(policy, num, den, weighted):
        numerator = denominator = 0
        for stratum in contributors[policy, den]:
            weight = 1
            if weighted:
                if populations[stratum] is None or not scored[stratum]:
                    return None
                weight = populations[stratum] / scored[stratum]
            counts = groups[policy, stratum]
            numerator += weight * counts[num]
            denominator += weight * counts[den]
        return numerator / denominator if denominator else None

    def rates(weighted):
        return [rate(policy, num, den, weighted) for num, den in [('bad', 'accepted'), ('good', 'nonaccepted')]
                for policy in (0, 1)]

    delta = sum(groups[1, s]['review'] - groups[0, s]['review'] for s in populations)
    return ShadowBlindCalibration(*rates(True), delta, matched, *rates(False))


class ShadowGateEvaluator:
    @staticmethod
    def evaluate_clips(clips: Sequence[ShadowClip], *, legacy_policy: DatasetPolicy, shadow_policy: DatasetPolicy,
                       shadow_asr_backend: ASRBackend | None = None, aligner_backend: ForcedAlignerBackend | None = None,
                       acoustic_tagger_backend: AcousticTaggerBackend | None = None,
                       blind_worksheet_path: Path | None = None, answer_key_path: Path | None = None) -> ShadowComparisonReport:
        if legacy_policy.gate_mode != 'legacy_v3' or shadow_policy.gate_mode != 'asymmetric_v4':
            raise ValueError('expected legacy_v3 and asymmetric_v4 policies respectively')
        if (blind_worksheet_path is None) != (answer_key_path is None):
            raise ValueError('worksheet and answer key must be supplied together')
        legacy, shadow = _counts(), _counts()
        matrix = {key: _counts() for key in legacy}
        conditions, phenomena = {}, {}
        comparisons = []
        for clip in clips:
            old = _score(clip, legacy_policy)
            new = _score(clip, shadow_policy, shadow_asr_backend, aligner_backend, acoustic_tagger_backend)
            left, right = _disposition(old), _disposition(new)
            legacy[left] += 1
            shadow[right] += 1
            matrix[left][right] += 1
            for groups, key in [(conditions, clip.condition_profile_id), (phenomena, clip.phenomenon_type)]:
                if key not in groups:
                    groups[key] = {'legacy': _counts(), 'shadow': _counts()}
                groups[key]['legacy'][left] += 1
                groups[key]['shadow'][right] += 1
            comparisons.append(ShadowClipComparison(clip.sample_id, clip.variant_id, old.stage, new.stage,
                               new.metrics['route'], left, right, new.metrics.get('local_span_snr_db', {}),
                               new.metrics.get('openasr_compound_accuracy')))
        blind = None if blind_worksheet_path is None else _calibrate(comparisons, blind_worksheet_path,
                                                                    answer_key_path, shadow_policy.language)
        changed = [c for c in comparisons if c.legacy_disposition != c.shadow_disposition]
        return ShadowComparisonReport(len(clips), {}, legacy, shadow, matrix, conditions, phenomena, changed, blind)

    @classmethod
    def evaluate_attempts(cls, attempts_paths: Sequence[Path], *, legacy_policy: DatasetPolicy,
                          shadow_policy: DatasetPolicy, **kwargs) -> ShadowComparisonReport:
        clips, excluded = [], Counter()
        for path in sorted(map(Path, attempts_paths)):
            record = json.loads(path.read_text(encoding='utf-8'))
            status = record['status']
            if status not in ('clean_verified', 'committed', 'accepted', 'accepted_normal', 'accepted_hard', 'quarantined', 'review_required'):
                excluded[status] += 1
                continue
            try:
                clips.append(_attempt_clip(record, shadow_policy.language))
            except _MissingEvidence as exc:
                excluded[str(exc)] += 1
        report = cls.evaluate_clips(clips, legacy_policy=legacy_policy, shadow_policy=shadow_policy, **kwargs)
        return replace(report, excluded_counts=dict(excluded))


class _MissingEvidence(ValueError):
    pass


def _attempt_clip(record, language):
    """Use only evidence belonging to the selected artifacts, not earlier retries."""
    attempts = record.get('attempts', [])
    clean = record.get('clean_audio_path')
    final = record.get('augmented_audio_path')
    if not clean or not Path(clean).is_file() or (final and not Path(final).is_file()):
        raise _MissingEvidence('missing_audio')

    def metrics(stages, path):
        for a in reversed(attempts):
            if a['stage'] in stages and a.get('artifact_path') in (None, path):
                values = a['report'].get('metrics', {})
                return values.get('clean_asr_metrics', {}) if a['stage'] == 'clean_cache_hit' else values
        return {}

    cm = metrics(('clean_asr', 'secondary_clean_asr', 'clean_asr_secondary', 'clean_cache_hit'), clean)
    fm = metrics(('final_asr',), final) if final else {}
    meta = {**(record.get('review_record') or {}), **record}
    ref = cm.get('reference_transcript') or meta.get('training_transcript')
    if (not isinstance(ref, str) or not ref.strip() or not isinstance(cm.get('auxiliary_asr_transcript'), str)
            or (final and not isinstance(fm.get('auxiliary_asr_transcript'), str))):
        raise _MissingEvidence('missing_transcript')
    spans = tuple(CriticalSpanSpec(**s, language=language) for s in (meta.get('critical_spans') or ()))
    return ShadowClip(record['sample_id'], record['variant_id'], ref, cm['auxiliary_asr_transcript'],
                      fm.get('auxiliary_asr_transcript'), Path(clean), Path(final) if final else None,
                      meta.get('condition_profile_id') or 'unknown', meta.get('phenomenon_type') or 'unknown',
                      spans, cm.get('critical_span'), meta.get('tts_input'),
                      fm.get('local_span_snr_db') or ({} if fm.get('missing_or_truncated_span_ids') else None),
                      tuple(fm.get('missing_or_truncated_span_ids', ())))
