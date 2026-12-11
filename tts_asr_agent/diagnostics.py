"""Aggregate-only ASR diagnostic evidence; raw joined rows never leave the builder."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from functools import cached_property
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from ._json_io import atomic_text
from .audio import file_hash
from .errors import SplitLeakageError
from .split_registry import _manifest_keys, canonicalize_path


class _Record:
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def __post_init__(self):
        # Validate even deserialized evidence, not only builder output.
        for f in fields(self):
            v = getattr(self, f.name)
            if f.type is str and not (isinstance(v, str) and
                    re.fullmatch(r'[A-Za-z0-9_:+-][A-Za-z0-9_.:+-]{0,159}', v) and
                    not re.search(r'\.(wav|flac|mp3|ogg|m4a)$', v, re.I)):
                raise ValueError(f'invalid diagnostic label: {f.name}')
            if f.type is int and (type(v) is not int or v < 0):
                raise ValueError(f'invalid count: {f.name}')


@dataclass(frozen=True)
class ConfusionPattern(_Record):
    reference_token: str
    hypothesis_token: str
    token_class: str
    count: int
    speaker_count: int
    recording_count: int


@dataclass(frozen=True)
class DiagnosticSliceSummary(_Record):
    slice_id: str
    dataset: str
    acoustic_condition: str
    cluster_id: int | None
    sample_count: int
    speaker_count: int
    recording_count: int
    reference_words: int
    word_errors: int
    reference_chars: int
    char_errors: int
    critical_words: int
    critical_errors: int
    ordinary_words: int
    ordinary_errors: int
    suspected_root_cause: str
    confusion_patterns: tuple

    def __post_init__(self):
        super().__post_init__()
        if self.cluster_id is not None and (type(self.cluster_id) is not int or not 0 <= self.cluster_id < 12):
            raise ValueError('invalid K=12 cluster')
        _check_tuple(self.confusion_patterns, ConfusionPattern)

    @property
    def wer(self):
        return self.word_errors / self.reference_words if self.reference_words else None

    @property
    def cer(self):
        return self.char_errors / self.reference_chars if self.reference_chars else None

    @property
    def critical_error_rate(self):
        return self.critical_errors / self.critical_words if self.critical_words else None

    @property
    def ordinary_error_rate(self):
        return self.ordinary_errors / self.ordinary_words if self.ordinary_words else None

    @classmethod
    def from_dict(cls, data):
        return cls(**{**data, 'confusion_patterns': tuple(map(ConfusionPattern.from_dict, data['confusion_patterns']))})


def _check_tuple(values, kind):
    if type(values) is not tuple or not all(type(v) is kind for v in values):
        raise ValueError('invalid nested diagnostic evidence')


@dataclass(frozen=True)
class DiagnosticSnapshot(_Record):
    target_asr_checkpoint_id: str
    dataset_split_id: str
    tagger_version: str
    cluster_contract_version: str
    slices: tuple
    has_acoustic_clusters: bool = False

    def __post_init__(self):
        super().__post_init__()
        _check_tuple(self.slices, DiagnosticSliceSummary)
        if type(self.has_acoustic_clusters) is not bool or any(
                (s.cluster_id is not None) != self.has_acoustic_clusters for s in self.slices) or (
                self.has_acoustic_clusters and not self.slices):
            raise ValueError('inconsistent acoustic cluster evidence')

    @cached_property
    def snapshot_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, data):
        slices = tuple(map(DiagnosticSliceSummary.from_dict, data['slices']))
        fields = dict(data, slices=slices)
        if 'has_acoustic_clusters' not in fields:
            fields['has_acoustic_clusters'] = any(s.cluster_id is not None for s in slices)
        return cls(**fields)


def _index(path, expected=None, *, split_registry=None):
    path = Path(path)
    rows = {}
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if split_registry is not None:
                hits = split_registry.check_identities(_manifest_keys(row, path.parent), 'diag')
                if hits:
                    raise SplitLeakageError(hits)
            sid = row.get('sample_id')
            if not isinstance(sid, str) or not sid.strip() or sid in rows:
                raise ValueError('missing or duplicate sample_id')
            rows[sid] = row
    if expected is not None and rows.keys() != expected:
        raise ValueError('diagnostic sample_id sets differ')
    return rows


def _condition(row):
    tags = row.get('tags', row)
    def metric(group, key):
        v = tags.get(group, {}).get(key, tags.get(key))
        if v is not None and (type(v) not in (int, float) or not math.isfinite(v)):
            raise ValueError(f'invalid {key}')
        return v
    snr = metric('audio_quality', 'snr_db')
    rt = metric('room_acoustic', 'rt60_sec')
    noise = 'unknown' if snr is None else 'noisy' if snr < 10 else 'clear'
    room = 'unknown' if rt is None else 'reverb' if rt >= 0.6 else 'dry'
    return f'{noise}-{room}'


# Function words whose deletion is a connected-speech / unstressed-syllable
# failure, not a lexical or minimal-pair error. Kept independent of the planner
# so the diagnostic cause and the planner vocabulary cannot drift.
FUNCTION_WORDS = frozenset(
    'a an the and or but if then than that this these those i me my we our you your he she '
    'it its they them their is are was were be been being am do does did have has had of to '
    'in on at for with from by as so not no yes can will would should could may might must '
    'his her us nor like'.split())


def _safe_token(token, words):
    if token == '<eps>':
        return '_eps'
    if len(words) <= 1 or not re.fullmatch(r'[A-Za-z0-9]{1,48}', token):
        return '_redacted'
    return token


class _Evidence:
    def __init__(self):
        self.n = Counter()
        self.speakers = set()
        self.recordings = set()
        self.error_speakers = set()
        self.patterns = Counter()
        self.pattern_speakers = defaultdict(set)
        self.pattern_recordings = defaultdict(set)
        self.function_deletions = 0

    def add(self, ref, hyp, speaker, recording):
        import kaldialign
        from .asr_normalizer import normalize_for_asr_scoring as normalize

        r, h = normalize(ref).split(), normalize(hyp).split()
        n = self.n
        n['samples'] += 1
        if speaker:
            self.speakers.add(speaker)
        if recording:
            self.recordings.add(recording)
        score = kaldialign.edit_distance(r, h, merge_compounds=True)
        n['words'] += score['ref_len']
        n['errors'] += score['total']
        if score['total']:
            self.error_speakers.add(speaker or None)
        rc, hc = ''.join(r), ''.join(h)
        n['chars'] += len(rc)
        n['char_errors'] += kaldialign.edit_distance(rc, hc)['total']
        marked = {}
        for word in re.findall(r"[A-Za-z][A-Za-z'-]*", ref):
            if word.isupper() and len(word) > 1:
                marked.update(dict.fromkeys(normalize(word).split(), 'acronym'))
            elif word.istitle() and word != 'I':
                marked.update(dict.fromkeys(normalize(word).split(), 'entity'))
        for left, right in kaldialign.align(r, h, '<eps>', merge_compounds=True):
            # kaldi emits space-joined compounds even for zero-cost matches.
            error = left.replace(' ', '') != right.replace(' ', '')
            kind = ('numeric' if any(c.isdigit() for c in left) else marked.get(left, 'ordinary'))
            group = 'ordinary' if kind == 'ordinary' else 'critical'
            if left != '<eps>':
                n[group] += len(left.split())
                n[group + '_errors'] += int(error)
                if error:
                    n[kind + '_miss'] += 1
            if error:
                if right == '<eps>' and left in FUNCTION_WORDS:
                    self.function_deletions += 1
                key = (_safe_token(left, r), _safe_token(right, h), kind)
                self.patterns[key] += 1
                if speaker:
                    self.pattern_speakers[key].add(speaker)
                if recording:
                    self.pattern_recordings[key].add(recording)

    def finish(self, dataset, condition, cluster):
        n = self.n
        control = n['ordinary_errors'] / max(1, n['ordinary'])
        enriched = n['critical_errors'] / max(1, n['critical']) > control and n['ordinary'] > 0
        if len(self.error_speakers) == 1 and None not in self.error_speakers:
            cause = 'single_speaker_outlier'
        elif control >= 0.25 and ('noisy' in condition or 'reverb' in condition):
            cause = 'acoustic_degradation'
        elif self.function_deletions >= 3 and self.function_deletions / max(1, n['errors']) >= 0.25:
            # Dominant `and/the/is -> <eps>` deletions are weak-form / connected
            # speech failures, not lexical OOV or minimal-pair substitutions.
            cause = 'unstressed_function_word_deletion'
        elif enriched and n['numeric_miss']:
            cause = 'minimal_pair_or_numeric'
        elif enriched:
            cause = 'lexical_or_domain_oov'
        else:
            cause = 'mixed_or_moderate'
        patterns = tuple(ConfusionPattern(*key, count, len(self.pattern_speakers[key]), len(self.pattern_recordings[key]))
                         for key, count in sorted(self.patterns.items(), key=lambda kv: (-kv[1], kv[0])))
        return DiagnosticSliceSummary(f'{dataset}:{condition}:{cluster}', dataset, condition, cluster,
                                      n['samples'], len(self.speakers), len(self.recordings), n['words'], n['errors'],
                                      n['chars'], n['char_errors'], n['critical'], n['critical_errors'], n['ordinary'],
                                      n['ordinary_errors'], cause, patterns)


def _normalize_dev_pin(pin: str | None) -> str | None:
    if pin is None:
        return None
    if type(pin) is not str or not re.fullmatch(r'[0-9a-fA-F]{64}', pin):
        raise ValueError('approved_dev_manifest_sha256 must be a 64-character hexadecimal digest')
    return pin.lower()


def _is_pinned_dev(raw: Path, canonical: Path, pin: str | None) -> bool:
    if pin is None or raw.name.lower() != 'dev.jsonl' or canonical.name.lower() != 'dev.jsonl':
        return False
    try:
        if not canonical.is_file() or file_hash(canonical) != pin:
            raise SplitLeakageError(f'{canonical}: missing or mismatched pinned Dev manifest')
    except OSError as exc:
        raise SplitLeakageError(f'{canonical}: unreadable pinned Dev manifest') from exc
    return True


class DiagnosticJoiner:
    def __init__(self, approved_dev_manifest_sha256: str | None = None):
        self.approved_dev_manifest_sha256 = _normalize_dev_pin(approved_dev_manifest_sha256)

    # Keep the original keyword-only class call as an unconfigured (no pin) join.
    def build_snapshot(self=None, /, *, reference_manifest_path, predictions_path, target_asr_checkpoint_id,
                       dataset_split_id='diag', acoustic_tags_path=None, cluster_assignments_path=None,
                       split_registry=None, allow_unverified_split: bool = False, require_clusters: bool = True,
                       tagger_version='sure_tagger_acoustic_tags_v1',
                       cluster_contract_version='openasr-rsi-sure-tagger-acoustic-k12-dev-fit-v2'):
        source = Path(reference_manifest_path)
        canonical = Path(canonicalize_path(str(source)))
        pinned = _is_pinned_dev(source, canonical, self.approved_dev_manifest_sha256 if self else None)
        if pinned:
            source = canonical
        for path in (None if pinned else source, predictions_path, acoustic_tags_path, cluster_assignments_path):
            if path is not None:
                for name in (Path(path).name, Path(canonicalize_path(str(path))).name):
                    if name.lower().removesuffix('.gz') in {
                            'dev.jsonl', 'dev_small.jsonl', 'test_all.jsonl', 'audit_manifest.jsonl', 'audit_small.jsonl'}:
                        raise SplitLeakageError(f'{path}: protected diagnostic input')
        if not pinned and split_registry is None and allow_unverified_split is not True:
            raise SplitLeakageError('diagnostic split_registry required')
        if type(require_clusters) is not bool or (require_clusters and cluster_assignments_path is None):
            raise ValueError('cluster assignments required')
        if not pinned and split_registry is not None:
            split_registry.assert_safe_source_manifest(source, intended_split='diag')
        refs = _index(source, split_registry=None if pinned else split_registry)
        ids = refs.keys()
        def joined(path):
            return _index(path, ids, split_registry=split_registry) if path is not None else {}
        preds = joined(predictions_path)
        tags = joined(acoustic_tags_path)
        clusters = joined(cluster_assignments_path)
        if require_clusters and not clusters:
            raise ValueError('no joined acoustic clusters')
        slices = defaultdict(_Evidence)
        for sid, row in refs.items():
            cluster = None
            if clusters:
                cluster = clusters[sid].get('cluster', clusters[sid].get('cluster_id'))
                if type(cluster) is not int or not 0 <= cluster < 12:
                    raise ValueError('invalid K=12 cluster')
            key = (row['dataset'], _condition(tags.get(sid, {})), cluster)
            pred = preds[sid]
            hyp = next((pred[k] for k in ('prediction', 'hypothesis', 'hyp', 'text') if k in pred), None)
            slices[key].add(row.get('reference', row.get('text')), hyp, row.get('speaker_id'),
                            row.get('recording_id') or row.get('parent_id'))
        return DiagnosticSnapshot(target_asr_checkpoint_id, dataset_split_id, tagger_version, cluster_contract_version,
                                  tuple(slices[key].finish(*key) for key in sorted(slices)), bool(clusters))


def query_diagnostic_slices(snapshot, tagger_version=None, min_support=1):
    if tagger_version is not None and snapshot.tagger_version != tagger_version:
        raise ValueError('tagger version mismatch')
    return tuple(s for s in snapshot.slices if s.sample_count >= min_support)


def query_confusion_pairs(snapshot, slice_id, top_k=10):
    if top_k < 0:
        raise ValueError('negative top_k')
    for s in snapshot.slices:
        if s.slice_id == slice_id:
            return s.confusion_patterns[:top_k]
    raise KeyError(slice_id)


def collect_slice_examples(reference_manifest_path, predictions_path, cluster_assignments_path, *,
                           dataset, cluster, max_examples=5, max_references=8, max_contexts=12):
    """Read raw ref/hyp pairs for one slice at plan time.

    The diagnostic snapshot deliberately stays aggregate-only.  The LLM prompt
    planner needs real slice-local sentences and deletion contexts, so this
    helper re-reads the same raw manifests without storing them in Tier 1.
    """
    if max_examples < 1 or max_references < 1 or max_contexts < 0:
        raise ValueError('invalid example limits')

    def rows(path):
        path = Path(path)
        # Fixtures and the RSI report layer do not always keep the .gz suffix.
        with path.open('rb') as probe:
            compressed = probe.read(2) == b'\x1f\x8b'
        opener = gzip.open if compressed or path.suffix == '.gz' else open
        with opener(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)

    clusters, predictions = {}, {}
    for row in rows(cluster_assignments_path):
        sid = row.get('sample_id')
        value = row.get('cluster', row.get('cluster_id'))
        if sid is not None and type(value) is int:
            clusters[sid] = value
    for row in rows(predictions_path):
        sid = row.get('sample_id')
        hypothesis = next((row[key] for key in ('prediction', 'hypothesis', 'hyp', 'text') if key in row), None)
        if sid is not None and isinstance(hypothesis, str):
            predictions[sid] = hypothesis

    import kaldialign
    from .asr_normalizer import normalize_for_asr_scoring as normalize

    references, examples, contexts = [], [], Counter()
    for row in rows(reference_manifest_path):
        sid = row.get('sample_id')
        if sid is None or clusters.get(sid) != cluster:
            continue
        if str(row.get('dataset', row.get('domain', ''))) != dataset:
            continue
        reference = row.get('reference') or row.get('text')
        hypothesis = predictions.get(sid)
        if not isinstance(reference, str) or not isinstance(hypothesis, str):
            continue
        reference_text = ' '.join(reference.split())
        hypothesis_text = ' '.join(hypothesis.split())
        if not reference_text or len(reference_text.split()) > 60:
            continue
        if len(references) < max_references * 20:
            references.append(reference_text)
        r, h = normalize(reference).split(), normalize(hypothesis).split()
        score = kaldialign.edit_distance(r, h, merge_compounds=True)
        if not score['total']:
            continue
        if len(examples) < max_examples * 20:
            examples.append(dict(ref=reference_text, hyp=hypothesis_text,
                                 word_errors=int(score['total'])))
        position = 0
        for left, right in kaldialign.align(r, h, '<eps>', merge_compounds=True):
            if left == '<eps>':
                continue
            if right == '<eps>' and left in FUNCTION_WORDS:
                window = r[max(0, position - 2):position + 3]
                if len(window) >= 3:
                    contexts[' '.join(window)] += 1
            position += len(left.split())

    def spread(items, limit):
        if len(items) <= limit:
            return list(items)
        step = max(1, len(items) // limit)
        return list(items[::step][:limit])

    return dict(reference_texts=spread(references, max_references),
                error_examples=spread(examples, max_examples),
                error_contexts=[context for context, _ in contexts.most_common(max_contexts)])


def query_real_pool_inventory(rows, domain=None, phenomenon=None, acoustic_filter=None):
    """Count matching real-pool rows/known identities without returning exemplars."""
    count, speakers, recordings = 0, set(), set()
    for row in rows:
        if domain is not None and row.get('domain', row.get('dataset')) != domain:
            continue
        if phenomenon is not None and row.get('phenomenon') != phenomenon:
            continue
        if acoustic_filter and not all(row.get(k) == v for k, v in acoustic_filter.items()):
            continue
        count += 1
        speakers.add(row.get('speaker_id'))
        recordings.add(row.get('recording_id') or row.get('parent_id'))
    return {'sample_count': count, 'speaker_count': len(speakers - {None}),
            'recording_count': len(recordings - {None})}


def save_diagnostic_snapshot(snapshot, path, *, overwrite=False):
    path = Path(path)
    payload = json.dumps(snapshot.to_dict(), sort_keys=True, allow_nan=False) + '\n'
    if overwrite:
        with atomic_text(path) as stream:
            stream.write(payload)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            stream.write(payload)


def load_diagnostic_snapshot(path):
    return DiagnosticSnapshot.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))
