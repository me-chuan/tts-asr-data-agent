"""Tier 2 prompt planning from Tier 1 diagnostic evidence.

Tier 1 evidence (target slice, confusion pairs, error type, real reference
texts) is turned into structured candidate sentences by a configured LLM
planner (the existing chat-API / command transports from ``planner.py``).
Candidates are rule-validated with the existing ``TextEditor`` /
``TextVerifier`` hooks, optionally TTS/ASR-loopback-filtered, and then frozen
into the round plan with the planner version, prompt hash and per-candidate
SHA-256. The deterministic templates remain available as an explicit offline
fallback (``kind="rule"``), not as the production default.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from .diagnostics import FUNCTION_WORDS, collect_slice_examples, query_confusion_pairs
from .models import (
    PHENOMENON_TYPES, DatasetPolicy, SampleSpec, TargetPhenomenonSpec,
    content_hash, to_dict,
)
from .planner import _call_chat_api
from .text import TextEditor, TextVerifier, normalize_text

PROMPT_PLAN_SCHEMA = 'prompt-plan-v1'
PROMPT_PLANNER_KINDS = ('api', 'command', 'rule')
DEFAULT_WORD_RANGE = (6, 12)
WORD_PATTERN = re.compile(r"^[A-Za-z][A-Za-z ,.'?-]*[.?]$")
# Diagnostic root causes are richer than the phenomenon vocabulary used by
# TextEditor/TextVerifier; map them once, in both directions.
CAUSE_TO_PHENOMENON = {
    'minimal_pair_or_numeric': 'minimal_pair_confusion',
    'unstressed_function_word_deletion': 'function_word_deletion',
    'lexical_or_domain_oov': 'domain_term_oov',
    'acoustic_degradation': 'plain_utterance',
    'single_speaker_outlier': 'plain_utterance',
    'speaker_accent': 'plain_utterance',
    'mixed_or_moderate': 'plain_utterance',
}
STYLE_ROTATION = (
    'declarative statement',
    'polite question',
    'imperative request',
    'negation or contrast',
    'conditional or reason',
    'list or choice',
    'relative clause',
    'short conversational remark',
    'past-tense narrative',
    'future or plan statement',
)

# Offline fallback templates (previously hardcoded in the Tier 2 worker).
_RULE_TOPICS = ('revenue', 'margin', 'guidance', 'outlook', 'quarter', 'report', 'growth',
                'demand', 'market', 'forecast', 'performance', 'business', 'customer',
                'service', 'product', 'price', 'cost', 'team', 'data', 'pipeline', 'budget')
_RULE_ADJECTIVES = ('strong', 'steady', 'clear', 'solid', 'good', 'weak', 'flat', 'positive', 'stable', 'mixed')
_RULE_VERBS = ('review', 'share', 'discuss', 'check', 'confirm', 'measure', 'track')
_RULE_MONTHS = ('March', 'April', 'May', 'June', 'July', 'August')
_RULE_TEMPLATES = (
    # Short forms keep the offline fallback inside a narrow slice length band.
    'I think the {t1} is {adj} today.',
    'We can {verb} the {t1} and the {t2}.',
    'The {t1} is {adj} and the {t2} is {adj2}.',
    'Do you want the {t1} or the {t2} today?',
    'The {t1} is in the {t2} and it is {adj}.',
    'Is the {t1} in the {t2} or the {t3}?',
    'The {t1} and the {t2} are {adj} this week.',
    # Longer forms match real corpus sentence lengths.
    'The {t1} is {adj} today and the {t2} still looks {adj2} now.',
    'I think the {t1} is {adj} and we can {verb} it soon.',
    'We reviewed the {t1} and it is {adj} for the {t2}.',
    'The {t1} of the {t2} is {adj} and we all know it.',
    'You can see the {t1} in the {t2} and the {t3} too.',
    'It is the {t1} or the {t2} that we {verb} in {month}.',
    'The {t1} is in the {t2} and we {verb} it again today.',
    'I know the {t1} is {adj} and the {t2} is {adj2} today.',
    'We plan to {verb} the {t1} and the {t2} is {adj} now.',
)
_STOPWORDS = frozenset(
    'a an the and or but if then than that this these those i me my we our you your he she '
    'it its they them their is are was were be been being am do does did have has had of to '
    'in on at for with from by as so not no yes can will would should could may might must'.split())
_ONES = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
         'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen',
         'seventeen', 'eighteen', 'nineteen')
_TENS = ('', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety')


def spoken_number(token: str) -> str:
    """Verbalize a small integer so planner text and coverage agree."""
    text = str(token).strip().replace(',', '')
    if not text.isdigit():
        return text
    number = int(text)
    if not 0 <= number < 1_000_000:
        return text

    def under_thousand(value):
        if value < 20:
            return _ONES[value]
        if value < 100:
            tens, rest = divmod(value, 10)
            return _TENS[tens] + (f' {_ONES[rest]}' if rest else '')
        hundreds, rest = divmod(value, 100)
        return _ONES[hundreds] + ' hundred' + (f' {under_thousand(rest)}' if rest else '')

    if number < 1000:
        return under_thousand(number)
    thousands, rest = divmod(number, 1000)
    words = f'{under_thousand(thousands)} thousand'
    return words + (f' {under_thousand(rest)}' if rest else '')


@dataclass(frozen=True)
class PromptCandidate:
    candidate_id: str
    text: str
    target_phenomenon: str
    covered_words: tuple[str, ...]
    intent: str
    sha256: str
    planner_kind: str = ''
    planner_model: str = ''
    planner_revision: str = ''
    prompt_hash: str = ''
    loopback: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'PromptCandidate':
        return cls(
            candidate_id=str(data['candidate_id']), text=str(data['text']),
            target_phenomenon=str(data['target_phenomenon']),
            covered_words=tuple(data.get('covered_words') or ()),
            intent=str(data['intent']), sha256=str(data['sha256']),
            planner_kind=str(data.get('planner_kind', '')),
            planner_model=str(data.get('planner_model', '')),
            planner_revision=str(data.get('planner_revision', '')),
            prompt_hash=str(data.get('prompt_hash', '')),
            loopback=data.get('loopback'),
        )


@dataclass
class PromptPlan:
    evidence: dict[str, Any]
    evidence_sha256: str
    planner: dict[str, Any]
    candidates: list[PromptCandidate]
    rejected: list[dict[str, Any]] = field(default_factory=list)
    loopback: dict[str, Any] = field(default_factory=dict)
    schema_version: str = PROMPT_PLAN_SCHEMA
    plan_sha256: str = ''

    def to_dict(self) -> dict[str, Any]:
        data = dict(schema_version=self.schema_version, evidence=self.evidence,
                    evidence_sha256=self.evidence_sha256, planner=self.planner,
                    candidates=[candidate.to_dict() for candidate in self.candidates],
                    rejected=self.rejected, loopback=self.loopback,
                    plan_sha256=self.plan_sha256)
        return data


def _as_dict(item):
    return item.to_dict() if hasattr(item, 'to_dict') else dict(item)


def dynamic_word_range(mean_words):
    """Anchor generation length to the target slice instead of a fixed 6-12."""
    if not isinstance(mean_words, (int, float)) or mean_words <= 0:
        return DEFAULT_WORD_RANGE
    low = max(6, int(round(mean_words * 0.55)))
    high = min(30, max(low + 4, int(round(mean_words * 1.25))))
    return low, high


def collect_evidence(snapshot, target_slice_id, dev_manifest, *, predictions_path=None,
                     cluster_assignments_path=None, max_reference_texts=8,
                     max_error_examples=5) -> dict[str, Any]:
    """Compress Tier 1 evidence into the planner input (no more than one screen).

    The snapshot keeps aggregate statistics only; when raw prediction manifests
    are supplied, real slice-local references, error examples and deletion
    contexts are extracted at plan time so the prompt is grounded in the
    actual ref/hyp pairs instead of generic domain text.
    """
    target = next((s for s in snapshot.slices if s.slice_id == target_slice_id), None)
    if target is None:
        raise ValueError(f'unknown target slice: {target_slice_id}')
    all_pairs = [_as_dict(pair) for pair in query_confusion_pairs(snapshot, target_slice_id, top_k=200)]
    pairs = all_pairs[:10]
    critical_confusions = [pair for pair in all_pairs
                           if str(pair.get('token_class', 'ordinary')) != 'ordinary'][:10]
    target_words = list(dict.fromkeys(
        spoken_number(str(pair.get('reference_token', '')).strip().casefold())
        for pair in pairs if str(pair.get('reference_token', '')).strip()))
    function_words = [word for word in target_words if word.casefold() in FUNCTION_WORDS]
    content_words = [word for word in target_words if word.casefold() not in FUNCTION_WORDS]
    for pair in critical_confusions:
        word = spoken_number(str(pair.get('reference_token', '')).strip().casefold())
        if word and word not in content_words:
            content_words.append(word)
    mean_words = target.reference_words / target.sample_count if target.sample_count else None
    low, high = dynamic_word_range(mean_words)
    examples = {}
    if predictions_path and cluster_assignments_path:
        examples = collect_slice_examples(
            dev_manifest, predictions_path, cluster_assignments_path,
            dataset=target.dataset, cluster=target.cluster_id,
            max_examples=max_error_examples, max_references=max_reference_texts)
    references = examples.get('reference_texts') or _reference_texts(
        dev_manifest, target.dataset, max_reference_texts)
    cause = target.suspected_root_cause
    evidence = {
        'language': 'en',
        'domain': target.dataset,
        'target_slice_id': target.slice_id,
        'cluster_id': target.cluster_id,
        'error_type': cause,
        'target_phenomenon': CAUSE_TO_PHENOMENON.get(cause, 'plain_utterance'),
        'slice_stats': dict(
            samples=target.sample_count, speaker_count=target.speaker_count,
            reference_words=target.reference_words, word_errors=target.word_errors,
            wer=target.wer, mean_words=mean_words,
        ),
        'word_range': dict(min=low, max=high, mean=mean_words),
        'confusion_pairs': pairs,
        'critical_confusions': critical_confusions,
        'target_words': target_words,
        'target_function_words': function_words,
        'target_content_words': content_words,
        'reference_texts': references,
        'error_examples': examples.get('error_examples', []),
        'error_contexts': examples.get('error_contexts', []),
    }
    return evidence


def _reference_texts(dev_manifest, dataset, limit):
    if limit < 0:
        raise ValueError('negative reference text limit')
    path = Path(dev_manifest)
    candidates = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if len(candidates) >= limit * 40:
                break
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if str(row.get('dataset', row.get('domain', ''))) != dataset:
                continue
            text = row.get('reference') or row.get('text') or row.get('training_transcript')
            if not isinstance(text, str):
                continue
            text = ' '.join(text.split())
            words = re.findall(r"[A-Za-z']+", text)
            if not 4 <= len(words) <= 30 or not text:
                continue
            candidates.append(text)
            if len(candidates) >= limit * 40:
                break
    if not candidates:
        return []
    # Deterministic spread across the domain instead of the first N rows.
    step = max(1, len(candidates) // limit)
    return candidates[::step][:limit]


def _word_tokens(text):
    return re.findall(r"[a-z']+", text.casefold())


def _shingles(tokens, size=4):
    return {tuple(tokens[index:index + size]) for index in range(len(tokens) - size + 1)}


def is_near_duplicate(text, others, *, jaccard=0.55):
    """Reject one-word-swap clones, not just exact duplicates."""
    tokens = _word_tokens(text)
    if not tokens:
        return False
    grams, words = _shingles(tokens), set(tokens)
    for other in others:
        other_tokens = _word_tokens(other)
        if not other_tokens:
            continue
        if grams and grams & _shingles(other_tokens):
            return True
        union = words | set(other_tokens)
        if union and len(words & set(other_tokens)) / len(union) > jaccard:
            return True
    return False


def _parse_candidates(response: str, *, planner_kind, model, revision, prompt_hash,
                      offset=0, default_phenomenon='plain_utterance'):
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]+?)\s*```", response.strip())
    payload = json.loads(fenced[1] if fenced else response.strip())
    rows = payload.get('candidates') if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError('planner output must contain a nonempty candidates array')
    candidates = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError('planner candidate must be an object')
        text = row.get('text')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('planner candidate text must be a nonblank string')
        text = ' '.join(text.split())
        if text[-1] not in '.?':
            text += '.'
        text = text[:1].upper() + text[1:]
        covered = row.get('covered_words')
        if covered is None:
            covered = []
        if not isinstance(covered, list) or any(not isinstance(word, str) for word in covered):
            raise ValueError('planner covered_words must be an array of strings')
        raw_phenomenon = str(row.get('target_phenomenon') or default_phenomenon)
        phenomenon = CAUSE_TO_PHENOMENON.get(raw_phenomenon, raw_phenomenon)
        if phenomenon not in PHENOMENON_TYPES:
            raise ValueError(f'unknown target_phenomenon: {phenomenon}')
        intent = row.get('intent')
        if not isinstance(intent, str) or not intent.strip():
            intent = 'targeted function-word retention'
        candidate = PromptCandidate(
            candidate_id=f'prompt-{offset + index:03d}',
            text=text,
            target_phenomenon=phenomenon,
            covered_words=tuple(dict.fromkeys(word.strip().casefold() for word in covered if word.strip())),
            intent=intent.strip(),
            sha256=content_hash(dict(text=text, target_phenomenon=phenomenon,
                                     covered_words=list(covered), intent=intent.strip())),
            planner_kind=planner_kind, planner_model=model, planner_revision=revision,
            prompt_hash=prompt_hash,
        )
        candidates.append(candidate)
    return candidates


def _request(evidence, count, violations=(), existing=(), style=None):
    phenomenon = str(evidence.get('target_phenomenon') or 'plain_utterance')
    word_range = evidence.get('word_range') or {}
    low = int(word_range.get('min', DEFAULT_WORD_RANGE[0]))
    high = int(word_range.get('max', DEFAULT_WORD_RANGE[1]))
    system = (
        'You generate realistic English spoken utterances to fix specific Automatic Speech '
        'Recognition (ASR) errors in a target domain. '
        'Return ONLY valid JSON matching this schema: '
        '{"candidates":[{"text":"...","target_phenomenon":"' + phenomenon + '",'
        '"covered_words":["..."],"intent":"..."}]}. '
        'Core objectives: '
        '1. Domain and register alignment: match the vocabulary, topic diversity and spoken '
        'register of reference_texts; ground the sentences in error_examples and error_contexts '
        'when present. Avoid generic ESL textbook cliches such as "the cat is sleeping" or '
        '"soup or salad". '
        '2. Targeted error coverage: focus on error_type, confusion_pairs and error_contexts. '
        'Each utterance must naturally contain 2 to 4 words from target_words in realistic '
        'connected-speech positions (articles, auxiliaries, prepositions and pronouns are '
        'especially valuable when the error type is a function-word deletion); the batch as a '
        'whole must cover all target_words. '
        '3. Anti-template diversity: every candidate must have a distinct topic, opening phrase '
        'and grammatical structure. Mix declarative statements, questions, imperatives, '
        'conditionals, negations, choices and compound clauses. NEVER create near-duplicates by '
        'swapping one or two nouns or adjectives (for example movie/story/film or lunch/dinner), '
        'and NEVER reuse any four-word sequence from already_generated or from an earlier '
        'candidate in this batch. '
        f'4. Length: strictly between {low} and {high} words. '
        '5. Spoken form only: write all numbers, years and symbols as spoken words '
        '("fifteen", not "15"). '
        '6. Allowed characters: letters, spaces, commas, apostrophes and sentence-ending '
        'periods or question marks. Use "?" for genuine questions so TTS produces natural '
        'rising intonation; use "." otherwise. '
        '7. Forbidden: digits, underscores, markdown, speaker labels, stage directions or '
        'background-sound descriptions. '
        'Output exact JSON only with no extra commentary.'
    )
    user = {
        'language': evidence['language'],
        'domain': evidence['domain'],
        'target_slice_id': evidence['target_slice_id'],
        'error_type': evidence['error_type'],
        'target_phenomenon': phenomenon,
        'slice_stats': evidence['slice_stats'],
        'confusion_pairs': evidence['confusion_pairs'],
        'critical_confusions': evidence.get('critical_confusions', []),
        'target_words': evidence['target_words'],
        'target_function_words': evidence.get('target_function_words', []),
        'target_content_words': evidence.get('target_content_words', []),
        'error_examples': evidence.get('error_examples', []),
        'error_contexts': evidence.get('error_contexts', []),
        'reference_texts': evidence['reference_texts'],
        'count': count,
        'constraints': {'min_words': low, 'max_words': high,
                        'single_speaker': True, 'no_digits': True,
                        'allow_question_mark': True},
    }
    if style:
        user['required_style'] = style
    if existing:
        user['already_generated'] = list(existing)
        openings = list(dict.fromkeys(
            re.findall(r"[A-Za-z']+", text)[0].casefold()
            for text in existing if re.findall(r"[A-Za-z']+", text)))
        user['avoid_repeating_openings'] = openings[:16]
    if violations:
        user['previous_violations'] = list(violations)
    return {'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': json.dumps(user, ensure_ascii=False)}]}


class LLMPromptPlanner:
    """Structured prompt planner over the existing API/command transports."""

    def __init__(self, config: dict):
        self.config = dict(config)
        self.kind = str(config.get('type', 'api'))
        if self.kind not in ('api', 'command'):
            raise ValueError(f'unsupported prompt planner type: {self.kind}')
        self.model = str(config.get('model', '')).strip()
        self.revision = str(config.get('revision', '')).strip()
        if not self.model or not self.revision:
            raise ValueError('prompt planner model and revision are required')
        self.timeout = float(config.get('timeout_sec', 120))
        self.max_revisions = int(config.get('max_revisions', 2))
        if self.timeout <= 0 or self.max_revisions < 0:
            raise ValueError('invalid prompt planner timeout/max_revisions')
        if self.kind == 'command':
            command = config.get('command')
            if not isinstance(command, list) or not command or not all(
                    isinstance(arg, str) and arg for arg in command):
                raise ValueError('prompt planner command must be a nonempty string list')

    def _call(self, request):
        if self.kind == 'api':
            return _call_chat_api(request, self.config, Path(self.config.get('_config_dir', '.'))
                                  if self.config.get('_config_dir') else Path('.'), self.timeout)
        return subprocess.run(self.config['command'], input=json.dumps(request), text=True,
                              stdout=subprocess.PIPE, timeout=self.timeout, check=True).stdout.strip()

    def plan(self, evidence, count, raw_path=None):
        batch_size = int(self.config.get('batch_size', 12))
        if batch_size < 1:
            raise ValueError('prompt planner batch_size must be positive')
        sleep_sec = float(self.config.get('sleep_sec', 1.5))
        max_calls = int(self.config.get('max_calls', (count + batch_size - 1) // batch_size + 8))
        collected, seen = [], set()
        prompt_hashes, calls, violations = [], 0, ()
        last_error = None
        raw_handle = None
        if raw_path is not None:
            raw_path = Path(raw_path)
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_handle = raw_path.open('w', encoding='utf-8')
        try:
            while len(collected) < count and calls < max_calls:
                remaining = count - len(collected)
                style = STYLE_ROTATION[calls % len(STYLE_ROTATION)]
                request = _request(evidence, min(batch_size, remaining), violations,
                                   existing=[candidate.text for candidate in collected[-40:]],
                                   style=style)
                prompt_hash = content_hash(request)
                calls += 1
                response, parse_error = None, None
                try:
                    response = self._call(request)
                    batch = _parse_candidates(
                        response, planner_kind=self.kind, model=self.model,
                        revision=self.revision, prompt_hash=prompt_hash,
                        offset=len(collected),
                        default_phenomenon=evidence.get('target_phenomenon', 'plain_utterance'))
                except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError) as error:
                    parse_error = error
                    last_error = error
                    violations = (f'invalid planner output: {error}',)
                    prompt_hashes.append(prompt_hash)
                    if raw_handle is not None:
                        raw_handle.write(json.dumps(dict(
                            call=calls, style=style, prompt_hash=prompt_hash,
                            request_sha256=prompt_hash, request=request,
                            response=response, error=str(error), parsed=0),
                            ensure_ascii=False) + '\n')
                        raw_handle.flush()
                    time.sleep(max(2.0, sleep_sec))
                    continue
                added = 0
                for candidate in batch:
                    normalized = normalize_text(candidate.text)
                    if normalized in seen:
                        continue
                    if is_near_duplicate(candidate.text,
                                         [item.text for item in collected]):
                        continue
                    seen.add(normalized)
                    collected.append(candidate)
                    added += 1
                    if len(collected) >= count:
                        break
                prompt_hashes.append(prompt_hash)
                if raw_handle is not None:
                    raw_handle.write(json.dumps(dict(
                        call=calls, style=style, prompt_hash=prompt_hash,
                        request_sha256=prompt_hash, request=request,
                        response=response, error=None, parsed=len(batch), added=added),
                        ensure_ascii=False) + '\n')
                    raw_handle.flush()
                if not added:
                    last_error = ValueError('planner returned no new unique/near-distinct candidates')
                    violations = (str(last_error),)
                else:
                    openings = Counter()
                    for candidate in collected:
                        words = re.findall(r"[A-Za-z']+", candidate.text)
                        if words:
                            openings[words[0].casefold()] += 1
                    word, repeats = openings.most_common(1)[0]
                    if repeats > max(3, len(collected) // 4):
                        violations = (f'too many candidates start with "{word}" ({repeats}/{len(collected)}); '
                                      f'vary openings, subjects and sentence types',)
                if len(collected) < count:
                    time.sleep(sleep_sec)
        finally:
            if raw_handle is not None:
                raw_handle.close()
        if len(collected) < count:
            raise ValueError(f'prompt planner failed to produce {count} unique candidates '
                             f'({len(collected)} after {calls} calls); last error: {last_error}')
        selected = collected[:count]
        opening_counts = Counter()
        for candidate in selected:
            words = re.findall(r"[A-Za-z']+", candidate.text)
            if words:
                opening_counts[words[0].casefold()] += 1
        meta = dict(kind=self.kind, model=self.model, revision=self.revision,
                    prompt_hash=content_hash(prompt_hashes),
                    prompt_hashes=prompt_hashes, calls=calls, batch_size=batch_size,
                    temperature=float(self.config.get('temperature', 0.0)),
                    requested=count, returned=len(selected),
                    styles=[STYLE_ROTATION[index % len(STYLE_ROTATION)]
                            for index in range(calls)],
                    opening_counts=dict(opening_counts.most_common(12)))
        if raw_path is not None and raw_path.is_file():
            import hashlib
            meta['raw_output_path'] = str(raw_path)
            meta['raw_output_sha256'] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            meta['raw_records'] = calls
        return selected, meta


class RulePromptPlanner:
    """Deterministic offline fallback; records kind=rule in the frozen plan."""

    kind = 'rule'
    model = 'deterministic-rule'
    revision = 'v1'

    def _emit(self, candidates, seen, text, target_words, prompt_hash, intent, phenomenon):
        normalized = normalize_text(text)
        if normalized in seen:
            return
        covered = tuple(word for word in target_words
                        if re.search(rf'(?<!\w){re.escape(word)}(?!\w)', text, re.I))
        if not covered:
            return
        seen.add(normalized)
        candidates.append(PromptCandidate(
            candidate_id=f'prompt-{len(candidates) + 1:03d}', text=text,
            target_phenomenon=phenomenon, covered_words=covered,
            intent=intent, sha256=content_hash(dict(
                text=text, target_phenomenon=phenomenon,
                covered_words=list(covered), intent=intent)),
            planner_kind='rule', planner_model=self.model, planner_revision=self.revision,
            prompt_hash=prompt_hash))

    def plan(self, evidence, count, raw_path=None):
        target_words = [str(word).casefold() for word in evidence.get('target_words', []) if str(word).strip()]
        phenomenon = str(evidence.get('target_phenomenon') or 'plain_utterance')
        bounds = evidence.get('word_range') or {}
        low = int(bounds.get('min', DEFAULT_WORD_RANGE[0]))
        high = int(bounds.get('max', DEFAULT_WORD_RANGE[1]))

        def length(template):
            return len(template.format(t1='x', t2='y', t3='z', adj='a', adj2='b',
                                       verb='c', month='d').split())

        templates = [template for template in _RULE_TEMPLATES if low <= length(template) <= high]
        if not templates:
            raise ValueError(f'no offline rule template fits {low}-{high} words')
        topics = list(dict.fromkeys(_RULE_TOPICS))
        candidates, seen = [], set()
        request = {'evidence_sha256': content_hash(evidence), 'count': count, 'kind': 'rule'}
        prompt_hash = content_hash(request)

        def template(index, t1=None):
            first = t1 or topics[index % len(topics)]
            t2 = topics[(index * 7 + 3) % len(topics)]
            t3 = topics[(index * 11 + 5) % len(topics)]
            if t2 == first:
                t2 = topics[(topics.index(first) + 1) % len(topics)] if first in topics else topics[0]
            if t3 in (first, t2):
                t3 = topics[(topics.index(t3) + 1) % len(topics)]
            return templates[index % len(templates)].format(
                t1=first, t2=t2, t3=t3, adj=_RULE_ADJECTIVES[index % len(_RULE_ADJECTIVES)],
                adj2=_RULE_ADJECTIVES[(index * 3 + 1) % len(_RULE_ADJECTIVES)],
                verb=_RULE_VERBS[index % len(_RULE_VERBS)], month=_RULE_MONTHS[index % len(_RULE_MONTHS)])

        # Normal templates cover the function words seen in deletion confusions.
        for index in range(count * 100):
            if len(candidates) >= count:
                break
            self._emit(candidates, seen, template(index), target_words, prompt_hash,
                       'offline rule fallback for function-word retention', phenomenon)
        # Content words (e.g. domain terms) need their own slot in the sentence.
        for word in [word for word in target_words if word not in _STOPWORDS]:
            for index in range(count * 100):
                if len(candidates) >= count:
                    break
                self._emit(candidates, seen, template(index, t1=word), target_words, prompt_hash,
                           f'offline rule fallback covering {word}', phenomenon)
        if len(candidates) < count:
            raise ValueError(f'rule planner produced {len(candidates)} candidates, need {count}')
        return candidates[:count], dict(kind='rule', model=self.model, revision=self.revision,
                                        prompt_hash=prompt_hash, requested=count,
                                        returned=len(candidates[:count]))


def _verifier_for(policy):
    return TextEditor(), TextVerifier()


def validate_candidates(candidates, evidence, policy: DatasetPolicy, *, word_range=None):
    """Rule validation through the existing text editor/verifier hooks."""
    if word_range is None:
        bounds = evidence.get('word_range') or {}
        word_range = (int(bounds.get('min', DEFAULT_WORD_RANGE[0])),
                      int(bounds.get('max', DEFAULT_WORD_RANGE[1])))
    low, high = word_range
    target_words = {word.casefold() for word in evidence.get('target_words', [])}
    accepted, rejected, seen = [], [], set()
    accepted_texts = []
    editor, verifier = _verifier_for(policy)
    for candidate in candidates:
        failures = []
        text = candidate.text.strip()
        words = text.split()
        if not low <= len(words) <= high:
            failures.append('word_count_out_of_range')
        if not WORD_PATTERN.fullmatch(text):
            failures.append('invalid_characters')
        if re.search(r'[0-9_]', text):
            failures.append('digits_or_underscore')
        if normalize_text(text) in seen:
            failures.append('duplicate_utterance')
        elif candidate.planner_kind != 'rule' and is_near_duplicate(text, accepted_texts):
            # The offline rule planner is deliberately template-based; the
            # near-duplicate guard targets LLM one-word-swap clones.
            failures.append('near_duplicate_utterance')
        if candidate.target_phenomenon not in PHENOMENON_TYPES:
            failures.append('unknown_phenomenon')
        if not candidate.intent.strip():
            failures.append('missing_intent')
        if not candidate.covered_words:
            failures.append('missing_covered_words')
        if any(not re.search(rf'(?<!\w){re.escape(word)}(?!\w)', text, re.I)
               for word in candidate.covered_words):
            failures.append('covered_word_missing')
        if not failures:
            spec = SampleSpec(
                sample_id=candidate.candidate_id, batch_id='prompt-plan', language='en',
                domain=evidence['domain'], text_family_id=candidate.intent,
                condition_profile_id='clean', training_transcript=text, tts_input=text,
                speaker_id='planner', split='train', target_duration_range_sec=(2.0, 15.0),
                target_phenomenon=TargetPhenomenonSpec(candidate.target_phenomenon),
            )
            artifact = editor.edit(spec)
            report = verifier.verify(artifact, spec, policy)
            if report.status != 'accepted':
                failures.extend(report.failure_codes or ('text_verifier_rejected',))
        if failures:
            rejected.append(dict(candidate_id=candidate.candidate_id, text=text, failures=failures))
            continue
        seen.add(normalize_text(text))
        accepted_texts.append(text)
        accepted.append(candidate)
    covered = {word for candidate in accepted for word in candidate.covered_words}
    missing = sorted(target_words - covered)
    if missing:
        rejected.append(dict(candidate_id='coverage', text='', failures=['target_coverage_missing'],
                             missing_words=missing))
    return accepted, rejected


def filter_loopback(candidates, records, *, min_word_accuracy=0.95,
                    min_duration_sec=2.0, max_duration_sec=15.0):
    """Keep candidates whose TTS/ASR loopback transcribes accurately."""
    by_id = {str(record.get('candidate_id')): record for record in records}
    accepted, rejected = [], []
    for candidate in candidates:
        record = by_id.get(candidate.candidate_id)
        if record is None:
            rejected.append(dict(candidate_id=candidate.candidate_id, text=candidate.text,
                                 failures=['loopback_missing']))
            continue
        failures = []
        accuracy = record.get('word_accuracy')
        duration = record.get('duration_sec')
        if not isinstance(accuracy, (int, float)) or accuracy < min_word_accuracy:
            failures.append('loopback_word_accuracy')
        if not isinstance(duration, (int, float)) or not min_duration_sec <= duration <= max_duration_sec:
            failures.append('loopback_duration_out_of_range')
        loopback = {key: record.get(key) for key in
                    ('audio_path', 'audio_sha256', 'asr_transcript', 'word_accuracy', 'wer',
                     'duration_sec', 'seed', 'voice', 'verifier_model')}
        if failures:
            rejected.append(dict(candidate_id=candidate.candidate_id, text=candidate.text,
                                 failures=failures, loopback=loopback))
            continue
        accepted.append(replace(candidate, loopback=loopback))
    return accepted, rejected


def finalize_prompt_plan(evidence, planner_meta, candidates, *, loopback=None,
                         rejected=(), target=36):
    selected = list(candidates[:target])
    if len(selected) < target:
        raise ValueError(f'only {len(selected)} accepted prompt candidates, need {target}')
    plan = PromptPlan(
        evidence=evidence,
        evidence_sha256=content_hash(evidence),
        planner=dict(planner_meta),
        candidates=selected,
        rejected=list(rejected),
        loopback=dict(loopback or {}),
    )
    plan.plan_sha256 = content_hash({key: value for key, value in plan.to_dict().items()
                                     if key != 'plan_sha256'})
    return plan


def plan_prompt_candidates(evidence, config, policy, *, count):
    kind = str(config.get('type', 'rule')).lower()
    raw_path = None
    if kind == 'rule':
        planner = RulePromptPlanner()
    else:
        planner = LLMPromptPlanner(config)
        # Keep the raw assistant JSON next to the frozen plan so parse
        # failures and prompt iterations can be audited later.
        raw_path = Path(policy.output_root).expanduser() / 'prompt_responses.jsonl'
    candidates, meta = planner.plan(evidence, count, raw_path=raw_path)
    accepted, rejected = validate_candidates(candidates, evidence, policy)
    return accepted, rejected, meta


def load_planner_config(path):
    path = Path(path).expanduser()
    if not path.is_file():
        return {'type': 'rule'}
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('prompt planner config must be a JSON object')
    if data.get('type') == 'api' and data.get('api_key_file'):
        key = Path(str(data['api_key_file'])).expanduser()
        if not key.is_absolute():
            data['api_key_file'] = str((path.parent / key).resolve())
    data['_config_dir'] = str(path.parent)
    return data
