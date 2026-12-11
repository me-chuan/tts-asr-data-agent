"""Word-timed alignment adapters and critical-span localization."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import errno
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any, Protocol, TypeVar

from .audio import file_hash, read_wav
from .backends import _is_inline_command
from .errors import BackendInfraError
from .models import CriticalSpanSpec, canonical_span_text, content_hash, filler_preserving_tokens


@dataclass(frozen=True)
class WordAlignment:
    word: str
    start_sec: float
    end_sec: float
    score: float | None = None


@dataclass(frozen=True)
class SpanAlignment:
    span_id: str
    text: str
    start_sec: float
    end_sec: float
    matched: bool


class ForcedAlignerBackend(Protocol):
    is_mock: bool

    def runtime_metadata(self) -> dict[str, Any]: ...

    def align(self, audio_path: str, transcript: str, language: str = "en") -> list[WordAlignment]: ...


_T = TypeVar("_T")


def _finite(value: Any, name: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


class _JsonCommandBackend:
    """Common execution and provenance contract for JSON-emitting wrappers."""
    stage: str

    def __init__(self, command: list[str], timeout_sec: float = 120.0) -> None:
        if not isinstance(command, list) or not command or not all(isinstance(t, str) for t in command):
            raise ValueError("command must be a nonempty list of strings")
        self.command = [str(Path(command[0]).expanduser()) if command[0].startswith('~') else command[0], *command[1:]]
        self.timeout_sec = _finite(timeout_sec, "timeout_sec")
        if self.timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")

    @property
    def is_mock(self) -> bool:
        return _is_inline_command(self.command)

    def runtime_metadata(self) -> dict[str, Any]:
        files = {}
        for i, token in enumerate(self.command):
            path = Path((shutil.which(token) or token) if i == 0 else token)
            try:
                if path.is_file():
                    files[str(i)] = file_hash(str(path))
            except OSError as error:
                if error.errno != errno.ENAMETOOLONG:
                    raise BackendInfraError(str(error), stage=self.stage) from error
        return {"adapter": type(self).__name__, "is_mock": self.is_mock,
                "digest": content_hash([self.command, files]), "file_digests": files,
                "timeout_sec": self.timeout_sec}

    def _run(self, decode: Callable[[dict[str, Any]], _T], *args: str) -> _T:
        try:
            result = subprocess.run([*self.command, *args], check=True, stdout=subprocess.PIPE,
                                    timeout=self.timeout_sec)
            payload = json.loads(result.stdout)
            if not isinstance(payload, dict):
                raise ValueError("expected a JSON object")
            return decode(payload)
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, OverflowError) as error:
            raise BackendInfraError(f"{self.stage}: {error}", stage=self.stage) from error


def _decode_words(payload: dict[str, Any]) -> list[WordAlignment]:
    items = payload["words"]
    if not isinstance(items, list):
        raise ValueError("words must be an array")
    words = []
    for item in items:
        word = item["word"]
        start = _finite(item["start_sec"], "start_sec")
        end = _finite(item["end_sec"], "end_sec")
        if not isinstance(word, str) or not word.strip() or not 0 <= start <= end:
            raise ValueError("invalid aligned word or time window")
        score = item.get("score")
        words.append(WordAlignment(word, start, end, None if score is None else _finite(score, "score")))
    return words


class CommandForcedAlignerBackend(_JsonCommandBackend):
    stage = "forced_aligner"

    def align(self, audio_path: str, transcript: str, language: str = "en") -> list[WordAlignment]:
        return self._run(_decode_words, audio_path, transcript, language)


class MockForcedAlignerBackend:
    """Test fixture: scripted by audio path or transcript, otherwise uniform timing."""
    is_mock = True

    def __init__(self, alignments: dict[str, Sequence[WordAlignment]] | None = None) -> None:
        self.alignments = dict(alignments or {})

    def runtime_metadata(self) -> dict[str, Any]:
        return {"adapter": type(self).__name__, "is_mock": True, "digest": content_hash("mock-forced-aligner-v1")}

    def align(self, audio_path: str, transcript: str, language: str = "en") -> list[WordAlignment]:
        for key in (audio_path, transcript):
            if key in self.alignments:
                return list(self.alignments[key])
        words = transcript.split()
        duration = read_wav(str(audio_path)).duration_sec
        return [WordAlignment(word, i * duration / len(words), (i + 1) * duration / len(words))
                for i, word in enumerate(words)]


def locate_critical_spans(words: Sequence[WordAlignment], critical_spans: Sequence[CriticalSpanSpec],
                          language: str = "en", phenomenon_type: str | None = None) -> list[SpanAlignment]:
    result = []
    used_positions: set[int] = set()
    for span in critical_spans:
        def normalize(text: str) -> str:
            if span.category == "disfluency" or phenomenon_type == "disfluency_spoken":
                return " ".join(filler_preserving_tokens(text))
            return canonical_span_text(text, language)

        accepted = {normalize(form) for form in span.accepted_spoken_forms} - {""}
        for start in range(len(words)):
            if start in used_positions or not normalize(words[start].word):
                continue
            for end in range(start, len(words)):
                if end in used_positions:
                    # Later windows from this start would overlap as well.
                    break
                phrase = " ".join(w.word for w in words[start:end + 1])
                if normalize(phrase) in accepted:
                    result.append(SpanAlignment(span.span_id, phrase, words[start].start_sec, words[end].end_sec, True))
                    used_positions.update(range(start, end + 1))
                    break
            if start in used_positions:
                break
        else:
            result.append(SpanAlignment(span.span_id, span.canonical_written, 0.0, 0.0, False))
    return result
