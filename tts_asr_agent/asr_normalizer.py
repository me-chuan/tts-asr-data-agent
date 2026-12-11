"""ASR scoring normalization with a pinned OpenASR implementation."""

from __future__ import annotations

from .openasr_normalizer.normalizer import EnglishTextNormalizer


OPEN_ASR_NORMALIZER_VERSION = (
    "open_asr_leaderboard:c4696193a333f7948cb113dc93bb54f661bd9a0b"
)

_ENGLISH_NORMALIZER = EnglishTextNormalizer()


def normalize_for_asr_scoring(text: str, language: str = "en") -> str:
    """Normalize a transcript using the pinned OpenASR leaderboard method.

    The vendored implementation is English-specific.  Refusing other
    languages prevents silently applying English spelling and number rules to
    an unsupported transcript.
    """

    if not isinstance(text, str):
        raise TypeError("transcript must be a string")
    language_code = (language or "").split("-", 1)[0].casefold()
    if language_code != "en":
        raise ValueError(f"unsupported_asr_normalizer_language: {language}")
    return _ENGLISH_NORMALIZER(text).strip()
