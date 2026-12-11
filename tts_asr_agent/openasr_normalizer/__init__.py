"""Vendored OpenASR leaderboard normalizers used by this project.

Only the English normalizer is vendored here.  The upstream package exports
additional language and model metadata modules that are not part of this
project's pinned dependency surface.
"""

from .normalizer import EnglishTextNormalizer

__all__ = ["EnglishTextNormalizer"]

