"""Text normalisation applied before chunking.

Removes control characters, collapses excessive whitespace and normalises
newlines while preserving paragraph structure (double newlines) that the
recursive chunker relies on.
"""

from __future__ import annotations

import re
import unicodedata

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")


def clean_text(raw: str) -> str:
    """Return normalised, whitespace-collapsed text."""
    if not raw:
        return ""
    text = unicodedata.normalize("NFKC", raw)
    text = _CONTROL_CHARS.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _TRAILING_SPACE.sub("\n", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) used for metadata only."""
    return max(1, len(text) // 4)
