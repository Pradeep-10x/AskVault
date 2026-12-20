"""Text chunking strategies.

Two configurable strategies are provided:

* **fixed**    — character windows of ``chunk_size`` with ``chunk_overlap``.
* **recursive** — splits on progressively finer separators (paragraphs →
  sentences → words) so chunks respect natural boundaries while staying under
  the size budget. This is the default and generally yields better retrieval.

Both are pure functions of their inputs, making them straightforward to unit
test without any infrastructure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import ChunkStrategy, settings
from app.utils.text_cleaning import estimate_tokens

# Ordered from coarsest to finest boundary.
_RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(slots=True)
class TextChunk:
    """A produced chunk with its ordinal index and token estimate."""

    index: int
    content: str
    token_count: int
    location: dict | None = None


def chunk_text(
    text: str,
    *,
    strategy: ChunkStrategy | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split cleaned text into chunks using the configured strategy."""
    strategy = strategy or settings.chunk_strategy
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    if not text or not text.strip():
        return []
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if strategy == ChunkStrategy.FIXED:
        pieces = _fixed_chunks(text, size, overlap)
    else:
        pieces = _recursive_chunks(text, size, overlap)

    return [
        TextChunk(index=i, content=piece, token_count=estimate_tokens(piece))
        for i, piece in enumerate(pieces)
    ]


def _fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Sliding character window with overlap."""
    chunks: list[str] = []
    step = size - overlap
    start = 0
    length = len(text)
    while start < length:
        end = min(start + size, length)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == length:
            break
        start += step
    return chunks


def _recursive_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Recursively split on separators, then pack pieces into sized windows."""
    splits = _split_recursive(text, _RECURSIVE_SEPARATORS, size)
    return _merge_splits(splits, size, overlap)


def _split_recursive(text: str, separators: list[str], size: int) -> list[str]:
    """Break text into atomic pieces no larger than ``size`` where possible."""
    if len(text) <= size:
        return [text]

    separator = separators[0]
    remaining = separators[1:]

    if separator == "":
        # Final fallback: hard character split.
        return [text[i : i + size] for i in range(0, len(text), size)]

    parts = _SENTENCE_SPLIT.split(text) if separator == ". " else text.split(separator)

    pieces: list[str] = []
    for part in parts:
        if not part:
            continue
        segment = part if separator == ". " else part
        if len(segment) <= size:
            pieces.append(segment)
        elif remaining:
            pieces.extend(_split_recursive(segment, remaining, size))
        else:
            pieces.extend(segment[i : i + size] for i in range(0, len(segment), size))
    return pieces


def _merge_splits(splits: list[str], size: int, overlap: int) -> list[str]:
    """Greedily pack atomic splits into chunks close to ``size`` with overlap."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for split in splits:
        piece = split.strip()
        if not piece:
            continue
        addition = len(piece) + 1
        if current_len + addition > size and current:
            chunks.append(" ".join(current).strip())
            # Seed the next chunk with a tail overlap for context continuity.
            current, current_len = _carry_overlap(current, overlap)
        current.append(piece)
        current_len += addition

    if current:
        chunks.append(" ".join(current).strip())

    return [c for c in chunks if c]


def _carry_overlap(current: list[str], overlap: int) -> tuple[list[str], int]:
    """Return the trailing pieces of ``current`` whose length is within overlap."""
    if overlap <= 0:
        return [], 0
    carried: list[str] = []
    length = 0
    for piece in reversed(current):
        if length + len(piece) + 1 > overlap:
            break
        carried.insert(0, piece)
        length += len(piece) + 1
    return carried, length


def source_chunks(pages, fits=None) -> list[TextChunk]:
    """Offsets refer to the cleaned page, numbered from one for PDFs."""
    from app.utils.text_cleaning import clean_text

    chunks = []
    for page, raw in pages:
        text = clean_text(raw)
        start = 0
        while start < len(text):
            end = min(len(text), start + settings.chunk_size)
            if end < len(text) and settings.chunk_strategy != ChunkStrategy.FIXED:
                for separator in ("\n\n", "\n", ". ", " "):
                    boundary = text.rfind(separator, start + (end-start)//2, end)
                    if boundary > start:
                        end = boundary + len(separator)
                        break
            while fits and not fits(text[start:end]):
                if end - start <= 1:
                    raise ValueError("Embedding model cannot encode a single character")
                end = start + (end - start) // 2
            content = text[start:end]
            if content.strip():
                headings = re.findall(r"^#{1,6} (.+)$", text[:end], re.M)
                location = {"page": page, "start": start, "end": end,
                            "section": headings[-1][:160] if headings else None}
                chunks.append(TextChunk(len(chunks), content, estimate_tokens(content), location))
            if end == len(text):
                break
            start = end - min(settings.chunk_overlap, (end - start) // 2)
    return chunks
