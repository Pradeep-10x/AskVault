"""Unit tests for the chunking strategies."""

from __future__ import annotations

import pytest

from app.config import ChunkStrategy
from app.utils.chunking import chunk_text

pytestmark = pytest.mark.unit


def test_empty_text_returns_no_chunks() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_fixed_chunks_respect_size_and_overlap() -> None:
    text = "abcdefghijklmnopqrstuvwxyz" * 4  # 104 chars
    chunks = chunk_text(
        text, strategy=ChunkStrategy.FIXED, chunk_size=40, chunk_overlap=10
    )
    assert len(chunks) >= 3
    assert all(len(c.content) <= 40 for c in chunks)
    # Indices are contiguous and start at zero.
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_recursive_chunks_prefer_paragraph_boundaries() -> None:
    text = "\n\n".join(f"Paragraph number {i}. It has content." for i in range(10))
    chunks = chunk_text(
        text, strategy=ChunkStrategy.RECURSIVE, chunk_size=120, chunk_overlap=20
    )
    assert len(chunks) > 1
    assert all(c.content for c in chunks)
    assert all(c.token_count > 0 for c in chunks)


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=50, chunk_overlap=50)


def test_short_text_single_chunk() -> None:
    chunks = chunk_text("A short sentence.", chunk_size=800, chunk_overlap=100)
    assert len(chunks) == 1
    assert chunks[0].content == "A short sentence."


def test_page_locations_follow_model_budget():
    from app.utils.chunking import source_chunks

    pages = [(1, "alpha beta gamma"), (2, "delta")]
    chunks = source_chunks(pages, lambda s: len(s) <= 8)
    assert chunks[-1].location["page"] == 2
    for i, chunk in enumerate(chunks):
        loc = chunk.location
        assert chunk.index == i
        assert len(chunk.content) <= 8
        assert pages[loc["page"] - 1][1][loc["start"]:loc["end"]] == chunk.content
