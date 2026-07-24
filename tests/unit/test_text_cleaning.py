"""Unit tests for text cleaning."""

from __future__ import annotations

import pytest

from app.utils.text_cleaning import clean_text, estimate_tokens

pytestmark = pytest.mark.unit


def test_collapses_whitespace_and_newlines() -> None:
    raw = "Hello   world\r\n\r\n\r\n\r\nGoodbye \t world"
    cleaned = clean_text(raw)
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned
    assert cleaned.startswith("Hello world")


def test_strips_control_characters() -> None:
    assert "\x00" not in clean_text("bad\x00text")


def test_empty_input() -> None:
    assert clean_text("") == ""


def test_estimate_tokens_positive() -> None:
    assert estimate_tokens("abcd" * 10) >= 1
    assert estimate_tokens("") == 1
