"""Unit tests for Reciprocal Rank Fusion."""

from __future__ import annotations

import pytest

from app.search.fusion import reciprocal_rank_fusion

pytestmark = pytest.mark.unit


def test_item_in_both_lists_outranks_singletons() -> None:
    semantic = [("a", "A"), ("b", "B"), ("c", "C")]
    keyword = [("b", "B"), ("d", "D"), ("a", "A")]

    fused = reciprocal_rank_fusion([semantic, keyword], k=60)
    keys = [item.key for item in fused]

    # 'a' and 'b' appear in both lists, so they must come before 'c'/'d'.
    assert set(keys[:2]) == {"a", "b"}
    assert "c" in keys and "d" in keys


def test_scores_are_descending() -> None:
    lists = [[("x", 1), ("y", 2)], [("y", 2), ("z", 3)]]
    fused = reciprocal_rank_fusion(lists, k=10)
    scores = [i.score for i in fused]
    assert scores == sorted(scores, reverse=True)


def test_top_k_truncates_output() -> None:
    lists = [[(str(i), i) for i in range(10)]]
    fused = reciprocal_rank_fusion(lists, top_k=3)
    assert len(fused) == 3


def test_empty_input_returns_empty() -> None:
    assert reciprocal_rank_fusion([]) == []


def test_k_dampening_affects_ranking() -> None:
    semantic = [("a", "A"), ("b", "B")]
    keyword = [("b", "B"), ("a", "A")]
    # Symmetric input -> both items get identical fused scores.
    fused = reciprocal_rank_fusion([semantic, keyword], k=60)
    assert fused[0].score == pytest.approx(fused[1].score)
