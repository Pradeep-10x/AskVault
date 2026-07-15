"""Reciprocal Rank Fusion (RRF) for hybrid search.

RRF combines multiple ranked lists without needing to reconcile incomparable
scores (cosine similarity vs. ts_rank). Each item receives a score of
``sum(1 / (k + rank))`` over the lists it appears in, where ``rank`` is 1-based.
This is robust, parameter-light and the de-facto standard for hybrid retrieval.

Reference: Cormack, Clarke & Buettcher (2009).
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class RankedItem(Generic[T]):
    """An item paired with its fused RRF score."""

    key: Hashable
    item: T
    score: float


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[tuple[Hashable, T]]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[RankedItem[T]]:
    """Fuse several ranked lists into one using RRF.

    Args:
        ranked_lists: Each inner sequence is an ordered list of ``(key, item)``
            tuples, best result first. ``key`` deduplicates the same item
            appearing across lists (e.g. chunk id).
        k: RRF dampening constant; larger values reduce the influence of the top
            ranks. 60 is the canonical default.
        top_k: Optionally truncate the fused output.

    Returns:
        Items ordered by descending fused score.
    """
    scores: dict[Hashable, float] = {}
    items: dict[Hashable, T] = {}

    for ranked in ranked_lists:
        for rank, (key, item) in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            # First occurrence wins for the stored payload.
            items.setdefault(key, item)

    fused = [RankedItem(key=key, item=items[key], score=score) for key, score in scores.items()]
    fused.sort(key=lambda ri: ri.score, reverse=True)

    if top_k is not None:
        return fused[:top_k]
    return fused
