"""Service tests for the hybrid search fusion logic.

The genuine :class:`SearchService` is exercised with a stubbed search repository
and the fake embedder/cache, so the fusion + caching behaviour is verified
without a database.
"""

from __future__ import annotations

import uuid

import pytest

from app.core.enums import SearchType
from app.repositories.search import RetrievedRow
from app.services.search_service import SearchService
from tests.fakes import FakeCache, FakeEmbeddingProvider

pytestmark = pytest.mark.unit


class StubSearchRepo:
    """Returns predetermined rows for semantic/keyword queries."""

    def __init__(self, semantic: list[RetrievedRow], keyword: list[RetrievedRow]) -> None:
        self._semantic = semantic
        self._keyword = keyword
        self.semantic_calls = 0
        self.keyword_calls = 0

    async def semantic_search(self, *args, **kwargs) -> list[RetrievedRow]:
        self.semantic_calls += 1
        return self._semantic

    async def keyword_search(self, *args, **kwargs) -> list[RetrievedRow]:
        self.keyword_calls += 1
        return self._keyword


def _row(name: str, idx: int) -> RetrievedRow:
    return RetrievedRow(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_name=name,
        content=f"content {name}",
        chunk_index=idx,
        score=1.0 / (idx + 1),
    )


def _make_service(repo: StubSearchRepo) -> SearchService:
    service = SearchService.__new__(SearchService)
    from unittest.mock import AsyncMock
    service.session = AsyncMock()
    service.session.scalar.return_value = 0
    service.repo = repo  # type: ignore[attr-defined]
    service.embedder = FakeEmbeddingProvider()  # type: ignore[attr-defined]
    service.cache = FakeCache()  # type: ignore[attr-defined]
    return service


@pytest.mark.asyncio
async def test_semantic_search_returns_repo_rows() -> None:
    rows = [_row("a", 0), _row("b", 1)]
    repo = StubSearchRepo(rows, [])
    service = _make_service(repo)

    results, cached = await service.search(
        uuid.uuid4(), "query", search_type=SearchType.SEMANTIC, top_k=5
    )
    assert not cached
    assert len(results) == 2
    assert repo.semantic_calls == 1
    assert repo.keyword_calls == 0


@pytest.mark.asyncio
async def test_hybrid_uses_both_and_fuses() -> None:
    shared = _row("shared", 0)
    semantic = [shared, _row("s1", 1)]
    keyword = [shared, _row("k1", 1)]
    repo = StubSearchRepo(semantic, keyword)
    service = _make_service(repo)

    results, _ = await service.search(
        uuid.uuid4(), "query", search_type=SearchType.HYBRID, top_k=5
    )
    assert repo.semantic_calls == 1
    assert repo.keyword_calls == 1
    # The shared chunk appears in both lists and must rank first after RRF.
    assert results[0].chunk_id == shared.chunk_id


@pytest.mark.asyncio
async def test_results_are_cached_on_second_call() -> None:
    rows = [_row("a", 0)]
    repo = StubSearchRepo(rows, [])
    service = _make_service(repo)
    project_id = uuid.uuid4()

    _, cached_first = await service.search(
        project_id, "q", search_type=SearchType.SEMANTIC, top_k=3
    )
    _, cached_second = await service.search(
        project_id, "q", search_type=SearchType.SEMANTIC, top_k=3
    )
    assert cached_first is False
    assert cached_second is True
    # Repo hit only once; the second call was served from cache.
    assert repo.semantic_calls == 1


@pytest.mark.asyncio
async def test_removed_passage_is_not_returned_from_warm_cache() -> None:
    repo = StubSearchRepo([_row("removed", 0)], [])
    service = _make_service(repo)
    project = uuid.uuid4()
    await service.search(project, "same question")
    service.session.scalar.return_value = 1
    repo._semantic = []
    assert await service.search(project, "same question") == ([], False)


@pytest.mark.asyncio
async def test_candidate_rank_survives_fusion():
    shared = _row("shared", 1)
    service = _make_service(StubSearchRepo([_row("a", 0), shared], [shared]))
    results, _ = await service.search(uuid.uuid4(), "q", top_k=1)
    assert [(r.semantic_rank, r.keyword_rank) for r in results] == [(2, 1)]


@pytest.mark.asyncio
async def test_hybrid_prefers_another_document_when_top_passages_overlap():
    primary = uuid.uuid4()
    rows = [_row("primary", i) for i in range(3)]
    for row in rows:
        row.document_id = primary
    other = _row("other", 3)
    service = _make_service(StubSearchRepo([*rows, other], []))
    results, _ = await service.search(uuid.uuid4(), "question", top_k=3)
    assert [result.document_name for result in results] == ["primary", "primary", "other"]
