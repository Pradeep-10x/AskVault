"""Retrieval service: semantic, keyword and hybrid search with caching.

Fusion for hybrid search is performed with Reciprocal Rank Fusion over the two
independently-ranked lists returned by the search repository. Query embeddings
and final result sets are both cached in Redis with configurable TTLs.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.cache import RedisCache, get_cache
from app.core.enums import SearchType
from app.core.logging import get_logger
from app.embeddings.base import EmbeddingProvider
from app.embeddings.factory import get_embedding_provider
from app.models.project import Project
from app.repositories.search import RetrievedRow, SearchRepository
from app.schemas.search import SearchResult
from app.search.fusion import reciprocal_rank_fusion

logger = get_logger(__name__)


class SearchService:
    """Executes the configured retrieval strategy and returns ranked results."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        cache: RedisCache | None = None,
    ) -> None:
        self.session = session
        self.repo = SearchRepository(session)
        self.embedder = embedding_provider or get_embedding_provider()
        self.cache = cache or get_cache()

    # ------------------------------------------------------------- query embed
    async def embed_query_cached(self, query: str) -> list[float]:
        """Return the query embedding, using Redis as a write-through cache."""
        key = RedisCache.make_key("qemb", self.embedder.model_name, query)
        cached = await self.cache.get_json(key)
        if isinstance(cached, list):
            return cached
        vector = await self.embedder.embed_query(query)
        await self.cache.set_json(key, vector, settings.embedding_cache_ttl_seconds)
        return vector

    # ----------------------------------------------------------------- search
    async def search(
        self,
        project_id: uuid.UUID,
        query: str,
        *,
        search_type: SearchType = SearchType.HYBRID,
        top_k: int = settings.search_default_top_k,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> tuple[list[SearchResult], bool]:
        """Run a search. Returns ``(results, served_from_cache)``."""
        revision = await self.session.scalar(
            select(Project.index_revision).where(
                Project.id == project_id, Project.deleted_at.is_(None)
            )
        )
        if revision is None:
            return [], False
        cache_key = RedisCache.make_key(
            "search-v2",
            revision,
            self.embedder.model_name,
            settings.rrf_k,
            settings.hybrid_candidates,
            settings.hybrid_max_per_document,
            settings.reranker_model,
            project_id,
            search_type.value,
            top_k,
            sorted(str(d) for d in document_ids) if document_ids else "all",
            query,
        )
        cached = await self.cache.get_json(cache_key)
        if cached is not None:
            return [SearchResult(**item) for item in cached], True

        results = await self._dispatch(project_id, query, search_type, top_k, document_ids)

        await self.cache.set_json(
            cache_key,
            [r.model_dump(mode="json") for r in results],
            settings.cache_ttl_seconds,
        )
        return results, False

    async def _dispatch(
        self,
        project_id: uuid.UUID,
        query: str,
        search_type: SearchType,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None,
    ) -> list[SearchResult]:
        if search_type == SearchType.KEYWORD:
            rows = await self.repo.keyword_search(
                project_id, query, top_k=top_k, document_ids=document_ids
            )
            return [self._to_result(r, r.score) for r in rows]

        if search_type == SearchType.SEMANTIC:
            vector = await self.embed_query_cached(query)
            rows = await self.repo.semantic_search(
                project_id, vector, self.embedder.model_name, top_k=top_k, document_ids=document_ids
            )
            return [self._to_result(r, r.score) for r in rows]

        return await self._hybrid(project_id, query, top_k, document_ids)

    async def _hybrid(
        self,
        project_id: uuid.UUID,
        query: str,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None,
    ) -> list[SearchResult]:
        """Combine semantic and keyword rankings via RRF.

        Fusion uses a wider candidate pool than the requested result count.
        """
        candidates = max(top_k, settings.hybrid_candidates)
        vector = await self.embed_query_cached(query)
        semantic_rows = await self.repo.semantic_search(
            project_id,
            vector,
            self.embedder.model_name,
            top_k=candidates,
            document_ids=document_ids,
        )
        keyword_rows = await self.repo.keyword_search(
            project_id, query, top_k=candidates, document_ids=document_ids
        )

        semantic_ranked = [(row.chunk_id, row) for row in semantic_rows]
        keyword_ranked = [(row.chunk_id, row) for row in keyword_rows]

        fused = reciprocal_rank_fusion(
            [semantic_ranked, keyword_ranked],
            k=settings.rrf_k,
            top_k=max(top_k, 10) if settings.reranker_model else candidates,
        )
        semantic = {row.chunk_id: i for i, row in enumerate(semantic_rows, 1)}
        keyword = {row.chunk_id: i for i, row in enumerate(keyword_rows, 1)}
        results = []
        for item in fused:
            result = self._to_result(item.item, item.score)
            result.semantic_rank = semantic.get(result.chunk_id)
            result.keyword_rank = keyword.get(result.chunk_id)
            results.append(result)
        if settings.reranker_model and results:
            from asyncio import to_thread

            from app.search.rerank import rerank

            results = await to_thread(rerank, query, results, len(results))
        return diversify(results, top_k, settings.hybrid_max_per_document)

    @staticmethod
    def _to_result(row: RetrievedRow, score: float) -> SearchResult:
        return SearchResult(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            document_name=row.document_name,
            content=row.content,
            score=round(float(score), 6),
            chunk_index=row.chunk_index,
            version=row.version,
            location=row.location,
        )


def diversify(rows: list[SearchResult], top_k: int, per_document: int) -> list[SearchResult]:
    """Prefer distinct sources while filling any remaining slots by rank."""
    counts: dict[uuid.UUID, int] = {}
    selected, deferred = [], []
    for row in rows:
        count = counts.get(row.document_id, 0)
        if count < per_document:
            selected.append(row)
            counts[row.document_id] = count + 1
        else:
            deferred.append(row)
    return (selected + deferred)[:top_k]
