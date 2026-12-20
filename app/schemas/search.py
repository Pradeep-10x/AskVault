"""Search schemas."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field, model_validator

from app.config import settings
from app.core.enums import SearchType


class SearchRequest(BaseModel):
    """A retrieval query against a project's indexed chunks."""

    project_id: uuid.UUID
    query: str = Field(min_length=1, max_length=4000)
    search_type: SearchType = SearchType.HYBRID
    top_k: int = Field(default=settings.search_default_top_k, ge=1)
    document_ids: list[uuid.UUID] | None = Field(
        default=None,
        description="Optional filter restricting results to these documents",
    )

    @model_validator(mode="after")
    def _clamp_top_k(self) -> SearchRequest:
        if self.top_k > settings.search_max_top_k:
            self.top_k = settings.search_max_top_k
        return self


class SearchResult(BaseModel):
    """A single retrieved chunk with its relevance score and provenance."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    content: str
    score: float
    location: dict | None = None
    version: int = 1
    chunk_index: int
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    """Ordered list of results for a query."""

    query: str
    search_type: SearchType
    results: list[SearchResult]
    count: int
    cached: bool = False
    duration_ms: float = 0
