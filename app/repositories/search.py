"""Retrieval repository.

Implements the three retrieval primitives directly in PostgreSQL:

* **semantic** — pgvector cosine distance (``<=>``) against chunk embeddings;
* **keyword** — full text search using the generated ``content_tsv`` column and
  ``ts_rank_cd``;

The hybrid fusion (Reciprocal Rank Fusion) is performed in Python by the search
*service* so the ranking algorithm is unit-testable without a database.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(slots=True)
class RetrievedRow:
    """A raw ranked row returned by a retrieval query."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    content: str
    chunk_index: int
    score: float
    location: dict | None = None
    version: int = 1


class SearchRepository:
    """Executes the low-level semantic and keyword SQL queries."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def semantic_search(
        self,
        project_id: uuid.UUID,
        query_vector: Sequence[float],
        model: str,
        *,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RetrievedRow]:
        """Nearest-neighbour search by cosine distance.

        ``score`` is the cosine *similarity* (1 - distance) so that higher is
        always better, consistent with the keyword ranker.
        """
        vector_literal = "[" + ",".join(str(float(v)) for v in query_vector) + "]"

        sql = """
            SELECT
                c.id            AS chunk_id,
                c.document_id   AS document_id,
                d.filename      AS document_name,
                c.content       AS content,
                c.location, d.version,
                c.chunk_index   AS chunk_index,
                1 - (e.vector <=> CAST(:qvec AS vector)) AS score
            FROM embeddings e
            JOIN chunks c    ON c.id = e.chunk_id
            JOIN documents d ON d.id = c.document_id
            WHERE e.project_id = :project_id
              AND e.model = :model
              AND d.deleted_at IS NULL
              {doc_filter}
            ORDER BY e.vector <=> CAST(:qvec AS vector) ASC
            LIMIT :top_k
        """
        return await self._execute(sql, project_id, vector_literal, model, top_k, document_ids)

    async def keyword_search(
        self,
        project_id: uuid.UUID,
        query: str,
        *,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RetrievedRow]:
        """Full text search using ``plainto_tsquery`` and ``ts_rank_cd``."""
        sql = """
            SELECT
                c.id          AS chunk_id,
                c.document_id AS document_id,
                d.filename    AS document_name,
                c.content     AS content,
                c.location, d.version,
                c.chunk_index AS chunk_index,
                ts_rank_cd(c.content_tsv, plainto_tsquery('english', :query)) AS score
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.project_id = :project_id
              AND d.deleted_at IS NULL
              AND c.content_tsv @@ plainto_tsquery('english', :query)
              {doc_filter}
            ORDER BY score DESC
            LIMIT :top_k
        """
        doc_filter, params = self._doc_filter(document_ids)
        stmt = text(sql.format(doc_filter=doc_filter)).bindparams(
            bindparam("query", value=query),
            bindparam("project_id", value=project_id),
            bindparam("top_k", value=top_k),
            *params,
        )
        result = await self.session.execute(stmt)
        return [self._row(r) for r in result.mappings().all()]

    # ------------------------------------------------------------- helpers
    async def _execute(
        self,
        sql: str,
        project_id: uuid.UUID,
        vector_literal: str,
        model: str,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None,
    ) -> list[RetrievedRow]:
        doc_filter, params = self._doc_filter(document_ids)
        stmt = text(sql.format(doc_filter=doc_filter)).bindparams(
            bindparam("qvec", value=vector_literal),
            bindparam("model", value=model),
            bindparam("project_id", value=project_id),
            bindparam("top_k", value=top_k),
            *params,
        )
        result = await self.session.execute(stmt)
        return [self._row(r) for r in result.mappings().all()]

    @staticmethod
    def _doc_filter(
        document_ids: Sequence[uuid.UUID] | None,
    ) -> tuple[str, list[bindparam]]:
        """Build an optional ``document_id IN (...)`` clause safely."""
        if not document_ids:
            return "", []
        clause = "AND c.document_id IN :document_ids"
        param = bindparam("document_ids", value=tuple(document_ids), expanding=True)
        return clause, [param]

    @staticmethod
    def _row(mapping: dict) -> RetrievedRow:
        return RetrievedRow(
            chunk_id=mapping["chunk_id"],
            document_id=mapping["document_id"],
            document_name=mapping["document_name"],
            content=mapping["content"],
            location=mapping["location"],
            version=mapping["version"],
            chunk_index=mapping["chunk_index"],
            score=float(mapping["score"]) if mapping["score"] is not None else 0.0,
        )
