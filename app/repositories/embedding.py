"""Embedding repository."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import delete

from app.models.embedding import Embedding
from app.repositories.base import BaseRepository


class EmbeddingRepository(BaseRepository[Embedding]):
    """Data access for :class:`Embedding` vectors."""

    model = Embedding

    async def bulk_add(self, embeddings: Sequence[Embedding]) -> list[Embedding]:
        """Insert many embeddings in a single flush."""
        self.session.add_all(list(embeddings))
        await self.session.flush()
        return list(embeddings)

    async def delete_for_document_chunks(self, chunk_ids: Sequence[uuid.UUID]) -> int:
        """Delete embeddings tied to the given chunks."""
        if not chunk_ids:
            return 0
        stmt = delete(Embedding).where(Embedding.chunk_id.in_(list(chunk_ids)))
        result = await self.session.execute(stmt)
        return result.rowcount or 0
