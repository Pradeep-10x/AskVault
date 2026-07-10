"""Chunk repository."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import delete, select

from app.models.chunk import Chunk
from app.repositories.base import BaseRepository


class ChunkRepository(BaseRepository[Chunk]):
    """Data access for :class:`Chunk`."""

    model = Chunk

    async def bulk_add(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        """Insert many chunks in a single flush."""
        self.session.add_all(list(chunks))
        await self.session.flush()
        return list(chunks)

    async def delete_for_document(self, document_id: uuid.UUID) -> int:
        """Remove all chunks (and cascaded embeddings) for a document."""
        stmt = delete(Chunk).where(Chunk.document_id == document_id)
        result = await self.session.execute(stmt)
        return result.rowcount or 0

    async def get_many(self, chunk_ids: Sequence[uuid.UUID]) -> list[Chunk]:
        """Fetch chunks by a list of ids, preserving no particular order."""
        if not chunk_ids:
            return []
        stmt = select(Chunk).where(Chunk.id.in_(list(chunk_ids)))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count_for_document(self, document_id: uuid.UUID) -> int:
        return await self.count(filters={"document_id": document_id})
