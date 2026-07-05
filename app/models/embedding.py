"""Embedding model — the pgvector-backed vector for a chunk.

Kept in a dedicated table (1:1 with :class:`Chunk`) so the HNSW vector index and
its maintenance cost are isolated from the chunk content table.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from pgvector.sqlalchemy import Vector
from sqlalchemy import ForeignKey, Index, String
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import settings
from app.db.base import Base, TimestampMixin, UUIDMixin

if TYPE_CHECKING:
    from app.models.chunk import Chunk


class Embedding(UUIDMixin, TimestampMixin, Base):
    """A dense vector representation of a chunk produced by the embedding model."""

    __tablename__ = "embeddings"
    __table_args__ = (
        # Approximate nearest-neighbour index using cosine distance.
        Index(
            "ix_embeddings_vector_hnsw",
            "vector",
            postgresql_using="hnsw",
            postgresql_ops={"vector": "vector_cosine_ops"},
        ),
    )

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    project_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )

    # The vector dimension is fixed by the configured embedding model.
    vector: Mapped[list[float]] = mapped_column(
        Vector(settings.embedding_dimension),
        nullable=False,
    )
    model: Mapped[str] = mapped_column(String(255), nullable=False)

    chunk: Mapped[Chunk] = relationship(back_populates="embedding", lazy="noload")

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<Embedding id={self.id} chunk_id={self.chunk_id} model={self.model!r}>"

# commit 4: the data model — 8 tables that make the world go round

# commit 4: the data model — 8 tables that make the world go round
