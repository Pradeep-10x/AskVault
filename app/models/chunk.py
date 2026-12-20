"""Chunk model — a contiguous span of cleaned document text.

The chunk carries a generated PostgreSQL ``tsvector`` column used for keyword
(full-text) search, while its embedding lives in a 1:1 :class:`Embedding` row so
the vector index stays isolated from the transactional chunk table.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import JSON
from sqlalchemy import Computed, ForeignKey, Index, Integer, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import TSVECTOR, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDMixin

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.embedding import Embedding


class Chunk(UUIDMixin, TimestampMixin, Base):
    """A retrievable unit of text derived from a document."""

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_chunks_document_id_chunk_index"),
        # GIN index backing PostgreSQL full text search over the generated tsvector.
        Index("ix_chunks_content_tsv", "content_tsv", postgresql_using="gin"),
        Index("ix_chunks_project_id_document_id", "project_id", "document_id"),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    # Denormalised project id: keeps search queries single-table and lets us
    # filter by project without joining through documents.
    project_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )

    location: Mapped[dict | None] = mapped_column(JSON)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Generated column maintained by PostgreSQL for full text search.
    content_tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', content)", persisted=True),
        nullable=False,
    )

    # ------------------------------------------------------------ relations
    document: Mapped[Document] = relationship(back_populates="chunks", lazy="noload")
    embedding: Mapped[Embedding | None] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
        uselist=False,
        lazy="noload",
    )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<Chunk id={self.id} document_id={self.document_id} index={self.chunk_index}>"

# commit 4: the data model — 8 tables that make the world go round

# commit 4: the data model — 8 tables that make the world go round
