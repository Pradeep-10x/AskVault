"""Project model. Projects are the top-level tenant boundary owned by a user."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, SoftDeleteMixin, TimestampMixin, UUIDMixin

if TYPE_CHECKING:
    from app.models.conversation import Conversation
    from app.models.document import Document
    from app.models.user import User


class Project(UUIDMixin, TimestampMixin, SoftDeleteMixin, Base):
    """A container for documents, chats and their derived embeddings."""

    __tablename__ = "projects"
    __table_args__ = (
        # A user cannot have two active projects with the same name.
        UniqueConstraint("owner_id", "name", name="uq_projects_owner_id_name"),
    )

    owner_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    index_revision: Mapped[int] = mapped_column(BigInteger, server_default="0")
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    # ------------------------------------------------------------ relations
    owner: Mapped[User] = relationship(back_populates="projects", lazy="noload")
    documents: Mapped[list[Document]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        lazy="noload",
    )
    conversations: Mapped[list[Conversation]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        lazy="noload",
    )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<Project id={self.id} name={self.name!r} owner_id={self.owner_id}>"

# commit 4: the data model — 8 tables that make the world go round

# commit 4: the data model — 8 tables that make the world go round
