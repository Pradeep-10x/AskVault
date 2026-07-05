"""Conversation model — a chat thread scoped to a project."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, Index, String
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, SoftDeleteMixin, TimestampMixin, UUIDMixin

if TYPE_CHECKING:
    from app.models.message import Message
    from app.models.project import Project
    from app.models.user import User


class Conversation(UUIDMixin, TimestampMixin, SoftDeleteMixin, Base):
    """A stored chat session accumulating user and assistant messages."""

    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conversations_project_id_user_id", "project_id", "user_id"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    title: Mapped[str] = mapped_column(String(512), default="New conversation", nullable=False)

    # ------------------------------------------------------------ relations
    project: Mapped[Project] = relationship(back_populates="conversations", lazy="noload")
    user: Mapped[User] = relationship(back_populates="conversations", lazy="noload")
    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
        lazy="noload",
    )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<Conversation id={self.id} project_id={self.project_id} title={self.title!r}>"

# commit 4: the data model — 8 tables that make the world go round

# commit 4: the data model — 8 tables that make the world go round
