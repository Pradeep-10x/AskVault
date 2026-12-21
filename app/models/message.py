"""Message model — a single turn in a conversation with source citations."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import BigInteger, Boolean, Enum, ForeignKey, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.enums import MessageRole
from app.db.base import Base, TimestampMixin, UUIDMixin

if TYPE_CHECKING:
    from app.models.conversation import Conversation


class Message(UUIDMixin, TimestampMixin, Base):
    """A user or assistant message.

    Assistant messages persist their retrieved sources in ``citations`` as a
    list of ``{"chunk_id", "document_id", "document_name", "score"}`` objects so
    the exact evidence behind an answer can be replayed later.
    """

    __tablename__ = "messages"

    conversation_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    sequence: Mapped[int] = mapped_column(BigInteger)
    unsupported: Mapped[bool] = mapped_column(Boolean, server_default="false")
    role: Mapped[MessageRole] = mapped_column(
        Enum(MessageRole, name="message_role", native_enum=False, length=32),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        default=list,
        nullable=False,
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages", lazy="noload")

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<Message id={self.id} role={self.role.value} conv={self.conversation_id}>"

# commit 4: the data model — 8 tables that make the world go round

# commit 4: the data model — 8 tables that make the world go round
