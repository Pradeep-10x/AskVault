"""Message repository."""

from __future__ import annotations

import uuid

from sqlalchemy import select

from app.models.message import Message
from app.repositories.base import BaseRepository


class MessageRepository(BaseRepository[Message]):
    """Data access for :class:`Message`."""

    model = Message

    async def list_for_conversation(
        self,
        conversation_id: uuid.UUID,
        *,
        limit: int = 100,
    ) -> list[Message]:
        """Return a conversation's messages in chronological order."""
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def recent_history(
        self,
        conversation_id: uuid.UUID,
        *,
        limit: int = 10,
    ) -> list[Message]:
        """Return the most recent messages (chronological) for prompt context."""
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        messages = list(result.scalars().all())
        messages.reverse()
        return messages
