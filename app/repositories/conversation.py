"""Conversation repository."""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.models.conversation import Conversation
from app.repositories.base import BaseRepository


class ConversationRepository(BaseRepository[Conversation]):
    """Data access for :class:`Conversation`."""

    model = Conversation

    async def get_with_messages(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Conversation | None:
        """Fetch a conversation and eagerly load its ordered messages."""
        stmt = (
            self._base_select()
            .where(Conversation.id == conversation_id, Conversation.user_id == user_id)
            .options(selectinload(Conversation.messages))
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_owned(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Conversation | None:
        """Fetch a conversation owned by the user (without messages)."""
        stmt = self._base_select().where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_for_user(
        self,
        user_id: uuid.UUID,
        project_id: uuid.UUID | None = None,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> list[Conversation]:
        """List a user's conversations, optionally within a project."""
        stmt = self._base_select().where(Conversation.user_id == user_id)
        if project_id is not None:
            stmt = stmt.where(Conversation.project_id == project_id)
        stmt = stmt.order_by(Conversation.updated_at.desc()).limit(limit).offset(offset)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
