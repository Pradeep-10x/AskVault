"""Chat schemas."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from app.config import settings
from app.core.enums import MessageRole, SearchType
from app.schemas.common import ORMModel


class SourceCitation(BaseModel):
    """Provenance for a retrieved chunk backing an assistant answer."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    score: float
    index: int | None = None
    excerpt: str | None = None
    version: int = 1
    location: dict | None = None


class ChatRequest(BaseModel):
    """A user turn. Omitting ``conversation_id`` starts a new conversation."""

    project_id: uuid.UUID
    document_ids: list[uuid.UUID] | None = Field(default=None, min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: uuid.UUID | None = None
    search_type: SearchType = SearchType.HYBRID
    top_k: int = Field(default=settings.search_default_top_k, ge=1, le=settings.search_max_top_k)


class MessageRead(ORMModel):
    """A stored conversation message."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    sequence: int
    unsupported: bool = False
    role: MessageRole
    content: str
    citations: list[SourceCitation] = Field(default_factory=list)
    created_at: datetime


class ConversationRead(ORMModel):
    """A conversation with its full message history."""

    id: uuid.UUID
    project_id: uuid.UUID
    user_id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageRead] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """Non-streaming chat answer."""

    conversation_id: uuid.UUID
    message: MessageRead
    sources: list[SourceCitation] = Field(default_factory=list)
