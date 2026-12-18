"""Document schemas."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel

from app.core.enums import DocumentStatus
from app.schemas.common import ORMModel


class DocumentRead(ORMModel):
    """Public representation of a document and its indexing state."""

    id: uuid.UUID
    project_id: uuid.UUID
    version: int = 1
    replaces_id: uuid.UUID | None = None
    attempts: int = 0
    failure_kind: str | None = None
    dispatch_at: datetime | None = None
    filename: str
    mime_type: str
    size_bytes: int
    status: DocumentStatus
    chunk_count: int
    error_message: str | None = None
    uploaded_at: datetime | None = None
    processed_at: datetime | None = None
    created_at: datetime


class DocumentUploadResponse(BaseModel):
    """Returned immediately after upload; indexing continues asynchronously."""

    document: DocumentRead
    task_id: str | None = None
    message: str = "Document accepted and queued for indexing"
