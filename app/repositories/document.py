"""Document repository."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import select

from app.core.enums import DocumentStatus
from app.models.document import Document
from app.repositories.base import BaseRepository


class DocumentRepository(BaseRepository[Document]):
    """Data access for :class:`Document`."""

    model = Document

    async def lock_active(self, document_id: uuid.UUID) -> Document | None:
        stmt = self._base_select().where(Document.id == document_id).with_for_update()
        return await self.session.scalar(stmt.execution_options(populate_existing=True))

    async def get_in_project(
        self,
        document_id: uuid.UUID,
        project_id: uuid.UUID,
    ) -> Document | None:
        """Fetch a document scoped to a project."""
        stmt = self._base_select().where(
            Document.id == document_id,
            Document.project_id == project_id,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_for_project(
        self,
        project_id: uuid.UUID,
        *,
        status: DocumentStatus | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[Document]:
        """List documents in a project, optionally filtered by status."""
        stmt = self._base_select().where(Document.project_id == project_id)
        if status is not None:
            stmt = stmt.where(Document.status == status)
        stmt = stmt.order_by(Document.created_at.desc()).limit(limit).offset(offset)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count_for_project(self, project_id: uuid.UUID) -> int:
        return await self.count(filters={"project_id": project_id})

    async def set_status(
        self,
        document: Document,
        status: DocumentStatus,
        *,
        error_message: str | None = None,
        chunk_count: int | None = None,
    ) -> Document:
        """Transition a document's indexing status with side-effect fields."""
        document.status = status
        if error_message is not None:
            document.error_message = error_message
        if status == DocumentStatus.READY:
            document.processed_at = datetime.now(UTC)
            document.error_message = None
        if chunk_count is not None:
            document.chunk_count = chunk_count
        await self.session.flush()
        await self.session.refresh(document)
        return document
