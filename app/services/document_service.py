"""Document lifecycle service: validation, storage and pipeline dispatch.

The HTTP request only ever validates + stores the file and records a row; the
expensive extraction/OCR/embedding work is handed to Celery. Embedding
generation never happens inside a request.
"""

from __future__ import annotations

import uuid
from asyncio import to_thread
from datetime import UTC, datetime, timedelta

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.enums import DocumentStatus
from app.core.logging import get_logger
from app.models.document import Document
from app.models.user import User
from app.repositories.chunk import ChunkRepository
from app.repositories.document import DocumentRepository
from app.repositories.project import ProjectRepository
from app.services.project_service import ProjectService
from app.utils import storage
from app.utils.file_validation import validate_upload

logger = get_logger(__name__)


class DocumentService:
    """Upload, list, fetch and delete documents within a project."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.documents = DocumentRepository(session)
        self.chunks = ChunkRepository(session)
        self.projects = ProjectService(session)

    async def upload(
        self,
        project_id: uuid.UUID,
        user: User,
        *,
        filename: str,
        content_type: str | None,
        file: UploadFile,
        replaces_id: uuid.UUID | None = None,
    ) -> Document:
        """Validate and persist an upload, returning the pending document row.

        Enqueuing the indexing task is intentionally left to the API layer (after
        the request transaction commits) so a task is never dispatched for a
        document that was rolled back.
        """
        # Ownership check (raises if the project isn't the user's).
        await self.projects.get_for_user(project_id, user)

        previous = None
        if replaces_id:
            previous = await self.documents.get_in_project(replaces_id, project_id)
            if previous is None or previous.status != DocumentStatus.READY:
                from app.core.exceptions import ConflictError

                raise ConflictError("Choose an active indexed document to replace")

        validated = validate_upload(
            filename, content_type, file.size if file.size is not None else 1
        )
        destination = storage.build_storage_path(project_id, validated.safe_filename)
        checksum, size_bytes = await to_thread(
            storage.store_upload, file.file, destination, validated.extension
        )

        document = Document(
            project_id=project_id,
            filename=validated.filename,
            storage_path=str(destination),
            mime_type=validated.mime_type,
            size_bytes=size_bytes,
            checksum=checksum,
            status=DocumentStatus.PROCESSING,
            replaces_id=replaces_id,
            version=previous.version + 1 if previous else 1,
            dispatch_at=datetime.now(UTC) + timedelta(minutes=2),
            uploaded_at=datetime.now(UTC),
        )
        try:
            document = await self.documents.add(document)
        except Exception:
            storage.delete_file(str(destination))
            raise
        logger.info(
            "document_uploaded",
            document_id=str(document.id),
            project_id=str(project_id),
            mime_type=validated.mime_type,
            size_bytes=size_bytes,
        )
        return document

    async def get_for_user(self, document_id: uuid.UUID, user: User) -> Document:
        from app.core.exceptions import NotFoundError

        document = await self.documents.get(document_id)
        if document is None:
            raise NotFoundError("Document not found")
        # Reuse project ownership rules.
        await self.projects.get_for_user(document.project_id, user)
        return document

    async def list_for_project(
        self,
        project_id: uuid.UUID,
        user: User,
        *,
        status: DocumentStatus | None = None,
        limit: int,
        offset: int,
    ) -> tuple[list[Document], int]:
        await self.projects.get_for_user(project_id, user)
        items = await self.documents.list_for_project(
            project_id, status=status, limit=limit, offset=offset
        )
        total = await self.documents.count_for_project(project_id)
        return items, total

    async def delete(self, document_id: uuid.UUID, user: User) -> None:
        await self.get_for_user(document_id, user)
        document = await self.documents.lock_active(document_id)
        if document is None:
            from app.core.exceptions import NotFoundError

            raise NotFoundError("Document not found")
        # The cleanup task removes the original after this transaction commits.
        await self.chunks.delete_for_document(document.id)
        document.dispatch_at = None
        await self.documents.soft_delete(document)
        await ProjectRepository(self.session).advance_index(document.project_id)
        logger.info("document_deleted", document_id=str(document.id))
