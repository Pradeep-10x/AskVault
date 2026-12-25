"""Document management and durable indexing requests."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, Query, Response, UploadFile, status

from app.api.deps import CurrentUser, SessionDep
from app.core.enums import DocumentStatus
from app.models.document import Document
from app.schemas.common import PaginatedResponse
from app.schemas.document import DocumentRead, DocumentUploadResponse
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    session: SessionDep,
    current_user: CurrentUser,
    project_id: uuid.UUID = Form(...),
    file: UploadFile = File(...),
    replaces_id: uuid.UUID | None = Form(None),
) -> DocumentUploadResponse:
    """Upload a document and queue it for asynchronous indexing."""
    service = DocumentService(session)
    document = await service.upload(
        project_id,
        current_user,
        filename=file.filename or "upload",
        content_type=file.content_type,
        file=file,
        replaces_id=replaces_id,
    )
    try:
        await session.commit()
    except Exception:
        from app.utils.storage import delete_file

        delete_file(document.storage_path)
        raise
    return await dispatch(document)


async def dispatch(document: Document) -> DocumentUploadResponse:
    from asyncio import to_thread

    from app.workers.tasks.maintenance import publish

    await to_thread(publish, str(document.id), str(document.job_id))
    return DocumentUploadResponse(
        document=DocumentRead.model_validate(document), task_id=str(document.job_id)
    )


@router.post("/{document_id}/retry", status_code=202)
async def retry(
    document_id: uuid.UUID, session: SessionDep, current_user: CurrentUser
) -> DocumentUploadResponse:
    from datetime import UTC, datetime, timedelta

    from app.core.exceptions import ConflictError

    service = DocumentService(session)
    await service.get_for_user(document_id, current_user)
    document = await service.documents.lock_active(document_id)
    if document is None or document.status != DocumentStatus.FAILED:
        raise ConflictError("Only failed documents can be retried")
    document.status = DocumentStatus.PROCESSING
    document.error_message = document.failure_kind = None
    document.attempts = 0
    document.job_id = uuid.uuid4()
    document.dispatch_at = datetime.now(UTC) + timedelta(minutes=2)
    await session.commit()
    return await dispatch(document)


@router.get("", response_model=PaginatedResponse[DocumentRead])
async def list_documents(
    session: SessionDep,
    current_user: CurrentUser,
    project_id: uuid.UUID = Query(...),
    status_filter: DocumentStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> PaginatedResponse[DocumentRead]:
    """List documents in a project, optionally filtered by indexing status."""
    items, total = await DocumentService(session).list_for_project(
        project_id, current_user, status=status_filter, limit=limit, offset=offset
    )
    return PaginatedResponse[DocumentRead](
        items=[DocumentRead.model_validate(d) for d in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentRead)
async def get_document(
    document_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
) -> DocumentRead:
    """Fetch a single document and its indexing state."""
    document = await DocumentService(session).get_for_user(document_id, current_user)
    return DocumentRead.model_validate(document)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def delete_document(
    document_id: uuid.UUID,
    session: SessionDep,
    current_user: CurrentUser,
) -> Response:
    """Delete a document, its chunks, embeddings and stored original."""
    await DocumentService(session).delete(document_id, current_user)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{document_id}/original", response_class=Response)
async def original(document_id: uuid.UUID, session: SessionDep, current_user: CurrentUser):
    """Open the active source version after checking ownership."""
    from datetime import UTC, datetime, timedelta

    from fastapi.responses import FileResponse

    from app.config import settings
    from app.core.exceptions import NotFoundError

    service = DocumentService(session)
    doc = await service.documents.get(document_id, include_deleted=True)
    expired = datetime.now(UTC) - timedelta(days=settings.retired_version_days)
    if doc is None or (doc.deleted_at and (not doc.retired_at or doc.retired_at <= expired)):
        raise NotFoundError("Original is no longer available")
    await service.projects.get_for_user(doc.project_id, current_user)
    if not Path(doc.storage_path).is_file():
        raise NotFoundError("Original is no longer available")
    return FileResponse(
        doc.storage_path,
        filename=doc.filename,
        media_type=doc.mime_type,
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )
