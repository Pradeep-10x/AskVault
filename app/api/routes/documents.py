"""Document upload and management routes.

The upload handler validates + stores the file, commits the pending document row,
and only then dispatches the asynchronous indexing task — guaranteeing a worker
never receives an id for a document that was rolled back.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, File, Form, Query, Response, UploadFile, status

from app.api.deps import CurrentUser, SessionDep
from app.core.enums import DocumentStatus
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
) -> DocumentUploadResponse:
    """Upload a document and queue it for asynchronous indexing."""
    content = await file.read()
    service = DocumentService(session)
    document = await service.upload(
        project_id,
        current_user,
        filename=file.filename or "upload",
        content_type=file.content_type,
        content=content,
    )
    # Commit the pending row before dispatching the task.
    await session.commit()

    # Import here to avoid importing Celery (and its broker connection) at module
    # load time in contexts that don't need it (e.g. unit tests).
    from app.workers.tasks.indexing import index_document_task

    task = index_document_task.delay(str(document.id))

    return DocumentUploadResponse(
        document=DocumentRead.model_validate(document),
        task_id=task.id,
    )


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
