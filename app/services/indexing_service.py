"""Indexing pipeline service.

Executes the full asynchronous pipeline for a single document:

    extract text -> clean -> chunk -> embed -> store -> mark ready

Invoked exclusively from the Celery indexing task. Every step updates document
status so failures are observable and retryable. The whole operation is
idempotent: re-indexing a document first purges its existing chunks/embeddings.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.enums import DocumentStatus
from app.core.exceptions import NotFoundError, UnprocessableFileError
from app.core.logging import get_logger
from app.embeddings.base import EmbeddingProvider
from app.embeddings.factory import get_embedding_provider
from app.models.chunk import Chunk
from app.models.embedding import Embedding
from app.models.project import Project
from app.repositories.chunk import ChunkRepository
from app.repositories.document import DocumentRepository
from app.repositories.project import ProjectRepository
from app.utils.chunking import source_chunks
from app.utils.file_validation import SUPPORTED_MIME_TYPES
from app.utils.text_extraction import extract_pages

logger = get_logger(__name__)


class IndexingService:
    """Transforms an uploaded document into searchable chunks + embeddings."""

    def __init__(
        self,
        session: AsyncSession,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.session = session
        self.documents = DocumentRepository(session)
        self.chunks = ChunkRepository(session)
        self.embedder = embedding_provider or get_embedding_provider()

    async def index_document(self, document_id: uuid.UUID, job_id: str | None = None) -> int | None:
        """Run the pipeline for a document; returns the number of chunks stored."""
        document = await self.documents.lock_active(document_id)
        if document is None:
            raise NotFoundError(f"Document {document_id} not found")

        if (
            job_id
            and document.attempts
            and document.dispatch_at
            and document.dispatch_at > datetime.now(UTC)
        ):
            # A scheduled retry receives a fresh delivery after its backoff.
            if document.failure_kind == "transient":
                return None
        if job_id and (
            str(document.job_id) != job_id or document.status != DocumentStatus.PROCESSING
        ):
            return None
        active_project = await self.session.scalar(
            select(Project.id).where(
                Project.id == document.project_id, Project.deleted_at.is_(None)
            )
        )
        if active_project is None:
            return None
        logger.info("indexing_started", document_id=str(document_id))
        await self.documents.set_status(document, DocumentStatus.PROCESSING)

        # 1. Idempotency: purge any previously indexed content.
        await self.chunks.delete_for_document(document.id)

        # 2. Extract & clean.
        extension = SUPPORTED_MIME_TYPES.get(document.mime_type)
        if extension is None:
            raise UnprocessableFileError(f"Unsupported mime type: {document.mime_type}")
        text_chunks = source_chunks(
            extract_pages(document.storage_path, extension),
            getattr(self.embedder, "fits_document", None),
        )
        if not text_chunks:
            raise UnprocessableFileError("Document produced no chunks")

        # 4. Embed (batched, off the event loop inside the provider).
        vectors = await self.embedder.embed_documents([c.content for c in text_chunks])

        # 5. Store chunks + embeddings.
        chunk_models: list[Chunk] = []
        for tc in text_chunks:
            chunk_models.append(
                Chunk(
                    document_id=document.id,
                    project_id=document.project_id,
                    chunk_index=tc.index,
                    content=tc.content,
                    token_count=tc.token_count,
                    location=tc.location,
                )
            )
        await self.chunks.bulk_add(chunk_models)

        embedding_models = [
            Embedding(
                chunk_id=chunk.id,
                project_id=document.project_id,
                vector=vector,
                model=self.embedder.model_name,
            )
            for chunk, vector in zip(chunk_models, vectors, strict=True)
        ]
        self.session.add_all(embedding_models)
        await self.session.flush()

        # 6. Mark ready.
        await self.documents.set_status(
            document, DocumentStatus.READY, chunk_count=len(chunk_models)
        )
        if document.replaces_id:
            previous = await self.documents.lock_active(document.replaces_id)
            if previous is None or previous.project_id != document.project_id:
                raise UnprocessableFileError("This version has already been replaced or removed")
            await self.chunks.delete_for_document(previous.id)
            previous.retired_at = datetime.now(UTC)
            await self.documents.soft_delete(previous)
        document.dispatch_at = None
        document.attempts += 1
        document.failure_kind = None
        await ProjectRepository(self.session).advance_index(document.project_id)
        logger.info(
            "indexing_completed",
            document_id=str(document_id),
            chunks=len(chunk_models),
        )
        return len(chunk_models)

    async def record_failure(
        self, document_id: uuid.UUID, job_id: str | None, error: str, permanent: bool
    ) -> str:
        document = await self.documents.lock_active(document_id)
        if not document or document.status != DocumentStatus.PROCESSING:
            return "skipped"
        if job_id and str(document.job_id) != job_id:
            return "skipped"
        document.attempts += 1
        document.failure_kind = "permanent" if permanent else "transient"
        if permanent or document.attempts >= 4:
            document.dispatch_at = None
            await self.documents.set_status(
                document, DocumentStatus.FAILED, error_message=error[:2000]
            )
            return "failed"
        else:
            document.dispatch_at = datetime.now(UTC) + timedelta(seconds=30 * 2**document.attempts)
            return "retry"
