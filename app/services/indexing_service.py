"""Indexing pipeline service.

Executes the full asynchronous pipeline for a single document:

    extract text -> clean -> chunk -> embed -> store -> mark ready

Invoked exclusively from the Celery indexing task. Every step updates document
status so failures are observable and retryable. The whole operation is
idempotent: re-indexing a document first purges its existing chunks/embeddings.
"""

from __future__ import annotations

import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.enums import DocumentStatus
from app.core.exceptions import NotFoundError, UnprocessableFileError
from app.core.logging import get_logger
from app.embeddings.base import EmbeddingProvider
from app.embeddings.factory import get_embedding_provider
from app.models.chunk import Chunk
from app.models.embedding import Embedding
from app.repositories.project import ProjectRepository
from app.repositories.chunk import ChunkRepository
from app.repositories.document import DocumentRepository
from app.utils.chunking import chunk_text
from app.utils.file_validation import SUPPORTED_MIME_TYPES
from app.utils.text_cleaning import clean_text
from app.utils.text_extraction import extract_text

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

    async def index_document(self, document_id: uuid.UUID) -> int:
        """Run the pipeline for a document; returns the number of chunks stored."""
        document = await self.documents.get(document_id)
        if document is None:
            raise NotFoundError(f"Document {document_id} not found")

        logger.info("indexing_started", document_id=str(document_id))
        await self.documents.set_status(document, DocumentStatus.PROCESSING)

        # 1. Idempotency: purge any previously indexed content.
        await self.chunks.delete_for_document(document.id)

        # 2. Extract & clean.
        extension = SUPPORTED_MIME_TYPES.get(document.mime_type)
        if extension is None:
            raise UnprocessableFileError(f"Unsupported mime type: {document.mime_type}")
        raw_text = extract_text(document.storage_path, extension)
        cleaned = clean_text(raw_text)
        if not cleaned:
            raise UnprocessableFileError("No extractable text found in document")

        # 3. Chunk.
        text_chunks = chunk_text(cleaned)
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
        await ProjectRepository(self.session).advance_index(document.project_id)
        logger.info(
            "indexing_completed",
            document_id=str(document_id),
            chunks=len(chunk_models),
        )
        return len(chunk_models)

    async def mark_failed(self, document_id: uuid.UUID, error: str) -> None:
        """Record a terminal failure for a document."""
        document = await self.documents.get(document_id)
        if document is not None:
            await self.documents.set_status(
                document, DocumentStatus.FAILED, error_message=error[:2000]
            )
            logger.error("indexing_failed", document_id=str(document_id), error=error)
