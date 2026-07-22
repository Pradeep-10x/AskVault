"""Document indexing Celery tasks.

The indexing task is the asynchronous heart of the platform. It is idempotent,
automatically retried with exponential backoff on transient failures, and marks
the document ``FAILED`` (with the error) once retries are exhausted so the state
is always observable via the documents API.
"""

from __future__ import annotations

import time
import uuid

from celery import Task

from app.core.exceptions import NotFoundError, UnprocessableFileError
from app.core.logging import get_logger
from app.services.indexing_service import IndexingService
from app.telemetry.metrics import observe_indexing
from app.workers.celery_app import celery_app
from app.workers.runtime import run_async_task

logger = get_logger(__name__)

# Errors that will never succeed on retry (bad/corrupt/unsupported files).
_PERMANENT_ERRORS = (UnprocessableFileError, NotFoundError)


@celery_app.task(
    name="tasks.index_document",
    bind=True,
    max_retries=3,
    default_retry_delay=10,
    acks_late=True,
    queue="indexing",
)
def index_document_task(self: Task, document_id: str) -> dict:
    """Index a single document end-to-end.

    Retries transient failures (e.g. the embedding backend being briefly
    unavailable) with exponential backoff; permanent failures short-circuit and
    mark the document FAILED.
    """
    doc_uuid = uuid.UUID(document_id)
    start = time.perf_counter()
    logger.info("index_task_received", document_id=document_id, attempt=self.request.retries)

    try:
        chunk_count = run_async_task(
            lambda session: IndexingService(session).index_document(doc_uuid)
        )
    except _PERMANENT_ERRORS as exc:
        _mark_failed(doc_uuid, str(exc))
        observe_indexing("failed", time.perf_counter() - start)
        logger.error("index_task_permanent_failure", document_id=document_id, error=str(exc))
        return {"document_id": document_id, "status": "failed", "reason": str(exc)}
    except Exception as exc:  # transient — retry with backoff
        observe_indexing("retry", time.perf_counter() - start)
        if self.request.retries >= self.max_retries:
            _mark_failed(doc_uuid, str(exc))
            observe_indexing("failed", time.perf_counter() - start)
            logger.error(
                "index_task_exhausted_retries", document_id=document_id, error=str(exc)
            )
            return {"document_id": document_id, "status": "failed", "reason": str(exc)}
        countdown = 2 ** self.request.retries * self.default_retry_delay
        logger.warning(
            "index_task_retry",
            document_id=document_id,
            error=str(exc),
            countdown=countdown,
        )
        raise self.retry(exc=exc, countdown=countdown) from exc

    observe_indexing("success", time.perf_counter() - start)
    logger.info("index_task_completed", document_id=document_id, chunks=chunk_count)
    return {"document_id": document_id, "status": "ready", "chunks": chunk_count}


@celery_app.task(name="tasks.reindex_document", queue="indexing")
def reindex_document_task(document_id: str) -> dict:
    """Public alias to re-run indexing for an already-uploaded document."""
    return index_document_task.run(document_id)  # type: ignore[attr-defined]


def _mark_failed(document_id: uuid.UUID, error: str) -> None:
    """Persist a FAILED status for the document (best effort)."""
    try:
        run_async_task(
            lambda session: IndexingService(session).mark_failed(document_id, error)
        )
    except Exception:  # pragma: no cover - defensive; never mask original error
        logger.exception("failed_to_mark_document_failed", document_id=str(document_id))
