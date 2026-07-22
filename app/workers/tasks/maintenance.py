"""Periodic maintenance tasks driven by Celery beat.

``retry_failed_documents`` requeues documents left in the FAILED state so a
transient outage (embedding backend down, database blip) self-heals without
manual intervention. It is deliberately conservative: it only requeues, never
deletes, and is bounded per run.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.enums import DocumentStatus
from app.core.logging import get_logger
from app.models.document import Document
from app.workers.celery_app import celery_app
from app.workers.runtime import run_async_task

logger = get_logger(__name__)

_MAX_REQUEUE_PER_RUN = 50


async def _collect_failed_ids(session: AsyncSession) -> list[str]:
    stmt = (
        select(Document.id)
        .where(Document.status == DocumentStatus.FAILED, Document.deleted_at.is_(None))
        .order_by(Document.updated_at.asc())
        .limit(_MAX_REQUEUE_PER_RUN)
    )
    result = await session.execute(stmt)
    return [str(row) for row in result.scalars().all()]


@celery_app.task(name="tasks.retry_failed_documents", queue="indexing")
def retry_failed_documents_task() -> dict:
    """Requeue indexing for documents currently in the FAILED state."""
    # Import here to avoid a circular import at module load time.
    from app.workers.tasks.indexing import index_document_task

    failed_ids = run_async_task(_collect_failed_ids)
    for document_id in failed_ids:
        index_document_task.delay(document_id)

    if failed_ids:
        logger.info("requeued_failed_documents", count=len(failed_ids))
    return {"requeued": len(failed_ids)}
