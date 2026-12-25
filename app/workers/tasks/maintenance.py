"""Redispatch unacknowledged jobs. Workers serialize on the document row."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import and_, delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.enums import DocumentStatus
from app.core.logging import get_logger
from app.models.document import Document
from app.models.project import Project
from app.workers.celery_app import celery_app
from app.workers.runtime import run_async_task

logger = get_logger(__name__)


def publish(document_id: str, job_id: str) -> bool:
    from app.workers.tasks.indexing import index_document_task

    try:
        index_document_task.apply_async(args=[document_id, job_id], task_id=job_id, retry=False)
        return True
    except Exception:
        logger.exception("dispatch_deferred", document_id=document_id)
        return False


async def claim_due(session: AsyncSession) -> list[tuple[str, str]]:
    now = datetime.now(UTC)
    stmt = (
        select(Document)
        .join(Project)
        .where(
            Document.status == DocumentStatus.PROCESSING,
            Document.deleted_at.is_(None),
            Project.deleted_at.is_(None),
            Document.dispatch_at <= now,
        )
        .order_by(Document.dispatch_at)
        .limit(50)
        .with_for_update(of=Document, skip_locked=True)
    )
    jobs = []
    for doc in (await session.scalars(stmt)).all():
        doc.failure_kind = None
        doc.dispatch_at = now + timedelta(minutes=5)
        jobs.append((str(doc.id), str(doc.job_id)))
    return jobs


async def purge_deleted(session: AsyncSession) -> None:
    """Remove files first so an unlink failure can be retried on the next run."""
    deleted_projects = select(Project.id).where(Project.deleted_at.is_not(None))
    stmt = (
        select(Document)
        .where(
            or_(
                and_(Document.deleted_at.is_not(None), Document.retired_at.is_(None)),
                Document.retired_at
                <= datetime.now(UTC) - timedelta(days=settings.retired_version_days),
                Document.project_id.in_(deleted_projects),
            )
        )
        .limit(50)
        .with_for_update(skip_locked=True)
    )
    for doc in (await session.scalars(stmt)).all():
        try:
            Path(doc.storage_path).unlink(missing_ok=True)
        except OSError:
            logger.exception("unlink_failed", document_id=str(doc.id))
            continue
        await session.delete(doc)
    await session.flush()
    await session.execute(
        delete(Project).where(Project.deleted_at.is_not(None), ~Project.documents.any())
    )


@celery_app.task(name="tasks.retry_failed_documents", queue="indexing")
def retry_failed_documents_task() -> dict:
    jobs = run_async_task(claim_due)
    published = sum(publish(*job) for job in jobs)
    run_async_task(purge_deleted)
    return {"requeued": published}
