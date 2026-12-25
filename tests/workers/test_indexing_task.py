"""Worker tests for the indexing task's success / permanent-failure paths.

The task is invoked synchronously (Celery ``.run``-style) with the async runtime
bridge and the indexing service both patched, so we assert the control flow
(status transitions, retry vs. permanent failure) without infrastructure.
"""

from __future__ import annotations

import uuid

import pytest

from app.core.exceptions import UnprocessableFileError
from app.workers.tasks import indexing as indexing_module

pytestmark = pytest.mark.unit


def test_successful_index_returns_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(indexing_module, "run_async_task", lambda factory: 7)
    observed: list[tuple[str, float]] = []
    monkeypatch.setattr(
        indexing_module,
        "observe_indexing",
        lambda status, duration: observed.append((status, duration)),
    )

    result = indexing_module.index_document_task.run(str(uuid.uuid4()))

    assert result["status"] == "ready"
    assert result["chunks"] == 7
    assert observed[0][0] == "success"


def test_permanent_error_marks_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def _raise(_factory):  # noqa: ANN001
        # First call is the pipeline (raises), second is mark_failed (succeeds).
        calls.append("call")
        if len(calls) == 1:
            raise UnprocessableFileError("corrupt file")
        return "failed"

    monkeypatch.setattr(indexing_module, "run_async_task", _raise)
    monkeypatch.setattr(indexing_module, "observe_indexing", lambda *a, **k: None)

    result = indexing_module.index_document_task.run(str(uuid.uuid4()))

    assert result["status"] == "failed"
    assert "corrupt file" in result["reason"]
    # mark_failed was invoked (second run_async_task call).
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "permanent,attempts,terminal", [(True, 0, True), (False, 0, False), (False, 3, True)]
)
async def test_retry_budget(permanent, attempts, terminal):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.core.enums import DocumentStatus
    from app.services.indexing_service import IndexingService

    doc = SimpleNamespace(job_id=uuid.uuid4(), status=DocumentStatus.PROCESSING, attempts=attempts)
    service = IndexingService.__new__(IndexingService)
    service.documents = AsyncMock()
    service.documents.lock_active.return_value = doc
    await service.record_failure(uuid.uuid4(), str(doc.job_id), "failed", permanent)
    assert doc.attempts == attempts + 1
    assert (doc.dispatch_at is None) == terminal
    assert service.documents.set_status.await_count == int(terminal)
