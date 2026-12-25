"""Exercise real SQL, pgvector, document storage and chat with deterministic providers."""

from io import BytesIO
from pathlib import Path

import pytest
from fastapi import UploadFile

from app.config import settings
from app.core.enums import SearchType
from app.models.project import Project
from app.models.user import User
from app.repositories.project import ProjectRepository
from app.repositories.user import UserRepository
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.indexing_service import IndexingService
from app.services.search_service import SearchService
from app.workers.tasks.maintenance import claim_due, purge_deleted


@pytest.mark.asyncio
@pytest.mark.integration
async def test_version_switch_chat_and_warm_cache(
    db_session, fake_embedder, fake_cache, fake_llm, tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    owner = await UserRepository(db_session).add(
        User(email="vault@example.com", hashed_password="unused")
    )
    project = await ProjectRepository(db_session).add(Project(owner_id=owner.id, name="Lifecycle"))
    documents = DocumentService(db_session)
    worker = IndexingService(db_session, fake_embedder)
    search = SearchService(db_session, embedding_provider=fake_embedder, cache=fake_cache)
    chat = ChatService(db_session, llm=fake_llm, search_service=search)

    async def upload(text, previous=None):
        return await documents.upload(
            project.id,
            owner,
            filename="terms.txt",
            content_type="text/plain",
            file=UploadFile(BytesIO(text.encode())),
            replaces_id=previous,
        )

    async def lookup():
        return await search.search(project.id, "renewal", search_type=SearchType.HYBRID)

    first = await upload("Annual renewal in October.")
    assert await lookup() == ([], False)
    from datetime import UTC, datetime

    first.dispatch_at = datetime.now(UTC)
    await db_session.flush()
    assert await claim_due(db_session) == [(str(first.id), str(first.job_id))]
    assert await claim_due(db_session) == []
    assert await worker.index_document(first.id, str(first.job_id)) == 1
    assert await worker.index_document(first.id, str(first.job_id)) is None
    hits, cached = await lookup()
    assert not cached and hits[0].document_id == first.id
    second = await upload("Annual renewal in March.", first.id)
    assert (await lookup())[1]
    await worker.index_document(second.id, str(second.job_id))
    hits, cached = await lookup()
    assert not cached and [hit.document_id for hit in hits] == [second.id]
    assert hits[0].version == 2
    conv, msg, sources = await chat.answer(project.id, owner, "renewal", document_ids=[second.id])
    assert sources[0].excerpt == "Annual renewal in March."
    assert msg.sequence == 2
    assert [m.sequence for m in await chat.messages.recent_history(conv.id)] == [1, 2]
    await documents.delete(second.id, owner)
    assert await lookup() == ([], False)
    await purge_deleted(db_session)
    assert Path(first.storage_path).exists()
    assert not Path(second.storage_path).exists()
    monkeypatch.setattr(settings, "retired_version_days", 0)
    await purge_deleted(db_session)
    assert not Path(first.storage_path).exists()
