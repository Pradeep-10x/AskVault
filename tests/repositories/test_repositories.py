"""Repository integration tests against a real PostgreSQL database.

Skipped automatically when no test database is reachable (see ``db_session``).
Verifies CRUD, soft-delete semantics, ownership scoping and unique constraints.
"""

from __future__ import annotations

import pytest

from app.core.enums import DocumentStatus
from app.core.security import hash_password
from app.models.document import Document
from app.models.project import Project
from app.models.user import User
from app.repositories.document import DocumentRepository
from app.repositories.project import ProjectRepository
from app.repositories.user import UserRepository

pytestmark = [pytest.mark.integration]


async def _make_user(session, email: str = "repo@example.com") -> User:
    repo = UserRepository(session)
    user = User(email=email, hashed_password=hash_password("password123"))
    return await repo.add(user)


@pytest.mark.asyncio
async def test_user_email_lookup_and_uniqueness(db_session) -> None:
    repo = UserRepository(db_session)
    await _make_user(db_session, "unique@example.com")

    found = await repo.get_by_email("unique@example.com")
    assert found is not None
    assert await repo.email_exists("unique@example.com")
    assert not await repo.email_exists("missing@example.com")


@pytest.mark.asyncio
async def test_project_ownership_scoping(db_session) -> None:
    owner = await _make_user(db_session, "owner@example.com")
    other = await _make_user(db_session, "other@example.com")
    repo = ProjectRepository(db_session)

    project = await repo.add(Project(owner_id=owner.id, name="Scoped"))

    assert await repo.get_owned(project.id, owner.id) is not None
    # Another user cannot fetch it via the ownership-scoped query.
    assert await repo.get_owned(project.id, other.id) is None


@pytest.mark.asyncio
async def test_soft_delete_hides_row(db_session) -> None:
    owner = await _make_user(db_session, "soft@example.com")
    repo = ProjectRepository(db_session)
    project = await repo.add(Project(owner_id=owner.id, name="Temp"))

    await repo.soft_delete(project)
    assert await repo.get(project.id) is None
    assert await repo.get(project.id, include_deleted=True) is not None


@pytest.mark.asyncio
async def test_document_status_transition(db_session) -> None:
    owner = await _make_user(db_session, "doc@example.com")
    project = await ProjectRepository(db_session).add(
        Project(owner_id=owner.id, name="Docs")
    )
    repo = DocumentRepository(db_session)
    document = await repo.add(
        Document(
            project_id=project.id,
            filename="a.txt",
            storage_path="/tmp/a.txt",
            mime_type="text/plain",
            size_bytes=10,
            status=DocumentStatus.PROCESSING,
        )
    )

    updated = await repo.set_status(document, DocumentStatus.READY, chunk_count=5)
    assert updated.status == DocumentStatus.READY
    assert updated.chunk_count == 5
    assert updated.processed_at is not None
