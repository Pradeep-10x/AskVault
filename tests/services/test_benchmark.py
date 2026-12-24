"""Check lexical retrieval against the actual PostgreSQL full-text index."""

import pytest

from app.config import settings
from app.core.enums import SearchType
from app.models.project import Project
from app.models.user import User
from app.repositories.project import ProjectRepository
from app.repositories.user import UserRepository
from app.services.document_service import DocumentService
from app.services.indexing_service import IndexingService
from app.services.search_service import SearchService
from evaluation.benchmark import QUESTIONS, corpus, score


@pytest.mark.asyncio
@pytest.mark.integration
async def test_keyword_baseline(db_session, fake_cache, fake_embedder, tmp_path, monkeypatch):
    from io import BytesIO
    from fastapi import UploadFile

    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    owner = await UserRepository(db_session).add(User(email="bench@example.com", hashed_password="test"))
    project = await ProjectRepository(db_session).add(Project(owner_id=owner.id, name="Benchmark"))
    worker = IndexingService(db_session, fake_embedder)
    search = SearchService(db_session, embedding_provider=fake_embedder, cache=fake_cache)
    for name, passage, _ in corpus():
        doc = await DocumentService(db_session).upload(
            project.id, owner, filename=name+".txt", content_type="text/plain",
            file=UploadFile(BytesIO(passage.encode())),
        )
        await worker.index_document(doc.id, str(doc.job_id))
    for name, passage, values in corpus():
        for template, value in zip(QUESTIONS, values, strict=True):
            hits, _ = await search.search(
                project.id, template.format(name=name), search_type=SearchType.KEYWORD
            )
            if value is None:
                assert not hits
            else:
                assert hits and hits[0].content == passage


def test_reciprocal_rank_and_abstention_scoring():
    rows = [
        dict(rank=2, expected="A", correct=True, first_token_ms=5, support=[1, 0]),
        dict(rank=None, expected=None, abstained=True, first_token_ms=8, support=[]),
    ]
    report = score(rows)
    assert report["mrr_at_5"] == report["citation_passage_precision"] == 0.5
    assert report["abstention_accuracy"] == 1
