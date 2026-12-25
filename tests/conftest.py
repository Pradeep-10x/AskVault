"""Shared pytest fixtures.

Database-backed tests use a real PostgreSQL instance (pgvector features cannot be
faithfully emulated by SQLite). When no database is reachable those tests are
skipped rather than failed, so the pure-Python unit suite always runs anywhere.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

# Ensure deterministic settings before the application package is imported.
os.environ.setdefault("SECRET_KEY", "test-secret-key-please-change-0123456789")
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("RATE_LIMIT_AUTH", "1200/minute")
os.environ.setdefault("EMBEDDING_DIMENSION", "8")

from app.config import settings  # noqa: E402
from tests.fakes import FakeCache, FakeEmbeddingProvider, FakeLLMProvider  # noqa: E402

TEST_DB_URL = os.environ.get(
    "TEST_DATABASE_URL",
    f"postgresql+asyncpg://{settings.postgres_user}:{settings.postgres_password}"
    f"@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}_test",
)


@pytest.fixture(scope="session")
def event_loop():
    """Session-scoped event loop so the async engine is not rebound per test."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def fake_embedder() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider(dimension=settings.embedding_dimension)


@pytest.fixture
def fake_llm() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def fake_cache() -> FakeCache:
    return FakeCache()


async def _database_available(url: str) -> bool:
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(url)
    try:
        async with engine.connect():
            return True
    except Exception:
        return False
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def db_session() -> AsyncIterator:
    """Provide a transactional async session against a real test database.

    Skips the test if PostgreSQL is not reachable. Each test runs inside a
    transaction that is rolled back on teardown for isolation.
    """
    from uuid import uuid4

    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    from alembic.config import Config
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from alembic.script import ScriptDirectory

    if not await _database_available(TEST_DB_URL):
        if os.getenv("CI_REQUIRE_DATABASE"):
            pytest.fail("PostgreSQL is required in CI")
        pytest.skip("PostgreSQL test database not available")

    schema = "test_" + uuid4().hex
    engine = create_async_engine(
        TEST_DB_URL,
        poolclass=NullPool,
        connect_args={"server_settings": {"search_path": f"{schema},public"}},
    )

    def migrate(connection):
        scripts = ScriptDirectory.from_config(Config("alembic.ini"))
        with Operations.context(MigrationContext.configure(connection)):
            for step in reversed(list(scripts.walk_revisions())):
                step.module.upgrade()

    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public"))
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA public"))
        await conn.execute(text(f"CREATE SCHEMA {schema}"))
        await conn.run_sync(migrate)

    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    try:
        yield session
    finally:
        await session.rollback()
        await session.close()
        async with engine.begin() as conn:
            await conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        await engine.dispose()
