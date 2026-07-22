"""Async execution bridge for synchronous Celery tasks.

Celery tasks are synchronous, but our data-access and provider layers are async.
Each task invocation runs its coroutine on a fresh event loop with a dedicated
engine + session, then disposes the engine. Creating a short-lived engine per
task avoids the classic "future attached to a different loop" problem that arises
when an asyncpg pool created on one event loop is reused on another.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings

T = TypeVar("T")


def run_async_task(coro_factory: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """Run an async unit of work with a fresh session, committing on success.

    Args:
        coro_factory: Callable receiving an :class:`AsyncSession` and returning
            the coroutine to await. The session is committed if it returns and
            rolled back if it raises.
    """

    async def _runner() -> T:
        engine = create_async_engine(
            settings.async_database_url,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=5,
        )
        factory = async_sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
        try:
            async with factory() as session:
                try:
                    result = await coro_factory(session)
                    await session.commit()
                    return result
                except Exception:
                    await session.rollback()
                    raise
        finally:
            await engine.dispose()

    return asyncio.run(_runner())
