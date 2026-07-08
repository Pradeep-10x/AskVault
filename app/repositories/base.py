"""Generic async repository implementing common CRUD with soft-delete awareness."""

from __future__ import annotations

import uuid
from typing import Any, Generic, TypeVar

from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.base import Base, SoftDeleteMixin

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """Reusable data-access operations parameterised by ORM model.

    All reads exclude soft-deleted rows by default. Repositories operate on the
    session but never commit — the unit-of-work boundary (commit/rollback) is
    owned by the caller (request dependency or Celery task).
    """

    model: type[ModelT]

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # ------------------------------------------------------------- helpers
    def _base_select(self, *, include_deleted: bool = False) -> Select[tuple[ModelT]]:
        stmt = select(self.model)
        if not include_deleted and issubclass(self.model, SoftDeleteMixin):
            stmt = stmt.where(self.model.deleted_at.is_(None))  # type: ignore[attr-defined]
        return stmt

    # ---------------------------------------------------------------- CRUD
    async def get(
        self,
        entity_id: uuid.UUID,
        *,
        include_deleted: bool = False,
    ) -> ModelT | None:
        """Fetch a single row by primary key."""
        stmt = self._base_select(include_deleted=include_deleted).where(
            self.model.id == entity_id  # type: ignore[attr-defined]
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        filters: dict[str, Any] | None = None,
        order_by: Any | None = None,
        include_deleted: bool = False,
    ) -> list[ModelT]:
        """Return a page of rows matching optional equality filters."""
        stmt = self._base_select(include_deleted=include_deleted)
        stmt = self._apply_filters(stmt, filters)
        if order_by is not None:
            stmt = stmt.order_by(order_by)
        else:
            stmt = stmt.order_by(self.model.created_at.desc())  # type: ignore[attr-defined]
        stmt = stmt.limit(limit).offset(offset)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count(
        self,
        *,
        filters: dict[str, Any] | None = None,
        include_deleted: bool = False,
    ) -> int:
        """Count rows matching optional equality filters."""
        stmt = select(func.count()).select_from(self.model)
        if not include_deleted and issubclass(self.model, SoftDeleteMixin):
            stmt = stmt.where(self.model.deleted_at.is_(None))  # type: ignore[attr-defined]
        stmt = self._apply_filters(stmt, filters)
        result = await self.session.execute(stmt)
        return int(result.scalar_one())

    async def add(self, entity: ModelT) -> ModelT:
        """Persist a new entity and flush so its server defaults are populated."""
        self.session.add(entity)
        await self.session.flush()
        await self.session.refresh(entity)
        return entity

    async def update(self, entity: ModelT, values: dict[str, Any]) -> ModelT:
        """Apply a partial update to an existing entity."""
        for key, value in values.items():
            setattr(entity, key, value)
        await self.session.flush()
        await self.session.refresh(entity)
        return entity

    async def soft_delete(self, entity: ModelT) -> None:
        """Mark an entity deleted, or hard-delete if it has no soft-delete column."""
        if isinstance(entity, SoftDeleteMixin):
            entity.deleted_at = func.now()  # type: ignore[assignment]
            await self.session.flush()
        else:
            await self.session.delete(entity)
            await self.session.flush()

    async def hard_delete(self, entity: ModelT) -> None:
        """Permanently delete an entity."""
        await self.session.delete(entity)
        await self.session.flush()

    # --------------------------------------------------------------- utils
    def _apply_filters(self, stmt: Select[Any], filters: dict[str, Any] | None) -> Select[Any]:
        if not filters:
            return stmt
        for field, value in filters.items():
            column = getattr(self.model, field)
            stmt = stmt.where(column == value)
        return stmt
