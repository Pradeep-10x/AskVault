"""Project repository."""

from __future__ import annotations

import uuid

from app.models.project import Project
from app.repositories.base import BaseRepository


class ProjectRepository(BaseRepository[Project]):
    """Data access for :class:`Project`."""

    model = Project

    async def get_owned(
        self,
        project_id: uuid.UUID,
        owner_id: uuid.UUID,
    ) -> Project | None:
        """Fetch a project only if it belongs to the given owner."""
        stmt = self._base_select().where(
            Project.id == project_id,
            Project.owner_id == owner_id,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_for_owner(
        self,
        owner_id: uuid.UUID,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> list[Project]:
        """List a user's projects, most recent first."""
        return await self.list(limit=limit, offset=offset, filters={"owner_id": owner_id})

    async def count_for_owner(self, owner_id: uuid.UUID) -> int:
        return await self.count(filters={"owner_id": owner_id})
