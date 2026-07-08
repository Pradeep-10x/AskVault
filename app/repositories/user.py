"""User repository."""

from __future__ import annotations

from sqlalchemy import select

from app.models.user import User
from app.repositories.base import BaseRepository


class UserRepository(BaseRepository[User]):
    """Data access for :class:`User`."""

    model = User

    async def get_by_email(self, email: str, *, include_deleted: bool = False) -> User | None:
        """Look up an active user by their (unique, lower-cased) email."""
        stmt = self._base_select(include_deleted=include_deleted).where(
            User.email == email.lower()
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def email_exists(self, email: str) -> bool:
        """Return whether any active user already owns this email."""
        stmt = select(User.id).where(User.email == email.lower(), User.deleted_at.is_(None))
        result = await self.session.execute(stmt)
        return result.first() is not None
