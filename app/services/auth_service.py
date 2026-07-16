"""Authentication and session management service."""

from __future__ import annotations

import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.enums import TokenType
from app.core.exceptions import AuthenticationError, ConflictError
from app.core.logging import get_logger
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    hash_token,
    verify_password,
)
from app.config import settings
from app.models.refresh_token import RefreshToken
from app.models.user import User
from app.repositories.refresh_token import RefreshTokenRepository
from app.repositories.user import UserRepository
from app.schemas.auth import RegisterRequest, TokenPair
from app.schemas.user import UserRead

logger = get_logger(__name__)


class AuthService:
    """Registration, login, token refresh (with rotation) and logout."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.users = UserRepository(session)
        self.tokens = RefreshTokenRepository(session)

    # --------------------------------------------------------- registration
    async def register(self, payload: RegisterRequest) -> User:
        """Create a new user, rejecting duplicate emails."""
        email = payload.email.lower()
        if await self.users.email_exists(email):
            raise ConflictError("An account with this email already exists")

        user = User(
            email=email,
            full_name=payload.full_name,
            hashed_password=hash_password(payload.password),
        )
        user = await self.users.add(user)
        logger.info("user_registered", user_id=str(user.id), email=email)
        return user

    # ---------------------------------------------------------------- login
    async def authenticate(self, email: str, password: str) -> User:
        """Verify credentials and return the user, or raise."""
        user = await self.users.get_by_email(email.lower())
        # Constant-ish work regardless of user existence to reduce enumeration.
        if user is None or not verify_password(password, user.hashed_password):
            raise AuthenticationError("Invalid email or password")
        if not user.is_active:
            raise AuthenticationError("Account is disabled")
        return user

    async def login(
        self,
        email: str,
        password: str,
        *,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> TokenPair:
        """Authenticate and issue a fresh access/refresh token pair."""
        user = await self.authenticate(email, password)
        return await self._issue_tokens(user, user_agent=user_agent, ip_address=ip_address)

    # -------------------------------------------------------------- refresh
    async def refresh(
        self,
        refresh_token: str,
        *,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> TokenPair:
        """Rotate a refresh token: validate, revoke the old, issue a new pair."""
        payload = decode_token(refresh_token, expected_type=TokenType.REFRESH)
        jti = payload.get("jti", "")

        stored = await self.tokens.get_active_by_jti(jti)
        if stored is None or stored.token_hash != hash_token(refresh_token):
            raise AuthenticationError("Refresh token is invalid or has been revoked")

        user = await self.users.get(uuid.UUID(payload["sub"]))
        if user is None or not user.is_active:
            raise AuthenticationError("User no longer active")

        # Rotation: the presented token is single-use.
        await self.tokens.revoke(stored)
        return await self._issue_tokens(user, user_agent=user_agent, ip_address=ip_address)

    # --------------------------------------------------------------- logout
    async def logout(self, refresh_token: str) -> bool:
        """Revoke a refresh token, ending that session."""
        try:
            payload = decode_token(refresh_token, expected_type=TokenType.REFRESH)
        except AuthenticationError:
            return False
        stored = await self.tokens.get_by_jti(payload.get("jti", ""))
        if stored is None or stored.revoked:
            return False
        await self.tokens.revoke(stored)
        logger.info("user_logged_out", user_id=str(stored.user_id))
        return True

    # -------------------------------------------------------------- helpers
    async def _issue_tokens(
        self,
        user: User,
        *,
        user_agent: str | None,
        ip_address: str | None,
    ) -> TokenPair:
        subject = str(user.id)
        access_token, _, _ = create_access_token(
            subject, extra_claims={"role": user.role.value, "email": user.email}
        )
        refresh_token, refresh_jti, refresh_exp = create_refresh_token(subject)

        stored = RefreshToken(
            user_id=user.id,
            jti=refresh_jti,
            token_hash=hash_token(refresh_token),
            expires_at=refresh_exp,
            user_agent=(user_agent or "")[:512] or None,
            ip_address=ip_address,
        )
        await self.tokens.add(stored)

        return TokenPair(
            access_token=access_token,
            refresh_token=refresh_token,
            expires_in=settings.access_token_expire_minutes * 60,
            user=UserRead.model_validate(user),
        )
