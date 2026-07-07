"""Password hashing and JWT token utilities.

This module contains pure functions with no framework or database dependencies
so they are trivial to unit test. Token *persistence* (refresh-token storage,
revocation) lives in the auth service and repository layers.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import bcrypt
from jose import JWTError, jwt

from app.config import settings
from app.core.enums import TokenType
from app.core.exceptions import AuthenticationError

# bcrypt only considers the first 72 bytes of the input and modern releases
# raise on longer values instead of truncating. We truncate explicitly so
# arbitrarily long passphrases are accepted deterministically. (Using the
# ``bcrypt`` library directly avoids the unmaintained ``passlib`` self-test that
# is incompatible with bcrypt 4.x.)
_BCRYPT_MAX_BYTES = 72


def _prepare(password: str) -> bytes:
    return password.encode("utf-8")[:_BCRYPT_MAX_BYTES]


# --------------------------------------------------------------------- passwords
def hash_password(plain_password: str) -> str:
    """Return a bcrypt hash for the given plaintext password."""
    return bcrypt.hashpw(_prepare(plain_password), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(_prepare(plain_password), hashed_password.encode("utf-8"))
    except (ValueError, TypeError):
        return False


# ------------------------------------------------------------------------- jwt
def _create_token(
    subject: str,
    token_type: TokenType,
    expires_delta: timedelta,
    extra_claims: dict[str, Any] | None = None,
) -> tuple[str, str, datetime]:
    """Build a signed JWT.

    Returns a tuple of ``(token, jti, expires_at)``. The ``jti`` (JWT ID) is a
    unique identifier used to persist and later revoke refresh tokens.
    """
    now = datetime.now(UTC)
    expires_at = now + expires_delta
    jti = str(uuid.uuid4())
    claims: dict[str, Any] = {
        "sub": subject,
        "type": token_type.value,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    if extra_claims:
        claims.update(extra_claims)
    token = jwt.encode(claims, settings.secret_key, algorithm=settings.jwt_algorithm)
    return token, jti, expires_at


def create_access_token(
    subject: str,
    extra_claims: dict[str, Any] | None = None,
) -> tuple[str, str, datetime]:
    """Create a short-lived access token."""
    return _create_token(
        subject,
        TokenType.ACCESS,
        timedelta(minutes=settings.access_token_expire_minutes),
        extra_claims,
    )


def create_refresh_token(subject: str) -> tuple[str, str, datetime]:
    """Create a long-lived refresh token."""
    return _create_token(
        subject,
        TokenType.REFRESH,
        timedelta(days=settings.refresh_token_expire_days),
    )


def decode_token(token: str, expected_type: TokenType | None = None) -> dict[str, Any]:
    """Decode and validate a JWT, raising :class:`AuthenticationError` on failure."""
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[settings.jwt_algorithm])
    except JWTError as exc:  # noqa: TRY003
        raise AuthenticationError("Invalid or expired token") from exc

    if expected_type is not None and payload.get("type") != expected_type.value:
        raise AuthenticationError(f"Expected {expected_type.value} token")

    if "sub" not in payload:
        raise AuthenticationError("Token missing subject")

    return payload


def hash_token(token: str) -> str:
    """Return a deterministic SHA-256 hash of a token.

    Refresh tokens are never stored in plaintext; only their hash is persisted
    so a database leak cannot be replayed against the auth endpoints.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_request_id() -> str:
    """Generate a URL-safe correlation identifier for a request."""
    return secrets.token_urlsafe(16)
