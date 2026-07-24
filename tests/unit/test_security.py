"""Unit tests for password hashing and JWT token handling."""

from __future__ import annotations

import pytest

from app.core.enums import TokenType
from app.core.exceptions import AuthenticationError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    hash_token,
    verify_password,
)

pytestmark = pytest.mark.unit


def test_password_hash_roundtrip() -> None:
    hashed = hash_password("s3cret-password")
    assert hashed != "s3cret-password"
    assert verify_password("s3cret-password", hashed)
    assert not verify_password("wrong", hashed)


def test_access_token_encodes_subject_and_type() -> None:
    token, jti, _ = create_access_token("user-123", extra_claims={"role": "admin"})
    payload = decode_token(token, expected_type=TokenType.ACCESS)
    assert payload["sub"] == "user-123"
    assert payload["type"] == "access"
    assert payload["role"] == "admin"
    assert payload["jti"] == jti


def test_refresh_token_type_mismatch_rejected() -> None:
    token, _, _ = create_refresh_token("user-123")
    with pytest.raises(AuthenticationError):
        decode_token(token, expected_type=TokenType.ACCESS)


def test_invalid_token_raises() -> None:
    with pytest.raises(AuthenticationError):
        decode_token("not-a-jwt")


def test_token_hash_is_deterministic_and_opaque() -> None:
    token, _, _ = create_refresh_token("user-123")
    assert hash_token(token) == hash_token(token)
    assert hash_token(token) != token
