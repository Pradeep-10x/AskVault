"""API integration tests for the authentication and project flows.

These run against a real PostgreSQL test database (skipped when unavailable). The
request-scoped session dependency is overridden to reuse the test's transactional
session so assertions and the app share the same view of the data.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_session
from app.config import settings
from app.main import app

pytestmark = [pytest.mark.api, pytest.mark.integration]

PREFIX = settings.api_v1_prefix


@pytest.fixture
def client(db_session):  # noqa: ANN001
    from sqlalchemy.ext.asyncio import async_sessionmaker

    # The TestClient portal owns its event loop. Open sessions there and use
    # request transactions so later requests see the previous commit.
    factory = async_sessionmaker(db_session.bind, expire_on_commit=False)

    async def _override():
        async with factory.begin() as session:
            yield session

    app.dependency_overrides[get_session] = _override
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _unique_email() -> str:
    return f"user-{uuid.uuid4().hex[:8]}@example.com"


def test_register_login_and_access_protected_route(client: TestClient) -> None:
    email = _unique_email()

    # Register.
    register = client.post(
        f"{PREFIX}/auth/register",
        json={"email": email, "password": "supersecret1", "full_name": "Test User"},
    )
    assert register.status_code == 201, register.text
    assert register.json()["email"] == email

    # Login.
    login = client.post(
        f"{PREFIX}/auth/login",
        json={"email": email, "password": "supersecret1"},
    )
    assert login.status_code == 200, login.text
    tokens = login.json()
    assert tokens["access_token"]
    assert tokens["refresh_token"]

    headers = {"Authorization": f"Bearer {tokens['access_token']}"}

    # Create a project using the access token.
    created = client.post(
        f"{PREFIX}/projects",
        json={"name": "My Project", "description": "test"},
        headers=headers,
    )
    assert created.status_code == 201, created.text
    project = created.json()
    assert project["name"] == "My Project"

    # List projects.
    listing = client.get(f"{PREFIX}/projects", headers=headers)
    assert listing.status_code == 200
    assert listing.json()["total"] >= 1


def test_login_with_wrong_password_rejected(client: TestClient) -> None:
    email = _unique_email()
    client.post(
        f"{PREFIX}/auth/register",
        json={"email": email, "password": "supersecret1"},
    )
    response = client.post(
        f"{PREFIX}/auth/login",
        json={"email": email, "password": "wrong-password"},
    )
    assert response.status_code == 401


def test_refresh_rotates_token(client: TestClient) -> None:
    email = _unique_email()
    client.post(
        f"{PREFIX}/auth/register",
        json={"email": email, "password": "supersecret1"},
    )
    login = client.post(
        f"{PREFIX}/auth/login",
        json={"email": email, "password": "supersecret1"},
    ).json()

    refreshed = client.post(
        f"{PREFIX}/auth/refresh",
        json={"refresh_token": login["refresh_token"]},
    )
    assert refreshed.status_code == 200
    # The old refresh token is now revoked (rotation) and cannot be reused.
    reused = client.post(
        f"{PREFIX}/auth/refresh",
        json={"refresh_token": login["refresh_token"]},
    )
    assert reused.status_code == 401


def test_duplicate_registration_conflict(client: TestClient) -> None:
    email = _unique_email()
    payload = {"email": email, "password": "supersecret1"}
    first = client.post(f"{PREFIX}/auth/register", json=payload)
    assert first.status_code == 201
    second = client.post(f"{PREFIX}/auth/register", json=payload)
    assert second.status_code == 409
