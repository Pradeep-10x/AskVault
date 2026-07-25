"""API tests for the dependency-free system endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

pytestmark = pytest.mark.api

client = TestClient(app)
PREFIX = settings.api_v1_prefix


def test_health_ok() -> None:
    response = client.get(f"{PREFIX}/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_sets_request_id_header() -> None:
    response = client.get(f"{PREFIX}/health")
    assert "X-Request-ID" in response.headers


def test_metrics_exposed() -> None:
    response = client.get(f"{PREFIX}/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text


def test_unauthenticated_project_access_rejected() -> None:
    response = client.get(f"{PREFIX}/projects")
    assert response.status_code == 401
    assert response.json()["code"] == "authentication_error"


def test_openapi_available() -> None:
    response = client.get(f"{PREFIX}/openapi.json")
    assert response.status_code == 200
    assert response.json()["info"]["title"] == settings.app_name
