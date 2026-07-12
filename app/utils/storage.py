"""Local filesystem storage for uploaded documents.

Files are stored under ``UPLOAD_DIR/<project_id>/<uuid>_<safe_name>`` so a single
volume shared between the API and workers holds all originals. The abstraction
is deliberately narrow so it can later be swapped for S3/GCS without touching
callers.
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

from app.config import settings


def _upload_root() -> Path:
    root = Path(settings.upload_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root


def build_storage_path(project_id: uuid.UUID, safe_filename: str) -> Path:
    """Return a unique destination path for a new upload (not yet created)."""
    project_dir = _upload_root() / str(project_id)
    project_dir.mkdir(parents=True, exist_ok=True)
    unique = f"{uuid.uuid4().hex}_{safe_filename}"
    return project_dir / unique


def write_file(destination: Path, content: bytes) -> str:
    """Write bytes to disk and return the hex SHA-256 checksum."""
    destination.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def delete_file(path: str) -> None:
    """Best-effort removal of a stored file."""
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


def read_file(path: str) -> bytes:
    return Path(path).read_bytes()
