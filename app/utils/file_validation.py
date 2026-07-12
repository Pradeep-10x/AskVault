"""Upload validation: allowed types, size limits and safe filename handling."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.config import settings
from app.core.exceptions import UnprocessableFileError

# Supported document types mapped to a canonical extension.
SUPPORTED_MIME_TYPES: dict[str, str] = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/msword": "docx",
    "text/plain": "txt",
    "text/markdown": "md",
    "text/x-markdown": "md",
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/tiff": "tiff",
    "image/webp": "webp",
}

IMAGE_MIME_PREFIX = "image/"
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(slots=True)
class ValidatedUpload:
    """Result of validating an upload before it is written to disk."""

    filename: str
    safe_filename: str
    mime_type: str
    extension: str
    size_bytes: int
    is_image: bool


def sanitize_filename(filename: str) -> str:
    """Return a filesystem-safe version of an uploaded filename."""
    normalised = unicodedata.normalize("NFKD", filename)
    normalised = normalised.encode("ascii", "ignore").decode("ascii")
    normalised = _UNSAFE_CHARS.sub("_", normalised).strip("._")
    return normalised or "upload"


def validate_upload(filename: str, content_type: str | None, size_bytes: int) -> ValidatedUpload:
    """Validate an upload's type and size, raising on any violation."""
    if size_bytes <= 0:
        raise UnprocessableFileError("Uploaded file is empty")

    if size_bytes > settings.max_upload_size_bytes:
        raise UnprocessableFileError(
            f"File exceeds maximum size of {settings.max_upload_size_mb} MB",
            details={"size_bytes": size_bytes, "max_bytes": settings.max_upload_size_bytes},
        )

    mime = (content_type or "").split(";")[0].strip().lower()
    if mime not in SUPPORTED_MIME_TYPES:
        raise UnprocessableFileError(
            f"Unsupported file type: {mime or 'unknown'}",
            details={"supported": sorted(set(SUPPORTED_MIME_TYPES))},
        )

    extension = SUPPORTED_MIME_TYPES[mime]
    return ValidatedUpload(
        filename=filename,
        safe_filename=sanitize_filename(filename),
        mime_type=mime,
        extension=extension,
        size_bytes=size_bytes,
        is_image=mime.startswith(IMAGE_MIME_PREFIX),
    )
