"""Unit tests for upload validation."""

from __future__ import annotations

import pytest

from app.core.exceptions import UnprocessableFileError
from app.utils.file_validation import sanitize_filename, validate_upload

pytestmark = pytest.mark.unit


def test_accepts_supported_pdf() -> None:
    result = validate_upload("report.pdf", "application/pdf", 1024)
    assert result.extension == "pdf"
    assert not result.is_image


def test_detects_images() -> None:
    result = validate_upload("scan.png", "image/png", 2048)
    assert result.is_image
    assert result.extension == "png"


def test_rejects_unsupported_type() -> None:
    with pytest.raises(UnprocessableFileError):
        validate_upload("malware.exe", "application/x-msdownload", 10)


def test_rejects_empty_file() -> None:
    with pytest.raises(UnprocessableFileError):
        validate_upload("empty.txt", "text/plain", 0)


def test_rejects_oversized_file() -> None:
    huge = 10_000 * 1024 * 1024
    with pytest.raises(UnprocessableFileError):
        validate_upload("big.pdf", "application/pdf", huge)


def test_sanitize_filename_removes_unsafe_chars() -> None:
    assert sanitize_filename("../../etc/passwd") == "etc_passwd"
    assert sanitize_filename("my file (1).pdf") == "my_file_1_.pdf"
    assert sanitize_filename("") == "upload"


def test_spooled_upload_is_checked_before_publication(tmp_path):
    from io import BytesIO
    from app.utils.storage import store_upload

    target = tmp_path / "document"
    with pytest.raises(UnprocessableFileError):
        store_upload(BytesIO(b"fake PDF"), target, "pdf")
    assert list(tmp_path.iterdir()) == []
    _, size = store_upload(BytesIO(b"hello"), target, "txt")
    assert size == 5
    assert target.read_bytes() == b"hello"
