"""Text extraction from supported document formats.

Each extractor is synchronous and CPU-bound; they run inside Celery worker
processes (the ocr / indexing queues), never inside the API event loop. The
public :func:`extract_text` dispatches on the canonical extension.
"""

from __future__ import annotations

from pathlib import Path

from app.config import settings
from app.core.exceptions import UnprocessableFileError
from app.core.logging import get_logger

logger = get_logger(__name__)


def extract_text(path: str, extension: str) -> str:
    """Extract raw text from a file given its canonical extension."""
    file_path = Path(path)
    if not file_path.exists():
        raise UnprocessableFileError(f"File not found for extraction: {path}")

    dispatch = {
        "pdf": _extract_pdf,
        "docx": _extract_docx,
        "txt": _extract_plain,
        "md": _extract_plain,
        "png": _extract_image,
        "jpg": _extract_image,
        "tiff": _extract_image,
        "webp": _extract_image,
    }
    extractor = dispatch.get(extension)
    if extractor is None:
        raise UnprocessableFileError(f"No extractor for extension: {extension}")
    return extractor(file_path)


def _extract_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _extract_docx(path: Path) -> str:
    from docx import Document as DocxDocument

    document = DocxDocument(str(path))
    paragraphs = [p.text for p in document.paragraphs if p.text]
    # Include table cell text which python-docx keeps separate from paragraphs.
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text for cell in row.cells if cell.text]
            if cells:
                paragraphs.append(" | ".join(cells))
    return "\n".join(paragraphs)


def _extract_plain(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _extract_image(path: Path) -> str:
    """Run Tesseract OCR over an image."""
    import pytesseract
    from PIL import Image

    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    with Image.open(path) as image:
        text = pytesseract.image_to_string(image, lang=settings.ocr_language)
    logger.info("ocr_extracted", path=str(path), chars=len(text))
    return text


def extract_pages(path: str, extension: str):
    if extension != "pdf":
        yield None, extract_text(path, extension)
        return
    from pypdf import PdfReader

    for number, page in enumerate(PdfReader(path).pages, 1):
        yield number, page.extract_text() or ""
