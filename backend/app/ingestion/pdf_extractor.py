"""PDF validation and page-by-page text extraction using PyMuPDF (fitz).

This module is intentionally decoupled from FastAPI HTTP objects so the
extraction logic can be unit-tested directly without an HTTP server.
"""

from pathlib import Path

import pymupdf  # Modern PyMuPDF import (replaces legacy `import fitz`)

from backend.app.ingestion.schemas import PDFUploadResponse, PageContent

MAX_PDF_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB safety limit for starter uploads
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}


class PDFValidationError(Exception):
    """Raised when an uploaded file fails PDF validation checks."""


class EmptyPDFError(Exception):
    """Raised when a PDF has zero pages or no extractable text."""


class PDFExtractionError(Exception):
    """Raised when PyMuPDF cannot open or parse a PDF document."""


def validate_pdf_upload(
    filename: str | None,
    file_bytes: bytes,
    content_type: str | None = None,
    max_bytes: int = MAX_PDF_SIZE_BYTES,
) -> str:
    """Validate filename, size, MIME type, and PDF magic header.

    Returns the sanitized basename of the uploaded file.
    """
    if not filename:
        raise PDFValidationError("Uploaded file is missing a filename.")

    clean_name = Path(filename).name
    if Path(clean_name).suffix.lower() != ".pdf":
        raise PDFValidationError(
            f"Unsupported file type for '{clean_name}'. Only .pdf files are accepted."
        )

    if content_type and content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise PDFValidationError(
            f"Invalid content type '{content_type}'. Expected application/pdf."
        )

    if not file_bytes:
        raise PDFValidationError(f"Uploaded file '{clean_name}' is empty (0 bytes).")

    if len(file_bytes) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise PDFValidationError(
            f"File '{clean_name}' exceeds the {max_mb} MB upload limit."
        )

    # Every valid PDF starts with the '%PDF-' header near byte 0.
    if b"%PDF-" not in file_bytes[:1024]:
        raise PDFValidationError(
            f"File '{clean_name}' does not have a valid PDF signature."
        )

    return clean_name


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> PDFUploadResponse:
    """Extract text page by page from in-memory PDF bytes using PyMuPDF."""
    try:
        # Open directly from memory (no temp file cleanup required).
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.is_encrypted:
                raise PDFValidationError(
                    f"PDF '{filename}' is encrypted or password-protected."
                )

            total_pages = doc.page_count
            if total_pages == 0:
                raise EmptyPDFError(f"PDF '{filename}' contains 0 pages.")

            pages: list[PageContent] = []
            for page_index, page in enumerate(doc, start=1):
                # "text" extracts plain reading-order text per page.
                page_text = page.get_text("text").strip()
                pages.append(
                    PageContent(
                        page_number=page_index,
                        text=page_text,
                        char_count=len(page_text),
                    )
                )
    except (PDFValidationError, EmptyPDFError):
        raise
    except Exception as exc:
        raise PDFExtractionError(
            f"Could not read PDF '{filename}'. The file may be corrupted."
        ) from exc

    combined_text = "\n\n".join(page.text for page in pages if page.text)
    if not combined_text:
        raise EmptyPDFError(
            f"PDF '{filename}' contains no extractable text (it may be blank or scanned images)."
        )

    return PDFUploadResponse(
        filename=filename,
        total_pages=total_pages,
        extracted_text=combined_text,
        pages=pages,
    )
