"""Pydantic schemas for the PDF ingestion endpoints."""

from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Extracted text and metadata for a single PDF page."""

    page_number: int = Field(..., ge=1, description="1-based page index in the PDF.")
    text: str = Field(..., description="Cleaned text extracted from this page.")
    char_count: int = Field(..., ge=0, description="Number of characters on this page.")


class PDFUploadResponse(BaseModel):
    """Structured response returned after PDF extraction and indexing."""

    filename: str = Field(..., description="Original uploaded PDF filename.")
    total_pages: int = Field(..., ge=1, description="Total number of pages in the PDF.")
    extracted_text: str = Field(..., description="Full document text joined across pages.")
    pages: list[PageContent] = Field(
        ...,
        description="Page-by-page extracted text entries.",
    )
    document_id: str | None = Field(
        default=None,
        description="Assigned document identifier when indexed into ChromaDB.",
    )
    chunk_count: int = Field(
        default=0,
        ge=0,
        description="Number of adaptive chunks generated and stored.",
    )
    uploaded_at: str | None = Field(
        default=None,
        description="UTC ISO-8601 timestamp when indexed.",
    )
    status: str = Field(
        default="extracted",
        description="Processing status ('extracted' or 'indexed').",
    )
    duplicate: bool = Field(
        default=False,
        description="Whether this upload reused an already-indexed document.",
    )
