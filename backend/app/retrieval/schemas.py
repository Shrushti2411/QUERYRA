"""Pydantic schemas for ChromaDB vector storage and semantic retrieval."""

from pydantic import BaseModel, Field


class IndexedDocumentRecord(BaseModel):
    """Persistent metadata record for an indexed PDF document."""

    document_id: str
    filename: str
    file_hash: str
    total_pages: int = Field(..., ge=1)
    chunk_count: int = Field(..., ge=1)
    uploaded_at: str
    status: str = "indexed"
    embedding_model: str
    original_file_available: bool = False


class DocumentListResponse(BaseModel):
    """Response wrapper for listing indexed documents."""

    total_documents: int = Field(..., ge=0)
    documents: list[IndexedDocumentRecord] = Field(default_factory=list)


class DocumentDeleteResponse(BaseModel):
    """Confirmation returned after deleting a document and its vectors."""

    status: str = "deleted"
    document_id: str
    filename: str
    deleted_chunks: int = Field(..., ge=0)


class RetrievalHit(BaseModel):
    """A single ranked chunk returned by semantic retrieval."""

    chunk_id: str
    document_id: str
    filename: str
    text: str
    page_numbers: list[int] = Field(default_factory=list)
    section_title: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    content_type: str = "prose"
    chunk_index: int = Field(..., ge=0)
    distance: float
    similarity: float


class RetrievalRequest(BaseModel):
    """Request payload for POST /api/retrieval/search."""

    question: str = Field(..., min_length=1, description="Natural-language query.")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=25,
        description="Maximum number of relevant chunks to return.",
    )
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict semantic search.",
    )
    min_similarity: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional cosine similarity threshold for filtering unrelated hits.",
    )


class RetrievalResponse(BaseModel):
    """Ranked semantic search results returned by the retrieval pipeline."""

    question: str
    top_k: int
    embedding_model: str
    filtered_document_ids: list[str] | None = None
    total_hits: int = Field(..., ge=0)
    has_relevant_context: bool
    message: str
    hits: list[RetrievalHit] = Field(default_factory=list)
