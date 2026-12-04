"""Pydantic schemas for grounded RAG answer generation and citations."""

from pydantic import BaseModel, Field

from backend.app.retrieval.schemas import RetrievalHit


class Citation(BaseModel):
    """Source attribution entry linking an answer back to a document and pages."""

    source_index: int = Field(..., ge=1)
    chunk_id: str
    document_id: str
    filename: str
    page_numbers: list[int] = Field(default_factory=list)
    section_title: str | None = None
    similarity: float
    excerpt: str


class ChatQueryRequest(BaseModel):
    """Request body for POST /api/chat/query."""

    question: str = Field(..., min_length=1, description="User question to answer.")
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional document IDs to restrict retrieval context.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for number of retrieved chunks.",
    )


class ChatQueryResponse(BaseModel):
    """Grounded RAG answer along with verifiable citations and retrieved chunks."""

    question: str
    answer: str
    grounded: bool
    used_llm: bool
    model_name: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievalHit] = Field(default_factory=list)
