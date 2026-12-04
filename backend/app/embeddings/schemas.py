"""Pydantic schemas and configuration models for QUERYRA embeddings."""

from pydantic import BaseModel, Field


class EmbeddingConfig(BaseModel):
    """Configuration controlling embedding model loading and encoding behavior."""

    model_name: str = Field(
        default="intfloat/multilingual-e5-small",
        description="HuggingFace or local SentenceTransformer model identifier.",
    )
    passage_prefix: str = Field(
        default="passage: ",
        description="Prefix prepended to document chunks before encoding.",
    )
    query_prefix: str = Field(
        default="query: ",
        description="Prefix prepended to user questions before encoding.",
    )
    normalize_embeddings: bool = Field(
        default=True,
        description="L2-normalize output vectors so unit length ||v||_2 == 1.",
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        description="Batch size passed to SentenceTransformer.encode().",
    )
    device: str | None = Field(
        default=None,
        description="Optional PyTorch device ('cpu', 'cuda'); None auto-detects.",
    )


class EmbeddingModelInfo(BaseModel):
    """Introspected metadata for a loaded embedding model."""

    model_name: str
    embedding_dimension: int = Field(..., ge=1)
    max_seq_length: int = Field(..., ge=1)
    safe_chunk_token_limit: int = Field(..., ge=1)
    tokenizer_name: str


class EmbeddingResult(BaseModel):
    """Single-text embedding output with token validation metadata."""

    model_name: str
    dimension: int = Field(..., ge=1)
    model_max_seq_length: int = Field(..., ge=1)
    prefixed_token_count: int = Field(..., ge=1)
    normalized: bool
    embedding: list[float]


class BatchEmbeddingResult(BaseModel):
    """Batch embedding output preserving order and per-item token counts."""

    model_name: str
    dimension: int = Field(..., ge=1)
    model_max_seq_length: int = Field(..., ge=1)
    count: int = Field(..., ge=0)
    normalized: bool
    token_counts: list[int] = Field(default_factory=list)
    embeddings: list[list[float]] = Field(default_factory=list)
