"""Pydantic data models for QUERYRA's adaptive chunking pipeline."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ChunkingConfig(BaseModel):
    """Configurable sizing and strategy parameters for adaptive chunking."""

    target_tokens: int = Field(
        default=400,
        ge=20,
        description="Desired target size per chunk in tokens.",
    )
    max_tokens: int = Field(
        default=500,
        ge=20,
        description="Hard upper token bound per chunk.",
    )
    overlap_tokens: int = Field(
        default=50,
        ge=0,
        description="Token overlap preserved between consecutive prose chunks.",
    )
    model_max_tokens: int | None = Field(
        default=None,
        ge=20,
        description=(
            "Optional embedding model input token limit. When set, chunks are "
            "clamped to min(max_tokens, model_max_tokens)."
        ),
    )
    preserve_tables: bool = Field(
        default=True,
        description="Keep detected tables coherent instead of splitting like prose.",
    )
    fallback_strategy: Literal["recursive", "fixed"] = Field(
        default="recursive",
        description="Fallback splitting strategy when reliable structure is absent.",
    )

    @model_validator(mode="after")
    def validate_token_bounds(self) -> "ChunkingConfig":
        """Ensure target, max, and overlap bounds are internally consistent."""
        if self.target_tokens > self.max_tokens:
            raise ValueError("target_tokens cannot exceed max_tokens.")
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens must be strictly less than target_tokens.")
        return self

    @property
    def effective_max_tokens(self) -> int:
        """Return the active maximum token cap respecting any embedding model limit."""
        if self.model_max_tokens is None:
            return self.max_tokens
        return min(self.max_tokens, self.model_max_tokens)

    @property
    def effective_target_tokens(self) -> int:
        """Return target tokens clamped to the effective max limit."""
        return min(self.target_tokens, self.effective_max_tokens)


class DocumentBlock(BaseModel):
    """A structurally classified unit extracted from a document page."""

    block_type: Literal["heading", "paragraph", "list", "table", "unstructured"]
    text: str
    page_number: int = Field(..., ge=1)
    section_title: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkMetadata(BaseModel):
    """Domain and provenance metadata attached to each generated chunk."""

    section_title: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    content_type: Literal["prose", "heading", "list", "table", "mixed", "fallback"]
    strategy_used: Literal["structure_aware", "recursive", "table_unit", "fallback"]
    token_estimator: str
    source_filename: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Final chunk unit ready for downstream embedding and vector indexing."""

    chunk_id: str
    document_id: str
    chunk_index: int = Field(..., ge=0)
    text: str = Field(..., min_length=1)
    page_numbers: list[int] = Field(..., min_length=1)
    character_count: int = Field(..., ge=1)
    token_count: int = Field(..., ge=1)
    metadata: ChunkMetadata


class ChunkingResult(BaseModel):
    """Complete output of chunking a document, including diagnostic warnings."""

    document_id: str
    total_chunks: int = Field(..., ge=0)
    chunks: list[Chunk] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
