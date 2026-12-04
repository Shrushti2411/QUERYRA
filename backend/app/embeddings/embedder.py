"""Embedding service for QUERYRA using Sentence Transformers.

Enforces E5 asymmetric prefixes (`passage: ` / `query: `), strict pre-encoding
token validation to prevent silent truncation, and L2-normalized outputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from backend.app.chunking.schemas import Chunk, ChunkingConfig
from backend.app.chunking.tokenizers import CallableTokenCounter
from backend.app.config import get_settings
from backend.app.embeddings.model_loader import (
    build_reconciled_chunking_config,
    get_embedding_model,
    get_model_info,
    get_model_token_counter,
    get_model_tokenizer,
    resolve_embedding_dimension,
)
from backend.app.embeddings.schemas import (
    BatchEmbeddingResult,
    EmbeddingConfig,
    EmbeddingModelInfo,
    EmbeddingResult,
)


class EmptyEmbeddingInputError(ValueError):
    """Raised when an empty or whitespace-only text is passed for embedding."""


class InputTooLongError(ValueError):
    """Raised when a prefixed input exceeds the model's max_seq_length."""

    def __init__(self, token_count: int, max_seq_length: int, prefix: str) -> None:
        self.token_count = token_count
        self.max_seq_length = max_seq_length
        self.prefix = prefix
        super().__init__(
            f"Prefixed input ('{prefix.strip()}') has {token_count} tokens, "
            f"exceeding the model's max_seq_length of {max_seq_length}. "
            "Reduce chunk size to prevent silent truncation."
        )


def _default_config_from_settings() -> EmbeddingConfig:
    settings = get_settings()
    return EmbeddingConfig(
        model_name=settings.embedding_model_name,
        passage_prefix=settings.embedding_passage_prefix,
        query_prefix=settings.embedding_query_prefix,
        normalize_embeddings=settings.embedding_normalize,
        batch_size=settings.embedding_batch_size,
        device=settings.embedding_device,
    )


class EmbeddingService:
    """High-level embedding wrapper that validates token limits and prefixes."""

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        model: SentenceTransformer | None = None,
    ) -> None:
        self.config = config or _default_config_from_settings()
        self._model = model

    @property
    def model(self) -> SentenceTransformer:
        """Lazily fetch the cached SentenceTransformer model (loaded once)."""
        if self._model is None:
            self._model = get_embedding_model(
                model_name=self.config.model_name,
                device=self.config.device,
            )
        return self._model

    @property
    def max_seq_length(self) -> int:
        return int(self.model.max_seq_length)

    @property
    def embedding_dimension(self) -> int:
        return resolve_embedding_dimension(self.model)

    def get_info(self) -> EmbeddingModelInfo:
        """Return model dimension, max sequence length, and safe chunk limit."""
        return get_model_info(
            model=self.model,
            model_name=self.config.model_name,
            passage_prefix=self.config.passage_prefix,
            query_prefix=self.config.query_prefix,
        )

    def get_chunk_token_counter(self) -> CallableTokenCounter:
        """Return a `TokenCounter` backed by the actual model tokenizer."""
        return get_model_token_counter(
            model=self.model,
            model_name=self.config.model_name,
        )

    def get_reconciled_chunking_config(
        self,
        target_tokens: int = 400,
        max_tokens: int = 500,
        overlap_tokens: int = 50,
    ) -> ChunkingConfig:
        """Return `ChunkingConfig` clamped to the model's safe chunk token budget."""
        return build_reconciled_chunking_config(
            model=self.model,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            passage_prefix=self.config.passage_prefix,
            query_prefix=self.config.query_prefix,
        )

    def count_prefixed_tokens(self, text: str, prefix: str) -> int:
        """Count exact tokens of `prefix + text` including model special tokens."""
        tokenizer = get_model_tokenizer(self.model)
        prefixed = f"{prefix}{text}"
        encoded = tokenizer(
            prefixed,
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )
        return len(encoded["input_ids"])

    def validate_and_prefix(self, text: str, prefix: str) -> tuple[str, int]:
        """Validate non-empty input and verify prefixed tokens <= max_seq_length."""
        if not text or not text.strip():
            raise EmptyEmbeddingInputError("Cannot embed empty or whitespace-only text.")

        cleaned = text.strip()
        token_count = self.count_prefixed_tokens(cleaned, prefix)
        max_len = self.max_seq_length
        if token_count > max_len:
            raise InputTooLongError(
                token_count=token_count,
                max_seq_length=max_len,
                prefix=prefix,
            )

        return f"{prefix}{cleaned}", token_count

    def embed_passage(self, text: str) -> EmbeddingResult:
        """Embed a single document chunk using the `passage: ` prefix."""
        prefixed_text, token_count = self.validate_and_prefix(
            text=text,
            prefix=self.config.passage_prefix,
        )
        vector = self._encode_batch([prefixed_text])[0]
        return EmbeddingResult(
            model_name=self.config.model_name,
            dimension=len(vector),
            model_max_seq_length=self.max_seq_length,
            prefixed_token_count=token_count,
            normalized=self.config.normalize_embeddings,
            embedding=vector,
        )

    def embed_query(self, text: str) -> EmbeddingResult:
        """Embed a single user question using the `query: ` prefix."""
        prefixed_text, token_count = self.validate_and_prefix(
            text=text,
            prefix=self.config.query_prefix,
        )
        vector = self._encode_batch([prefixed_text])[0]
        return EmbeddingResult(
            model_name=self.config.model_name,
            dimension=len(vector),
            model_max_seq_length=self.max_seq_length,
            prefixed_token_count=token_count,
            normalized=self.config.normalize_embeddings,
            embedding=vector,
        )

    def embed_passages(self, texts: Sequence[str]) -> BatchEmbeddingResult:
        """Validate and batch-embed multiple document chunks."""
        if not texts:
            return BatchEmbeddingResult(
                model_name=self.config.model_name,
                dimension=self.embedding_dimension,
                model_max_seq_length=self.max_seq_length,
                count=0,
                normalized=self.config.normalize_embeddings,
                token_counts=[],
                embeddings=[],
            )

        prefixed_texts: list[str] = []
        token_counts: list[int] = []
        for text in texts:
            prefixed, tok_count = self.validate_and_prefix(
                text=text,
                prefix=self.config.passage_prefix,
            )
            prefixed_texts.append(prefixed)
            token_counts.append(tok_count)

        vectors = self._encode_batch(prefixed_texts)
        return BatchEmbeddingResult(
            model_name=self.config.model_name,
            dimension=self.embedding_dimension,
            model_max_seq_length=self.max_seq_length,
            count=len(vectors),
            normalized=self.config.normalize_embeddings,
            token_counts=token_counts,
            embeddings=vectors,
        )

    def embed_chunks(self, chunks: Sequence[Chunk]) -> BatchEmbeddingResult:
        """Batch-embed `Chunk` objects produced by Milestone 2 AdaptiveChunker."""
        return self.embed_passages([chunk.text for chunk in chunks])

    def _encode_batch(self, prefixed_texts: list[str]) -> list[list[float]]:
        raw = self.model.encode(
            prefixed_texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if not np.all(np.isfinite(arr)):
            raise RuntimeError("Embedding model produced non-finite values (NaN or Inf).")
        return arr.tolist()
