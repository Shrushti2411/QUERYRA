"""Cached SentenceTransformer model loading and tokenizer reconciliation."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from backend.app.chunking.schemas import ChunkingConfig
from backend.app.chunking.tokenizers import CallableTokenCounter
from backend.app.embeddings.schemas import EmbeddingModelInfo

_MODEL_LOCK = Lock()
_MODEL_CACHE: dict[tuple[str, str | None], SentenceTransformer] = {}


def get_embedding_model(
    model_name: str = "intfloat/multilingual-e5-small",
    device: str | None = None,
) -> SentenceTransformer:
    """Load a SentenceTransformer model once per (model_name, device) and reuse it.

    Checks local cache first (`local_files_only=True`) to avoid network retry delays
    when offline, falling back to downloading from Hugging Face on a cache miss.
    """
    from sentence_transformers import SentenceTransformer

    cache_key = (model_name, device)
    with _MODEL_LOCK:
        if cache_key not in _MODEL_CACHE:
            try:
                _MODEL_CACHE[cache_key] = SentenceTransformer(
                    model_name, device=device, local_files_only=True
                )
            except Exception:
                _MODEL_CACHE[cache_key] = SentenceTransformer(
                    model_name, device=device
                )
        return _MODEL_CACHE[cache_key]


def clear_model_cache() -> None:
    """Clear the in-memory model cache (primarily for tests)."""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


def get_model_tokenizer(model: SentenceTransformer) -> Any:
    """Return the underlying HuggingFace tokenizer attached to `model`."""
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError(
            "Loaded SentenceTransformer model does not expose a tokenizer."
        )
    return tokenizer


def compute_safe_chunk_token_limit(
    model: SentenceTransformer,
    passage_prefix: str = "passage: ",
    query_prefix: str = "query: ",
) -> int:
    """Compute max unprefixed chunk tokens that safely fit in `model.max_seq_length`.

    Reserves tokens for:
    - Model special tokens (e.g., <s> and </s> -> typically 2 tokens)
    - Worst-case prefix length (`passage: ` or `query: `)
    - A 1-token safety buffer for SentencePiece/WordPiece boundary merges
    """
    tokenizer = get_model_tokenizer(model)
    max_seq_len = int(model.max_seq_length)

    special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
    passage_prefix_tokens = len(
        tokenizer.encode(passage_prefix, add_special_tokens=False)
    )
    query_prefix_tokens = len(
        tokenizer.encode(query_prefix, add_special_tokens=False)
    )
    prefix_overhead = max(passage_prefix_tokens, query_prefix_tokens)

    safe_limit = max_seq_len - special_tokens - prefix_overhead - 1
    return max(1, safe_limit)


def get_model_token_counter(
    model: SentenceTransformer,
    model_name: str = "intfloat/multilingual-e5-small",
) -> CallableTokenCounter:
    """Wrap the embedding model's real tokenizer for Milestone 2's AdaptiveChunker."""
    tokenizer = get_model_tokenizer(model)

    def _encode_raw(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    return CallableTokenCounter(
        tokenize_fn=_encode_raw,
        tokenizer_name=f"hf_tokenizer:{model_name}",
    )


def build_reconciled_chunking_config(
    model: SentenceTransformer,
    target_tokens: int = 400,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
    passage_prefix: str = "passage: ",
    query_prefix: str = "query: ",
) -> ChunkingConfig:
    """Create a `ChunkingConfig` reconciled with the model's real max sequence length."""
    safe_limit = compute_safe_chunk_token_limit(
        model=model,
        passage_prefix=passage_prefix,
        query_prefix=query_prefix,
    )
    return ChunkingConfig(
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        model_max_tokens=safe_limit,
    )


def resolve_embedding_dimension(model: SentenceTransformer) -> int:
    """Return embedding dimension using the non-deprecated API when available."""
    if hasattr(model, "get_embedding_dimension"):
        return int(model.get_embedding_dimension())
    return int(model.get_sentence_embedding_dimension())


def get_model_info(
    model: SentenceTransformer,
    model_name: str,
    passage_prefix: str = "passage: ",
    query_prefix: str = "query: ",
) -> EmbeddingModelInfo:
    """Return introspected metadata for a loaded embedding model."""
    return EmbeddingModelInfo(
        model_name=model_name,
        embedding_dimension=resolve_embedding_dimension(model),
        max_seq_length=int(model.max_seq_length),
        safe_chunk_token_limit=compute_safe_chunk_token_limit(
            model=model,
            passage_prefix=passage_prefix,
            query_prefix=query_prefix,
        ),
        tokenizer_name=f"hf_tokenizer:{model_name}",
    )
