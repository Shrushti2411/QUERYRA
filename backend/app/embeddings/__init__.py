"""Embedding and vector similarity package for QUERYRA."""

from backend.app.embeddings.embedder import (
    EmbeddingService,
    EmptyEmbeddingInputError,
    InputTooLongError,
)
from backend.app.embeddings.model_loader import (
    build_reconciled_chunking_config,
    clear_model_cache,
    compute_safe_chunk_token_limit,
    get_embedding_model,
    get_model_info,
    get_model_token_counter,
)
from backend.app.embeddings.schemas import (
    BatchEmbeddingResult,
    EmbeddingConfig,
    EmbeddingModelInfo,
    EmbeddingResult,
)
from backend.app.embeddings.similarity import (
    cosine_similarity,
    cosine_similarity_matrix,
    l2_norm,
)

__all__ = [
    "BatchEmbeddingResult",
    "EmbeddingConfig",
    "EmbeddingModelInfo",
    "EmbeddingResult",
    "EmbeddingService",
    "EmptyEmbeddingInputError",
    "InputTooLongError",
    "build_reconciled_chunking_config",
    "clear_model_cache",
    "compute_safe_chunk_token_limit",
    "cosine_similarity",
    "cosine_similarity_matrix",
    "get_embedding_model",
    "get_model_info",
    "get_model_token_counter",
    "l2_norm",
]
