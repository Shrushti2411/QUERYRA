"""Vector storage and semantic retrieval package for QUERYRA."""

from backend.app.retrieval.retriever import (
    RetrieverService,
    get_shared_embedding_service,
    get_shared_vector_store,
)
from backend.app.retrieval.schemas import (
    DocumentDeleteResponse,
    DocumentListResponse,
    IndexedDocumentRecord,
    RetrievalHit,
    RetrievalRequest,
    RetrievalResponse,
)
from backend.app.retrieval.vector_store import (
    ChromaVectorStore,
    DocumentNotFoundError,
    DuplicateDocumentError,
    EmbeddingDimensionMismatchError,
    compute_file_hash,
)

__all__ = [
    "ChromaVectorStore",
    "DocumentDeleteResponse",
    "DocumentListResponse",
    "DocumentNotFoundError",
    "DuplicateDocumentError",
    "EmbeddingDimensionMismatchError",
    "IndexedDocumentRecord",
    "RetrievalHit",
    "RetrievalRequest",
    "RetrievalResponse",
    "RetrieverService",
    "compute_file_hash",
    "get_shared_embedding_service",
    "get_shared_vector_store",
]
