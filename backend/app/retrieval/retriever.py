"""Semantic retrieval pipeline connecting query embeddings to ChromaDB."""

from functools import lru_cache

from backend.app.config import get_settings
from backend.app.embeddings import (
    EmbeddingService,
    EmptyEmbeddingInputError,
    InputTooLongError,
)
from backend.app.retrieval.schemas import RetrievalHit, RetrievalResponse
from backend.app.retrieval.vector_store import ChromaVectorStore


@lru_cache
def get_shared_embedding_service() -> EmbeddingService:
    """Return a cached EmbeddingService so the embedding model loads once."""
    return EmbeddingService()


@lru_cache
def get_shared_vector_store() -> ChromaVectorStore:
    """Return a cached persistent ChromaVectorStore instance."""
    return ChromaVectorStore()


class RetrieverService:
    """Executes query embedding -> ChromaDB search -> threshold filtering."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: ChromaVectorStore | None = None,
        default_top_k: int | None = None,
        default_min_similarity: float | None = None,
    ) -> None:
        settings = get_settings()
        self.embedding_service = embedding_service or get_shared_embedding_service()
        self.vector_store = vector_store or get_shared_vector_store()
        self.default_top_k = (
            default_top_k if default_top_k is not None else settings.retrieval_top_k
        )
        self.default_min_similarity = (
            default_min_similarity
            if default_min_similarity is not None
            else settings.retrieval_min_similarity
        )

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
        min_similarity: float | None = None,
    ) -> RetrievalResponse:
        """Embed `question` with the query prefix and return ranked relevant chunks."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise EmptyEmbeddingInputError("Question must not be empty.")

        effective_k = top_k if top_k is not None else self.default_top_k
        threshold = (
            min_similarity
            if min_similarity is not None
            else self.default_min_similarity
        )

        # Embed using the exact same model and asymmetric query prefix.
        query_embedding_result = self.embedding_service.embed_query(cleaned_question)

        raw_hits: list[RetrievalHit] = self.vector_store.query(
            query_embedding=query_embedding_result.embedding,
            top_k=effective_k,
            document_ids=document_ids,
        )

        relevant_hits = [hit for hit in raw_hits if hit.similarity >= threshold]

        if not raw_hits:
            message = "No indexed document chunks matched the requested scope."
        elif not relevant_hits:
            message = (
                "No passages met the relevance threshold "
                f"({threshold:.2f}) in the uploaded documents."
            )
        else:
            message = f"Retrieved {len(relevant_hits)} relevant chunk(s)."

        return RetrievalResponse(
            question=cleaned_question,
            top_k=effective_k,
            embedding_model=self.embedding_service.config.model_name,
            filtered_document_ids=document_ids,
            total_hits=len(relevant_hits),
            has_relevant_context=len(relevant_hits) > 0,
            message=message,
            hits=relevant_hits,
        )
