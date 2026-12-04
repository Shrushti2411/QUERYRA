"""FastAPI router for semantic retrieval endpoints."""

from fastapi import APIRouter, HTTPException, status

from backend.app.embeddings import EmptyEmbeddingInputError, InputTooLongError
from backend.app.retrieval.retriever import RetrieverService
from backend.app.retrieval.schemas import RetrievalRequest, RetrievalResponse

router = APIRouter(prefix="/api/retrieval", tags=["Retrieval"])


@router.post(
    "/search",
    response_model=RetrievalResponse,
    status_code=status.HTTP_200_OK,
    summary="Search indexed document chunks semantically",
)
def search_chunks(payload: RetrievalRequest) -> RetrievalResponse:
    """Embed a user question and return ranked chunks from ChromaDB."""
    retriever = RetrieverService()
    try:
        return retriever.retrieve(
            question=payload.question,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            min_similarity=payload.min_similarity,
        )
    except (EmptyEmbeddingInputError, InputTooLongError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
