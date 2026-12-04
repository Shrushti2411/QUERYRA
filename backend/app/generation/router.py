"""FastAPI router for grounded RAG chat generation."""

from fastapi import APIRouter, HTTPException, status

from backend.app.embeddings import EmptyEmbeddingInputError, InputTooLongError
from backend.app.generation.llm_client import (
    GroqRAGGenerator,
    LLMAuthenticationError,
    LLMGenerationError,
    LLMRateLimitError,
    LLMTimeoutError,
    MissingGroqAPIKeyError,
)
from backend.app.generation.schemas import ChatQueryRequest, ChatQueryResponse

router = APIRouter(prefix="/api/chat", tags=["Chat"])


@router.post(
    "/query",
    response_model=ChatQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Answer a question grounded in uploaded documents",
)
def query_documents(payload: ChatQueryRequest) -> ChatQueryResponse:
    """Run Retrieval -> Context Prompt -> Groq LLM -> Grounded Answer + Citations."""
    generator = GroqRAGGenerator()
    try:
        return generator.answer_question(
            question=payload.question,
            document_ids=payload.document_ids,
            top_k=payload.top_k,
        )
    except (EmptyEmbeddingInputError, InputTooLongError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except MissingGroqAPIKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except LLMTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        ) from exc
    except (LLMAuthenticationError, LLMGenerationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
