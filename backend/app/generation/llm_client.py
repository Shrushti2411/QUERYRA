"""Groq LLM generation service for grounded RAG responses."""

from typing import Any

import groq
from groq import Groq

from backend.app.config import get_settings
from backend.app.generation.prompt_builder import build_rag_messages
from backend.app.generation.schemas import ChatQueryResponse, Citation
from backend.app.retrieval.retriever import RetrieverService
from backend.app.retrieval.schemas import RetrievalHit


class MissingGroqAPIKeyError(RuntimeError):
    """Raised when GROQ_API_KEY is missing from environment configuration."""


class LLMAuthenticationError(RuntimeError):
    """Raised when Groq rejects the configured API key."""


class LLMRateLimitError(RuntimeError):
    """Raised when Groq API rate limits are exceeded."""


class LLMTimeoutError(TimeoutError):
    """Raised when a Groq API call times out."""


class LLMGenerationError(RuntimeError):
    """Raised for unexpected Groq API or response errors."""


def _make_excerpt(text: str, max_len: int = 220) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    return f"{cleaned[:max_len].rstrip()}..."


def build_citations(hits: list[RetrievalHit]) -> list[Citation]:
    """Convert retrieved chunks into structured source citations."""
    citations: list[Citation] = []
    for idx, hit in enumerate(hits, start=1):
        citations.append(
            Citation(
                source_index=idx,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                filename=hit.filename,
                page_numbers=hit.page_numbers,
                section_title=hit.section_title,
                similarity=hit.similarity,
                excerpt=_make_excerpt(hit.text),
            )
        )
    return citations


class GroqRAGGenerator:
    """Orchestrates Retrieval -> Controlled Prompt -> Groq LLM -> Citations."""

    def __init__(
        self,
        retriever: RetrieverService | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        client: Any | None = None,
    ) -> None:
        settings = get_settings()
        self.retriever = retriever or RetrieverService()
        self.api_key = api_key if api_key is not None else settings.groq_api_key
        self.model_name = model_name or settings.groq_model_name
        self.temperature = (
            temperature if temperature is not None else settings.groq_temperature
        )
        self.max_tokens = (
            max_tokens if max_tokens is not None else settings.groq_max_tokens
        )
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else settings.groq_timeout_seconds
        )
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key or not self.api_key.strip():
            raise MissingGroqAPIKeyError(
                "GROQ_API_KEY is not configured. Add GROQ_API_KEY to your .env file "
                "in the QUERYRA root directory and restart the backend."
            )
        self._client = Groq(
            api_key=self.api_key.strip(),
            timeout=self.timeout_seconds,
        )
        return self._client

    def answer_question(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
    ) -> ChatQueryResponse:
        """Retrieve relevant context and generate a grounded answer via Groq."""
        retrieval = self.retriever.retrieve(
            question=question,
            top_k=top_k,
            document_ids=document_ids,
        )

        if not retrieval.has_relevant_context:
            return ChatQueryResponse(
                question=retrieval.question,
                answer=(
                    "I could not find this information in the uploaded documents."
                ),
                grounded=False,
                used_llm=False,
                model_name=self.model_name,
                citations=[],
                retrieved_chunks=[],
            )

        client = self._get_client()
        messages = build_rag_messages(retrieval.question, retrieval.hits)

        try:
            completion = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens,
            )
        except groq.AuthenticationError as exc:
            raise LLMAuthenticationError(
                "Groq rejected the configured GROQ_API_KEY."
            ) from exc
        except groq.RateLimitError as exc:
            raise LLMRateLimitError(
                "Groq API rate limit exceeded. Please wait a moment and try again."
            ) from exc
        except groq.APITimeoutError as exc:
            raise LLMTimeoutError(
                f"Groq API request timed out after {self.timeout_seconds}s."
            ) from exc
        except groq.APIError as exc:
            raise LLMGenerationError(f"Groq API error: {exc}") from exc
        except Exception as exc:
            raise LLMGenerationError(
                f"Unexpected error calling Groq API: {exc}"
            ) from exc

        choices = getattr(completion, "choices", None) or []
        answer_text = ""
        finish_reason = None
        if choices:
            choice = choices[0]
            message_obj = getattr(choice, "message", None)
            finish_reason = getattr(choice, "finish_reason", None)
            answer_text = (getattr(message_obj, "content", None) or "").strip()

        if not answer_text:
            if finish_reason == "length":
                raise LLMGenerationError(
                    "Groq reached the completion token limit before producing an answer. "
                    "Increase GROQ_MAX_TOKENS and restart QUERYRA."
                )
            reason_detail = (
                f" (finish_reason={finish_reason!r})" if finish_reason else ""
            )
            raise LLMGenerationError(f"Groq returned an empty response{reason_detail}.")

        citations = build_citations(retrieval.hits)
        return ChatQueryResponse(
            question=retrieval.question,
            answer=answer_text,
            grounded=True,
            used_llm=True,
            model_name=self.model_name,
            citations=citations,
            retrieved_chunks=retrieval.hits,
        )
