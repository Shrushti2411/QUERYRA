"""Grounded LLM answer generation package for QUERYRA."""

from backend.app.generation.llm_client import (
    GroqRAGGenerator,
    LLMAuthenticationError,
    LLMGenerationError,
    LLMRateLimitError,
    LLMTimeoutError,
    MissingGroqAPIKeyError,
    build_citations,
)
from backend.app.generation.prompt_builder import (
    RAG_SYSTEM_PROMPT,
    build_rag_messages,
    format_context_block,
    format_page_label,
)
from backend.app.generation.schemas import (
    ChatQueryRequest,
    ChatQueryResponse,
    Citation,
)

__all__ = [
    "ChatQueryRequest",
    "ChatQueryResponse",
    "Citation",
    "GroqRAGGenerator",
    "LLMAuthenticationError",
    "LLMGenerationError",
    "LLMRateLimitError",
    "LLMTimeoutError",
    "MissingGroqAPIKeyError",
    "RAG_SYSTEM_PROMPT",
    "build_citations",
    "build_rag_messages",
    "format_context_block",
    "format_page_label",
]
