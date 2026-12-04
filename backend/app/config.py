"""Application configuration for QUERYRA.

Loads environment variables from a local `.env` file (if present) and
exposes strongly-typed settings via Pydantic so other backend modules
never read raw environment variables directly.
"""

from functools import lru_cache
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

# Resolve the project root directory (QUERYRA/) from backend/app/config.py
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Load variables from QUERYRA/.env into os.environ if the file exists.
# In production, real environment variables take precedence automatically.
load_dotenv(dotenv_path=BASE_DIR / ".env")


class Settings(BaseModel):
    """Typed configuration values for the QUERYRA backend."""

    app_name: str = "QUERYRA"
    app_tagline: str = "Your Knowledge. Connected."
    app_description: str = (
        "QUERYRA is a modular Retrieval-Augmented Generation (RAG) document "
        "intelligence API for uploading documents, retrieving relevant context, "
        "and generating grounded answers with source references."
    )
    app_version: str = "0.1.0"
    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    debug: bool = True

    # Embedding model configuration (Milestone 3)
    embedding_model_name: str = "intfloat/multilingual-e5-small"
    embedding_passage_prefix: str = "passage: "
    embedding_query_prefix: str = "query: "
    embedding_normalize: bool = True
    embedding_batch_size: int = 32
    embedding_device: str | None = None

    # ChromaDB & Retrieval configuration (Milestones 4 & 5)
    chroma_persist_directory: str = str(BASE_DIR / "chroma_db")
    chroma_collection_name: str = "queryra_documents"
    retrieval_top_k: int = 5
    retrieval_min_similarity: float = 0.78

    # Groq LLM generation configuration (Milestone 6)
    groq_api_key: str | None = None
    groq_model_name: str = "openai/gpt-oss-20b"
    groq_temperature: float = 0.1
    groq_max_tokens: int = 4096
    groq_timeout_seconds: float = 30.0


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from environment variables."""
    return Settings(
        app_name=os.getenv("APP_NAME", "QUERYRA"),
        app_tagline=os.getenv("APP_TAGLINE", "Your Knowledge. Connected."),
        app_env=os.getenv("APP_ENV", "development"),
        app_host=os.getenv("APP_HOST", "127.0.0.1"),
        app_port=int(os.getenv("APP_PORT", "8000")),
        debug=os.getenv("DEBUG", "true").lower() in {"1", "true", "yes"},
        embedding_model_name=os.getenv(
            "EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small"
        ),
        embedding_passage_prefix=os.getenv("EMBEDDING_PASSAGE_PREFIX", "passage: "),
        embedding_query_prefix=os.getenv("EMBEDDING_QUERY_PREFIX", "query: "),
        embedding_normalize=os.getenv("EMBEDDING_NORMALIZE", "true").lower()
        in {"1", "true", "yes"},
        embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "32")),
        embedding_device=os.getenv("EMBEDDING_DEVICE") or None,
        chroma_persist_directory=os.getenv(
            "CHROMA_PERSIST_DIRECTORY", str(BASE_DIR / "chroma_db")
        ),
        chroma_collection_name=os.getenv(
            "CHROMA_COLLECTION_NAME", "queryra_documents"
        ),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "5")),
        retrieval_min_similarity=float(
            os.getenv("RETRIEVAL_MIN_SIMILARITY", "0.78")
        ),
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_model_name=os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-20b"),
        groq_temperature=float(os.getenv("GROQ_TEMPERATURE", "0.1")),
        groq_max_tokens=int(os.getenv("GROQ_MAX_TOKENS", "4096")),
        groq_timeout_seconds=float(os.getenv("GROQ_TIMEOUT_SECONDS", "30.0")),
    )
