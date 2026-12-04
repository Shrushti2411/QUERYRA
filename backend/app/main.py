"""FastAPI entry point for the QUERYRA RAG backend and static frontend."""

import logging
from pathlib import Path
from time import perf_counter

_STARTUP_STARTED_AT = perf_counter()
_LOGGER = logging.getLogger("uvicorn.error")
_LOGGER.info("QUERYRA startup stage: importing application modules.")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.app.config import get_settings
from backend.app.conversations import router as conversations_router
from backend.app.generation.router import router as generation_router
from backend.app.ingestion.router import router as ingestion_router
from backend.app.retrieval import get_shared_vector_store
from backend.app.retrieval.router import router as retrieval_router

_LOGGER.info(
    "QUERYRA startup stage: application modules imported in %.2fs.",
    perf_counter() - _STARTUP_STARTED_AT,
)

settings = get_settings()
FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"


class HealthResponse(BaseModel):
    """Schema describing the JSON returned by GET /health."""

    status: str
    service: str
    tagline: str
    version: str
    environment: str
    message: str
    groq_configured: bool
    indexed_documents: int


app = FastAPI(
    title=f"{settings.app_name} — {settings.app_tagline}",
    description=settings.app_description,
    version=settings.app_version,
    debug=settings.debug,
)

# Enable CORS so the frontend works both via http://127.0.0.1:8000 and local file:// preview
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register modular API routers
app.include_router(ingestion_router)
app.include_router(retrieval_router)
app.include_router(generation_router)
app.include_router(conversations_router)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check API health",
)
def health_check() -> HealthResponse:
    """Confirm that the QUERYRA FastAPI server is running and report RAG status."""
    try:
        doc_count = len(get_shared_vector_store().list_documents())
    except Exception:
        doc_count = 0

    return HealthResponse(
        status="ok",
        service=settings.app_name,
        tagline=settings.app_tagline,
        version=settings.app_version,
        environment=settings.app_env,
        message="QUERYRA RAG API is running.",
        groq_configured=bool(settings.groq_api_key and settings.groq_api_key.strip()),
        indexed_documents=doc_count,
    )


# Serve the vanilla HTML/CSS/JS frontend at root without shadowing /api/* or /docs
if FRONTEND_DIR.exists():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="frontend",
    )

_LOGGER.info(
    "QUERYRA startup stage: FastAPI app ready in %.2fs.",
    perf_counter() - _STARTUP_STARTED_AT,
)
