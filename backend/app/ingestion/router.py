"""FastAPI router for PDF upload, indexing, listing, and deletion."""

from pathlib import Path
import re
import logging

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse

from backend.app.chunking import AdaptiveChunker
from backend.app.ingestion.pdf_extractor import (
    EmptyPDFError,
    PDFExtractionError,
    PDFValidationError,
    extract_text_from_pdf,
    validate_pdf_upload,
)
from backend.app.ingestion.schemas import PDFUploadResponse
from backend.app.retrieval import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentNotFoundError,
    DuplicateDocumentError,
    compute_file_hash,
    get_shared_embedding_service,
    get_shared_vector_store,
)

router = APIRouter(prefix="/api/documents", tags=["Documents"])
logger = logging.getLogger(__name__)


def _build_document_id(filename: str, file_hash: str) -> str:
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_") or "document"
    return f"{slug[:32]}_{file_hash[:10]}"


@router.post(
    "/upload",
    response_model=PDFUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload, extract, chunk, embed, and index a PDF",
)
async def upload_pdf(
    file: UploadFile = File(..., description="Single PDF document to extract and index."),
    index: bool = Query(
        default=True,
        description="When true, chunk, embed, and store the PDF in ChromaDB.",
    ),
) -> PDFUploadResponse:
    """Accept one PDF file, validate/extract text, and index into ChromaDB."""
    stage = "reading upload"
    try:
        file_bytes = await file.read()
    finally:
        await file.close()

    try:
        stage = "validation"
        clean_filename = validate_pdf_upload(
            filename=file.filename,
            file_bytes=file_bytes,
            content_type=file.content_type,
        )
        file_hash = compute_file_hash(file_bytes)
        vector_store = get_shared_vector_store() if index else None

        if index and vector_store is not None:
            existing = vector_store.find_by_hash(file_hash)
            if existing is not None:
                vector_store.save_original_pdf(existing.document_id, file_bytes)
                return PDFUploadResponse(
                    filename=existing.filename,
                    total_pages=existing.total_pages,
                    extracted_text="",
                    pages=[],
                    document_id=existing.document_id,
                    chunk_count=existing.chunk_count,
                    uploaded_at=existing.uploaded_at,
                    status=existing.status,
                    duplicate=True,
                )

        stage = "PDF text extraction"
        extraction = extract_text_from_pdf(
            file_bytes=file_bytes,
            filename=clean_filename,
        )

        if not index or vector_store is None:
            return extraction

        doc_id = _build_document_id(clean_filename, file_hash)
        stage = "embedding generation"
        embedding_service = get_shared_embedding_service()

        # Reconcile chunking with the embedding model's exact tokenizer & 512-token limit.
        chunk_config = embedding_service.get_reconciled_chunking_config(
            target_tokens=400,
            max_tokens=500,
            overlap_tokens=50,
        )
        chunker = AdaptiveChunker(
            config=chunk_config,
            tokenizer=embedding_service.get_chunk_token_counter(),
        )
        chunk_result = chunker.chunk_document(extraction, document_id=doc_id)
        if chunk_result.total_chunks == 0:
            raise EmptyPDFError(
                f"PDF '{clean_filename}' produced 0 chunks after normalization."
            )

        # Generate passage embeddings once and store directly in ChromaDB.
        batch_embeddings = embedding_service.embed_chunks(chunk_result.chunks)
        stage = "ChromaDB indexing"
        record = vector_store.add_document(
            document_id=doc_id,
            filename=clean_filename,
            file_hash=file_hash,
            total_pages=extraction.total_pages,
            chunks=chunk_result.chunks,
            embeddings=batch_embeddings.embeddings,
        )
        try:
            vector_store.save_original_pdf(doc_id, file_bytes)
        except OSError:
            vector_store.delete_document(doc_id)
            raise

        return PDFUploadResponse(
            filename=extraction.filename,
            total_pages=extraction.total_pages,
            extracted_text=extraction.extracted_text,
            pages=extraction.pages,
            document_id=record.document_id,
            chunk_count=record.chunk_count,
            uploaded_at=record.uploaded_at,
            status=record.status,
        )
    except PDFValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except OSError as exc:
        logger.exception("Could not persist original PDF '%s'.", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="PDF was indexed but its original file could not be persisted. Check backend storage permissions.",
        ) from exc
    except (EmptyPDFError, PDFExtractionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("PDF upload failed during %s.", stage)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"PDF upload failed during {stage}. Check backend logs for details.",
        ) from exc


@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List indexed PDF documents",
)
def list_documents() -> DocumentListResponse:
    """Return metadata for all documents currently indexed in ChromaDB."""
    vector_store = get_shared_vector_store()
    records = vector_store.list_documents()
    return DocumentListResponse(
        total_documents=len(records),
        documents=records,
    )


@router.get(
    "/{document_id}/file",
    response_class=FileResponse,
    summary="Open the stored original PDF",
)
def get_original_pdf(document_id: str) -> FileResponse:
    """Serve the original PDF when it was persisted with the indexed document."""
    vector_store = get_shared_vector_store()
    try:
        record = vector_store.get_document(document_id)
        path = vector_store.get_original_pdf_path(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if path is None:
        raise HTTPException(
            status_code=404,
            detail="The original PDF is unavailable; this legacy document remains searchable by its indexed text.",
        )
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=record.filename,
        content_disposition_type="inline",
    )


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete a document and its vectors",
)
def delete_document(document_id: str) -> DocumentDeleteResponse:
    """Remove an indexed document and all of its vector chunks from ChromaDB."""
    vector_store = get_shared_vector_store()
    try:
        record, deleted_count = vector_store.delete_document(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return DocumentDeleteResponse(
        status="deleted",
        document_id=record.document_id,
        filename=record.filename,
        deleted_chunks=deleted_count,
    )
