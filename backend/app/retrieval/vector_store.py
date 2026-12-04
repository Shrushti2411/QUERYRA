"""Persistent ChromaDB vector store and document registry for QUERYRA."""

from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from threading import Lock

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.app.chunking.schemas import Chunk
from backend.app.config import get_settings
from backend.app.retrieval.schemas import IndexedDocumentRecord, RetrievalHit


class DuplicateDocumentError(ValueError):
    """Raised when attempting to index a PDF that is already stored."""


class DocumentNotFoundError(KeyError):
    """Raised when a requested document ID does not exist in the store."""


class EmbeddingDimensionMismatchError(ValueError):
    """Raised when chunk and embedding counts do not match."""


def compute_file_hash(file_bytes: bytes) -> str:
    """Return a deterministic SHA-256 hex digest of PDF bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


class ChromaVectorStore:
    """Manages persistent ChromaDB chunk vectors and document-level metadata."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        embedding_model_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = Path(
            persist_directory or settings.chroma_persist_directory
        )
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.collection_name = collection_name or settings.chroma_collection_name
        self.embedding_model_name = (
            embedding_model_name or settings.embedding_model_name
        )
        self._registry_path = self.persist_dir / "documents_registry.json"
        self._original_files_dir = self.persist_dir / "original_pdfs"
        self._lock = Lock()

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.embedding_model_name,
            },
        )
        collection_model = (self._collection.metadata or {}).get("embedding_model")
        if collection_model and collection_model != self.embedding_model_name:
            raise ValueError(
                f"Chroma collection '{self.collection_name}' uses embedding model "
                f"'{collection_model}', which conflicts with '{self.embedding_model_name}'."
            )

    def _load_registry(self) -> dict[str, dict]:
        if not self._registry_path.exists():
            return {}
        try:
            data = json.loads(self._registry_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_registry(self, registry: dict[str, dict]) -> None:
        tmp_path = self._registry_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(registry, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(self._registry_path)

    def find_by_hash(self, file_hash: str) -> IndexedDocumentRecord | None:
        """Return an existing document record matching `file_hash`, if present."""
        with self._lock:
            registry = self._load_registry()
            for raw in registry.values():
                if raw.get("file_hash") == file_hash:
                    return IndexedDocumentRecord(**raw)
        return None

    def get_document(self, document_id: str) -> IndexedDocumentRecord:
        """Return metadata for a stored document ID or raise `DocumentNotFoundError`."""
        with self._lock:
            registry = self._load_registry()
            raw = registry.get(document_id)
            if raw is None:
                raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
            record = IndexedDocumentRecord(**raw)
            return record.model_copy(
                update={"original_file_available": self._original_pdf_path(document_id).is_file()}
            )

    def list_documents(self) -> list[IndexedDocumentRecord]:
        """List all indexed documents ordered newest-first."""
        with self._lock:
            registry = self._load_registry()
            records = [
                IndexedDocumentRecord(**raw).model_copy(
                    update={
                        "original_file_available": self._original_pdf_path(
                            raw["document_id"]
                        ).is_file()
                    }
                )
                for raw in registry.values()
            ]
        records.sort(key=lambda r: r.uploaded_at, reverse=True)
        return records

    def _original_pdf_path(self, document_id: str) -> Path:
        file_key = hashlib.sha256(document_id.encode("utf-8")).hexdigest()
        return self._original_files_dir / f"{file_key}.pdf"

    def save_original_pdf(self, document_id: str, file_bytes: bytes) -> bool:
        """Persist original bytes once; the opaque filename is derived from the document ID."""
        with self._lock:
            self._original_files_dir.mkdir(parents=True, exist_ok=True)
            path = self._original_pdf_path(document_id)
            try:
                with path.open("xb") as original_file:
                    original_file.write(file_bytes)
                return True
            except FileExistsError:
                return False
            except OSError:
                path.unlink(missing_ok=True)
                raise

    def get_original_pdf_path(self, document_id: str) -> Path | None:
        """Return a stored original PDF path, or None for legacy/missing binaries."""
        self.get_document(document_id)
        path = self._original_pdf_path(document_id)
        return path if path.is_file() else None

    def count_chunks(self, document_id: str | None = None) -> int:
        """Return total stored chunks globally or for a specific document."""
        if document_id is None:
            return int(self._collection.count())
        result = self._collection.get(where={"document_id": document_id}, include=[])
        return len(result.get("ids", []))

    def add_document(
        self,
        document_id: str,
        filename: str,
        file_hash: str,
        total_pages: int,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> IndexedDocumentRecord:
        """Store chunks and precomputed embeddings for a document in ChromaDB."""
        if not chunks:
            raise ValueError("Cannot index a document with zero chunks.")
        if len(chunks) != len(embeddings):
            raise EmbeddingDimensionMismatchError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        with self._lock:
            registry = self._load_registry()
            if document_id in registry:
                raise DuplicateDocumentError(
                    f"Document ID '{document_id}' is already indexed."
                )
            for existing in registry.values():
                if existing.get("file_hash") == file_hash:
                    raise DuplicateDocumentError(
                        f"File '{filename}' matches already-indexed document "
                        f"'{existing['filename']}' (id: {existing['document_id']})."
                    )

            ids: list[str] = []
            documents: list[str] = []
            metadatas: list[dict] = []
            vectors: list[list[float]] = []

            for chunk, vec in zip(chunks, embeddings, strict=True):
                ids.append(chunk.chunk_id)
                documents.append(chunk.text)
                vectors.append(list(vec))
                metadatas.append(
                    {
                        "document_id": document_id,
                        "filename": filename,
                        "chunk_index": int(chunk.chunk_index),
                        "primary_page": int(chunk.page_numbers[0]),
                        "page_numbers_json": json.dumps(chunk.page_numbers),
                        "section_title": chunk.metadata.section_title or "",
                        "heading_path_json": json.dumps(chunk.metadata.heading_path),
                        "content_type": chunk.metadata.content_type,
                        "token_count": int(chunk.token_count),
                    }
                )

            self._collection.add(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas,
            )

            record = IndexedDocumentRecord(
                document_id=document_id,
                filename=filename,
                file_hash=file_hash,
                total_pages=total_pages,
                chunk_count=len(chunks),
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                status="indexed",
                embedding_model=self.embedding_model_name,
            )
            registry[document_id] = record.model_dump()
            self._save_registry(registry)
            return record

    def get_document_chunks(self, document_id: str) -> list[dict]:
        """Retrieve all stored chunk texts and metadata for a document."""
        result = self._collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
        ids = result.get("ids", [])
        docs = result.get("documents", [])
        metas = result.get("metadatas", [])
        items: list[dict] = []
        for cid, text, meta in zip(ids, docs, metas, strict=True):
            items.append({"chunk_id": cid, "text": text, "metadata": meta})
        items.sort(key=lambda item: int(item["metadata"].get("chunk_index", 0)))
        return items

    def delete_document(self, document_id: str) -> tuple[IndexedDocumentRecord, int]:
        """Remove a document's vectors from ChromaDB and its registry entry."""
        with self._lock:
            registry = self._load_registry()
            raw = registry.get(document_id)
            if raw is None:
                raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

            record = IndexedDocumentRecord(**raw)
            existing = self._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            deleted_count = len(existing.get("ids", []))
            if deleted_count > 0:
                self._collection.delete(where={"document_id": document_id})

            del registry[document_id]
            self._save_registry(registry)
            self._original_pdf_path(document_id).unlink(missing_ok=True)
            return record, deleted_count

    def query(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[RetrievalHit]:
        """Perform cosine similarity search in ChromaDB, optionally filtered by doc IDs."""
        total_available = self.count_chunks()
        if total_available == 0:
            return []

        where_filter: dict | None = None
        if document_ids is not None:
            unique_ids = [doc_id for doc_id in dict.fromkeys(document_ids) if doc_id]
            if not unique_ids:
                return []
            if len(unique_ids) == 1:
                where_filter = {"document_id": unique_ids[0]}
            else:
                where_filter = {"document_id": {"$in": unique_ids}}

            scoped_count = int(
                len(self._collection.get(where=where_filter, include=[]).get("ids", []))
            )
            if scoped_count == 0:
                return []
            effective_k = min(top_k, scoped_count)
        else:
            effective_k = min(top_k, total_available)

        raw = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=effective_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        hits: list[RetrievalHit] = []
        for cid, text, meta, dist in zip(ids, docs, metas, distances, strict=True):
            distance_val = float(dist)
            similarity_val = max(-1.0, min(1.0, 1.0 - distance_val))
            page_numbers = json.loads(meta.get("page_numbers_json", "[1]"))
            heading_path = json.loads(meta.get("heading_path_json", "[]"))
            section_title = meta.get("section_title") or None

            hits.append(
                RetrievalHit(
                    chunk_id=cid,
                    document_id=str(meta.get("document_id", "")),
                    filename=str(meta.get("filename", "")),
                    text=text,
                    page_numbers=page_numbers,
                    section_title=section_title,
                    heading_path=heading_path,
                    content_type=str(meta.get("content_type", "prose")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    distance=distance_val,
                    similarity=similarity_val,
                )
            )

        hits.sort(key=lambda h: h.similarity, reverse=True)
        return hits
