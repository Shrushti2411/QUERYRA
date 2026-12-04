"""Tests for Milestone 4 (ChromaDB persistence) and Milestone 5 (Retrieval)."""

import tempfile
import unittest

from backend.app.chunking import AdaptiveChunker
from backend.app.embeddings import EmbeddingService
from backend.app.retrieval import (
    ChromaVectorStore,
    DocumentNotFoundError,
    DuplicateDocumentError,
    RetrieverService,
    compute_file_hash,
)


class TestVectorStoreAndRetrieval(unittest.TestCase):
    """Verifies ChromaDB persistence, isolation, deletion, and semantic retrieval."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.embedding_service = EmbeddingService()
        chunk_cfg = cls.embedding_service.get_reconciled_chunking_config(
            target_tokens=120,
            max_tokens=180,
            overlap_tokens=20,
        )
        cls.chunker = AdaptiveChunker(
            config=chunk_cfg,
            tokenizer=cls.embedding_service.get_chunk_token_counter(),
        )

    def _index_sample(
        self,
        store: ChromaVectorStore,
        doc_id: str,
        filename: str,
        text: str,
        total_pages: int = 1,
    ) -> None:
        chunk_res = self.chunker.chunk_text(text, document_id=doc_id, source_filename=filename)
        emb_res = self.embedding_service.embed_chunks(chunk_res.chunks)
        store.add_document(
            document_id=doc_id,
            filename=filename,
            file_hash=compute_file_hash(text.encode("utf-8")),
            total_pages=total_pages,
            chunks=chunk_res.chunks,
            embeddings=emb_res.embeddings,
        )

    def test_persistence_duplicate_prevention_and_deletion(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            store = ChromaVectorStore(
                persist_directory=tmp_dir,
                collection_name="test_collection",
                embedding_model_name=self.embedding_service.config.model_name,
            )

            fin_text = (
                "Q4 FINANCIAL REPORT\n\n"
                "Annual recurring revenue increased by 24% to $48.5 million in fiscal year 2025."
            )
            hr_text = (
                "EMPLOYEE HANDBOOK\n\n"
                "Full-time employees receive 20 days of paid annual leave and parental benefits."
            )

            self._index_sample(store, "doc_fin", "finance_q4.pdf", fin_text, total_pages=2)
            self._index_sample(store, "doc_hr", "handbook.pdf", hr_text, total_pages=3)

            self.assertEqual(len(store.list_documents()), 2)
            self.assertGreaterEqual(store.count_chunks("doc_fin"), 1)
            self.assertGreaterEqual(store.count_chunks("doc_hr"), 1)

            # Duplicate hash or ID must be rejected
            with self.assertRaises(DuplicateDocumentError):
                self._index_sample(store, "doc_fin_copy", "copy.pdf", fin_text)

            # Simulate backend restart by opening a fresh PersistentClient on same dir
            del store
            restarted_store = ChromaVectorStore(
                persist_directory=tmp_dir,
                collection_name="test_collection",
                embedding_model_name=self.embedding_service.config.model_name,
            )
            docs_after_restart = restarted_store.list_documents()
            self.assertEqual(len(docs_after_restart), 2)
            stored_chunks = restarted_store.get_document_chunks("doc_fin")
            self.assertEqual(len(stored_chunks), 1)
            self.assertIn("$48.5 million", stored_chunks[0]["text"])

            # Delete one document and verify isolation of remaining document
            deleted_rec, deleted_count = restarted_store.delete_document("doc_fin")
            self.assertEqual(deleted_rec.document_id, "doc_fin")
            self.assertGreaterEqual(deleted_count, 1)
            self.assertEqual(restarted_store.count_chunks("doc_fin"), 0)
            self.assertEqual(len(restarted_store.list_documents()), 1)
            self.assertGreaterEqual(restarted_store.count_chunks("doc_hr"), 1)

            with self.assertRaises(DocumentNotFoundError):
                restarted_store.delete_document("doc_fin")

    def test_semantic_retrieval_filtering_and_unrelated_handling(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            store = ChromaVectorStore(
                persist_directory=tmp_dir,
                collection_name="test_retrieval",
                embedding_model_name=self.embedding_service.config.model_name,
            )
            self._index_sample(
                store,
                "doc_cloud",
                "cloud_arch.pdf",
                "ARCHITECTURE OVERVIEW\n\nQUERYRA uses FastAPI for REST endpoints and ChromaDB for cosine vector search.",
            )
            self._index_sample(
                store,
                "doc_legal",
                "msa_contract.pdf",
                "INDEMNIFICATION CLAUSE\n\nThe vendor shall indemnify the client up to $2,000,000 for intellectual property claims.",
            )

            retriever = RetrieverService(
                embedding_service=self.embedding_service,
                vector_store=store,
                default_top_k=3,
                default_min_similarity=0.78,
            )

            # Relevant query should rank cloud_arch.pdf first
            res = retriever.retrieve("Which vector database does QUERYRA use?")
            self.assertTrue(res.has_relevant_context)
            self.assertGreaterEqual(res.total_hits, 1)
            self.assertEqual(res.hits[0].document_id, "doc_cloud")
            self.assertEqual(res.hits[0].filename, "cloud_arch.pdf")
            self.assertGreaterEqual(res.hits[0].similarity, 0.78)

            # Document filter must isolate strictly to doc_legal
            filtered = retriever.retrieve(
                "What is the indemnification cap?",
                document_ids=["doc_legal"],
            )
            self.assertTrue(filtered.has_relevant_context)
            self.assertTrue(all(h.document_id == "doc_legal" for h in filtered.hits))

            # Unrelated question must not retrieve false context
            unrelated = retriever.retrieve(
                "How many planets orbit in the Andromeda galaxy?",
            )
            self.assertFalse(unrelated.has_relevant_context)
            self.assertEqual(unrelated.total_hits, 0)
            self.assertEqual(unrelated.hits, [])


if __name__ == "__main__":
    unittest.main()
