"""Tests for Milestone 6 (Groq Generation) and Milestone 9 (Full End-to-End API)."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import groq
import httpx
import pymupdf

from backend.app.embeddings import EmbeddingService
from backend.app.generation import (
    GroqRAGGenerator,
    LLMGenerationError,
    LLMRateLimitError,
    LLMTimeoutError,
    MissingGroqAPIKeyError,
    build_rag_messages,
)
from backend.app.conversations import ConversationStore
from backend.app.main import app
from backend.app.retrieval import ChromaVectorStore, RetrieverService
from backend.app.retrieval.schemas import RetrievalHit


class _FakeCompletions:
    def __init__(
        self,
        content: str | None = None,
        exc: Exception | None = None,
        finish_reason: str | None = None,
    ) -> None:
        self._content = content
        self._exc = exc
        self._finish_reason = finish_reason
        self.last_messages = None
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        self.last_messages = kwargs.get("messages")
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self._content),
                    finish_reason=self._finish_reason,
                )
            ]
        )


class _FakeGroqClient:
    def __init__(
        self,
        content: str | None = None,
        exc: Exception | None = None,
        finish_reason: str | None = None,
    ) -> None:
        self.completions = _FakeCompletions(
            content=content,
            exc=exc,
            finish_reason=finish_reason,
        )
        self.chat = SimpleNamespace(completions=self.completions)


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestGenerationAndEndToEnd(unittest.TestCase):
    """Covers Groq generation, error handling, citations, and full FastAPI E2E flow."""

    def test_prompt_builder_and_missing_api_key(self) -> None:
        hit = RetrievalHit(
            chunk_id="doc1::chunk_0000",
            document_id="doc1",
            filename="policy.pdf",
            text="Remote work is permitted up to three days per week with manager approval.",
            page_numbers=[4],
            section_title="2.1 Hybrid Policy",
            heading_path=["2.1 Hybrid Policy"],
            content_type="prose",
            chunk_index=0,
            distance=0.12,
            similarity=0.88,
        )
        messages = build_rag_messages("How many remote days are allowed?", [hit])
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("ONLY", messages[0]["content"])
        self.assertIn("policy.pdf", messages[1]["content"])
        self.assertIn("p. 4", messages[1]["content"])

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            store = ChromaVectorStore(persist_directory=tmp_dir)
            svc = EmbeddingService()
            emb = svc.embed_passage(hit.text)
            from backend.app.chunking import AdaptiveChunker

            chunks = AdaptiveChunker().chunk_text(hit.text, document_id="doc1").chunks
            store.add_document(
                document_id="doc1",
                filename="policy.pdf",
                file_hash="abc123",
                total_pages=5,
                chunks=chunks,
                embeddings=[emb.embedding],
            )
            retriever = RetrieverService(embedding_service=svc, vector_store=store)
            gen = GroqRAGGenerator(retriever=retriever, api_key="")
            with self.assertRaises(MissingGroqAPIKeyError):
                gen.answer_question("How many remote days are allowed?")

    def test_groq_error_handling_and_grounded_citations(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            svc = EmbeddingService()
            store = ChromaVectorStore(persist_directory=tmp_dir)
            from backend.app.chunking import AdaptiveChunker

            text = "WARRANTY TERMS\n\nHardware is covered for 24 months from the delivery date."
            chunks = AdaptiveChunker().chunk_text(text, document_id="warranty_doc").chunks
            emb = svc.embed_chunks(chunks)
            store.add_document(
                document_id="warranty_doc",
                filename="warranty.pdf",
                file_hash="hash_warranty",
                total_pages=1,
                chunks=chunks,
                embeddings=emb.embeddings,
            )
            retriever = RetrieverService(
                embedding_service=svc,
                vector_store=store,
                default_min_similarity=0.78,
            )

            # 1. Grounded generation with citations
            fake_client = _FakeGroqClient(
                content="Hardware is covered for 24 months from delivery [warranty.pdf, p. 1]."
            )
            gen = GroqRAGGenerator(
                retriever=retriever,
                client=fake_client,
                max_tokens=4096,
            )
            res = gen.answer_question("How long is the hardware warranty?")
            self.assertIn("max_completion_tokens", fake_client.completions.last_kwargs)
            self.assertEqual(fake_client.completions.last_kwargs["max_completion_tokens"], 4096)
            self.assertTrue(res.grounded)
            self.assertTrue(res.used_llm)
            self.assertIn("24 months", res.answer)
            self.assertEqual(len(res.citations), 1)
            self.assertEqual(res.citations[0].filename, "warranty.pdf")
            self.assertEqual(res.citations[0].page_numbers, [1])

            empty_completion = _FakeGroqClient(
                content=" ",
                finish_reason="length",
            )
            empty_gen = GroqRAGGenerator(retriever=retriever, client=empty_completion)
            with self.assertRaisesRegex(LLMGenerationError, "completion token limit"):
                empty_gen.answer_question("How long is the hardware warranty?")

            # 2. Absent question short-circuits without calling LLM
            absent = gen.answer_question("What is the price of crude oil in 1995?")
            self.assertFalse(absent.grounded)
            self.assertFalse(absent.used_llm)
            self.assertIn("could not find", absent.answer.lower())
            self.assertEqual(absent.citations, [])

            # 3. Rate-limit & timeout handling
            req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            resp_429 = httpx.Response(429, request=req)
            rate_gen = GroqRAGGenerator(
                retriever=retriever,
                client=_FakeGroqClient(
                    exc=groq.RateLimitError("rate limit", response=resp_429, body=None)
                ),
            )
            with self.assertRaises(LLMRateLimitError):
                rate_gen.answer_question("How long is the hardware warranty?")

            timeout_gen = GroqRAGGenerator(
                retriever=retriever,
                client=_FakeGroqClient(exc=groq.APITimeoutError(request=req)),
            )
            with self.assertRaises(LLMTimeoutError):
                timeout_gen.answer_question("How long is the hardware warranty?")

    def test_full_fastapi_end_to_end_pipeline(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            test_store = ChromaVectorStore(persist_directory=tmp_dir)
            test_svc = EmbeddingService()

            pdf_bytes = _make_pdf_bytes(
                [
                    "COMPANY OVERVIEW\n\nQUERYRA was founded in 2026 to deliver citation-backed RAG.",
                    "SECURITY POLICY\n\nAll uploaded documents are hashed with SHA-256 and stored in ChromaDB.",
                ]
            )
            blank_pdf_bytes = _make_pdf_bytes([""])

            with (
                patch("backend.app.ingestion.router.get_shared_vector_store", return_value=test_store),
                patch("backend.app.ingestion.router.get_shared_embedding_service", return_value=test_svc),
                patch("backend.app.retrieval.retriever.get_shared_vector_store", return_value=test_store),
                patch("backend.app.retrieval.retriever.get_shared_embedding_service", return_value=test_svc),
                patch("backend.app.main.get_shared_vector_store", return_value=test_store),
                patch(
                    "backend.app.conversations.get_conversation_store",
                    return_value=ConversationStore(tmp_dir),
                ),
            ):
                client = TestClient(app)

                # 1. Health check & static frontend serving
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()["status"], "ok")
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("QUERYRA", home.text)

                # 2. Invalid and blank PDF rejections
                bad_upload = client.post(
                    "/api/documents/upload",
                    files={"file": ("notes.txt", b"hello world", "text/plain")},
                )
                self.assertEqual(bad_upload.status_code, 400)

                blank_upload = client.post(
                    "/api/documents/upload",
                    files={"file": ("blank.pdf", blank_pdf_bytes, "application/pdf")},
                )
                self.assertEqual(blank_upload.status_code, 422)

                # 3. Upload real 2-page PDF -> extract, chunk, embed, index
                up_res = client.post(
                    "/api/documents/upload",
                    files={"file": ("company_guide.pdf", pdf_bytes, "application/pdf")},
                )
                self.assertEqual(up_res.status_code, 200)
                up_json = up_res.json()
                self.assertEqual(up_json["filename"], "company_guide.pdf")
                self.assertEqual(up_json["total_pages"], 2)
                self.assertGreaterEqual(up_json["chunk_count"], 1)
                self.assertEqual(up_json["status"], "indexed")
                doc_id = up_json["document_id"]
                self.assertTrue(doc_id)
                self.assertFalse(up_json["duplicate"])

                stored_file = client.get(f"/api/documents/{doc_id}/file")
                self.assertEqual(stored_file.status_code, 200)
                self.assertEqual(stored_file.content, pdf_bytes)

                # 4. Duplicate content reuses the indexed ID without regenerating embeddings.
                with patch.object(test_svc, "embed_chunks", wraps=test_svc.embed_chunks) as embed_chunks:
                    dup_res = client.post(
                        "/api/documents/upload",
                        files={"file": ("duplicate_guide.pdf", pdf_bytes, "application/pdf")},
                    )
                    embed_chunks.assert_not_called()
                self.assertEqual(dup_res.status_code, 200)
                self.assertTrue(dup_res.json()["duplicate"])
                self.assertEqual(dup_res.json()["document_id"], doc_id)
                self.assertEqual(dup_res.json()["chunk_count"], up_json["chunk_count"])

                # 5. Document listing
                list_res = client.get("/api/documents")
                self.assertEqual(list_res.status_code, 200)
                self.assertEqual(list_res.json()["total_documents"], 1)
                self.assertTrue(list_res.json()["documents"][0]["original_file_available"])

                # 6. Reopening the persistent store preserves both vectors and source PDF.
                restarted_store = ChromaVectorStore(persist_directory=tmp_dir)
                self.assertEqual(restarted_store.list_documents()[0].document_id, doc_id)
                self.assertEqual(
                    restarted_store.get_original_pdf_path(doc_id).read_bytes(), pdf_bytes
                )

                # 7. Retrieval can be restricted to the uploaded document ID.
                ret_res = client.post(
                    "/api/retrieval/search",
                    json={
                        "question": "How are uploaded documents hashed?",
                        "top_k": 3,
                        "document_ids": [doc_id],
                    },
                )
                self.assertEqual(ret_res.status_code, 200)
                ret_json = ret_res.json()
                self.assertTrue(ret_json["has_relevant_context"])
                self.assertIn("SHA-256", ret_json["hits"][0]["text"])
                self.assertIn(2, ret_json["hits"][0]["page_numbers"])

                # 8. Absent topic returns grounded "not found" without LLM key
                absent_chat = client.post(
                    "/api/chat/query",
                    json={"question": "What is the recipe for Italian risotto?"},
                )
                self.assertEqual(absent_chat.status_code, 200)
                self.assertFalse(absent_chat.json()["grounded"])
                self.assertIn("could not find", absent_chat.json()["answer"].lower())

                # 9. Conversation history stores messages and document associations.
                conversation_payload = {
                    "title": "Hashing question",
                    "created_at": "2026-12-04T00:00:00+00:00",
                    "selected_document_ids": [doc_id],
                    "messages": [{"role": "user", "text": "How are uploads hashed?"}],
                }
                saved_conversation = client.put(
                    "/api/conversations/thread-test",
                    json=conversation_payload,
                )
                self.assertEqual(saved_conversation.status_code, 200)
                listed_conversations = client.get("/api/conversations")
                self.assertEqual(listed_conversations.status_code, 200)
                self.assertEqual(
                    listed_conversations.json()[0]["selected_document_ids"], [doc_id]
                )
                restarted_history = ConversationStore(tmp_dir).get("thread-test")
                self.assertEqual(restarted_history.messages[0]["text"], "How are uploads hashed?")
                self.assertEqual(restarted_history.selected_document_ids, [doc_id])

                # 10. Grounded chat endpoint using mocked Groq completion and the saved ID.
                fake_groq = _FakeGroqClient(
                    content="Uploaded documents are hashed with SHA-256 and stored in ChromaDB [company_guide.pdf, p. 2]."
                )
                with patch("backend.app.generation.llm_client.Groq", return_value=fake_groq), patch(
                    "backend.app.generation.llm_client.GroqRAGGenerator._get_client",
                    return_value=fake_groq,
                ):
                    chat_res = client.post(
                        "/api/chat/query",
                        json={
                            "question": "How are uploaded documents hashed?",
                            "document_ids": [doc_id],
                        },
                    )
                self.assertEqual(chat_res.status_code, 200)
                chat_json = chat_res.json()
                self.assertTrue(chat_json["grounded"])
                self.assertIn("SHA-256", chat_json["answer"])
                self.assertEqual(chat_json["citations"][0]["filename"], "company_guide.pdf")
                self.assertIn(2, chat_json["citations"][0]["page_numbers"])

                # 11. Delete document and verify vector, registry, and original removal.
                del_res = client.delete(f"/api/documents/{doc_id}")
                self.assertEqual(del_res.status_code, 200)
                self.assertGreaterEqual(del_res.json()["deleted_chunks"], 1)
                self.assertEqual(client.get(f"/api/documents/{doc_id}/file").status_code, 404)

                list_after = client.get("/api/documents")
                self.assertEqual(list_after.json()["total_documents"], 0)


if __name__ == "__main__":
    unittest.main()
