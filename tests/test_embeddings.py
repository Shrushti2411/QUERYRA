"""Unit and integration tests for QUERYRA Milestone 3 embeddings."""

from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from backend.app.chunking import AdaptiveChunker
from backend.app.embeddings import (
    EmbeddingConfig,
    EmbeddingService,
    EmptyEmbeddingInputError,
    InputTooLongError,
    cosine_similarity,
    cosine_similarity_matrix,
    get_embedding_model,
    l2_norm,
)


class TestEmbeddings(unittest.TestCase):
    """Tests SentenceTransformer loading, E5 prefixes, limits, and NumPy similarity."""

    @classmethod
    def setUpClass(cls) -> None:
        # Load the model once for the test class to verify reuse and keep tests fast.
        cls.config = EmbeddingConfig(model_name="intfloat/multilingual-e5-small")
        cls.service = EmbeddingService(config=cls.config)
        _ = cls.service.model  # Trigger initial load

    def test_asgi_import_does_not_load_embedding_model_library(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import backend.app.main; "
                "assert 'sentence_transformers' not in sys.modules",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_model_loaded_once_and_cached(self) -> None:
        m1 = get_embedding_model(self.config.model_name)
        m2 = get_embedding_model(self.config.model_name)
        self.assertIs(m1, m2)

        info = self.service.get_info()
        self.assertEqual(info.model_name, "intfloat/multilingual-e5-small")
        self.assertEqual(info.embedding_dimension, 384)
        self.assertEqual(info.max_seq_length, 512)
        self.assertLess(info.safe_chunk_token_limit, 512)

    def test_embed_passage_dimensions_finiteness_and_norm(self) -> None:
        res = self.service.embed_passage(
            "Retrieval-Augmented Generation grounds LLM answers in retrieved document chunks."
        )
        self.assertEqual(res.dimension, 384)
        self.assertEqual(len(res.embedding), 384)
        self.assertTrue(res.normalized)
        self.assertTrue(np.all(np.isfinite(res.embedding)))
        self.assertAlmostEqual(l2_norm(res.embedding), 1.0, places=5)

    def test_embed_query_dimensions_finiteness_and_norm(self) -> None:
        res = self.service.embed_query("How does RAG prevent hallucinations?")
        self.assertEqual(res.dimension, 384)
        self.assertEqual(len(res.embedding), 384)
        self.assertTrue(res.normalized)
        self.assertTrue(np.all(np.isfinite(res.embedding)))
        self.assertAlmostEqual(l2_norm(res.embedding), 1.0, places=5)

    def test_cosine_similarity_identical_related_and_unrelated(self) -> None:
        q_identical = self.service.embed_query("quarterly revenue growth")
        q_identical_2 = self.service.embed_query("quarterly revenue growth")

        p_related = self.service.embed_passage(
            "In Q4, total company revenue expanded by 18% year-over-year due to enterprise growth."
        )
        p_unrelated = self.service.embed_passage(
            "Sourdough fermentation relies on wild yeast and lactic acid bacteria in flour."
        )

        sim_identical = cosine_similarity(q_identical.embedding, q_identical_2.embedding)
        sim_related = cosine_similarity(q_identical.embedding, p_related.embedding)
        sim_unrelated = cosine_similarity(q_identical.embedding, p_unrelated.embedding)

        self.assertAlmostEqual(sim_identical, 1.0, places=5)
        self.assertGreater(sim_related, sim_unrelated)
        self.assertGreater(sim_related, 0.70)

        # Verify vectorized matrix helper matches scalar cosine_similarity
        scores = cosine_similarity_matrix(
            q_identical.embedding,
            [p_related.embedding, p_unrelated.embedding],
        )
        self.assertEqual(scores.shape, (2,))
        self.assertAlmostEqual(float(scores[0]), sim_related, places=6)
        self.assertAlmostEqual(float(scores[1]), sim_unrelated, places=6)

    def test_oversized_input_rejected_without_silent_truncation(self) -> None:
        oversized_text = " ".join(f"token{i}" for i in range(600))
        with self.assertRaises(InputTooLongError) as ctx:
            self.service.embed_passage(oversized_text)
        self.assertGreater(ctx.exception.token_count, 512)
        self.assertEqual(ctx.exception.max_seq_length, 512)

        with self.assertRaises(InputTooLongError):
            self.service.embed_passages(["Valid short passage.", oversized_text])

        with self.assertRaises(EmptyEmbeddingInputError):
            self.service.embed_query("   \n\t ")

    def test_batch_embedding_and_chunker_reconciliation(self) -> None:
        passages = [
            "FastAPI provides automatic OpenAPI documentation for Python web APIs.",
            "PyMuPDF extracts page-level text from PDF documents cleanly.",
            "Cosine similarity measures the angle between two normalized vectors.",
        ]
        batch = self.service.embed_passages(passages)
        self.assertEqual(batch.count, 3)
        self.assertEqual(batch.dimension, 384)
        self.assertEqual(len(batch.embeddings), 3)
        self.assertEqual(len(batch.token_counts), 3)
        for vec in batch.embeddings:
            self.assertEqual(len(vec), 384)
            self.assertTrue(np.all(np.isfinite(vec)))
            self.assertAlmostEqual(l2_norm(vec), 1.0, places=5)

        # Reconcile AdaptiveChunker with E5's real tokenizer & 512-token cap
        chunk_config = self.service.get_reconciled_chunking_config(
            target_tokens=400,
            max_tokens=500,
            overlap_tokens=50,
        )
        self.assertLessEqual(chunk_config.effective_max_tokens, 500)
        chunker = AdaptiveChunker(
            config=chunk_config,
            tokenizer=self.service.get_chunk_token_counter(),
        )
        long_doc = "\n\n".join(
            f"Paragraph {i}: Semantic retrieval indexes dense vector representations for financial audits."
            for i in range(1, 60)
        )
        chunk_result = chunker.chunk_text(long_doc, document_id="reconciled_doc")
        self.assertGreater(chunk_result.total_chunks, 1)

        chunk_batch = self.service.embed_chunks(chunk_result.chunks)
        self.assertEqual(chunk_batch.count, chunk_result.total_chunks)
        for tok_count in chunk_batch.token_counts:
            self.assertLessEqual(tok_count, 512)


if __name__ == "__main__":
    unittest.main()
