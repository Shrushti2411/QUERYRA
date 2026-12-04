"""Comprehensive unit and integration tests for QUERYRA adaptive chunking."""

import unittest

import pymupdf

from backend.app.chunking import (
    AdaptiveChunker,
    CallableTokenCounter,
    ChunkingConfig,
)
from backend.app.ingestion.pdf_extractor import extract_text_from_pdf
from backend.app.ingestion.schemas import PageContent


class TestAdaptiveChunking(unittest.TestCase):
    """Covers structure analysis, recursive/table splitting, sizing, and preservation."""

    def test_empty_and_whitespace_input(self) -> None:
        chunker = AdaptiveChunker()

        empty_result = chunker.chunk_text("", document_id="empty_doc")
        self.assertEqual(empty_result.total_chunks, 0)
        self.assertEqual(empty_result.chunks, [])
        self.assertTrue(len(empty_result.warnings) >= 1)

        ws_result = chunker.chunk_pages(
            pages=[PageContent(page_number=1, text="   \n\n\t  ", char_count=8)],
            document_id="ws_doc",
        )
        self.assertEqual(ws_result.total_chunks, 0)
        self.assertEqual(ws_result.chunks, [])

    def test_short_text_single_chunk(self) -> None:
        chunker = AdaptiveChunker()
        text = "QUERYRA connects PDF documents to grounded semantic search."
        result = chunker.chunk_text(text, document_id="short_doc", page_number=1)

        self.assertEqual(result.total_chunks, 1)
        chunk = result.chunks[0]
        self.assertEqual(chunk.chunk_id, "short_doc::chunk_0000")
        self.assertEqual(chunk.document_id, "short_doc")
        self.assertEqual(chunk.chunk_index, 0)
        self.assertEqual(chunk.page_numbers, [1])
        self.assertEqual(chunk.text, text)
        self.assertEqual(chunk.character_count, len(text))
        self.assertGreater(chunk.token_count, 0)
        self.assertEqual(chunk.metadata.content_type, "prose")

    def test_multiple_paragraphs_packing_and_preservation(self) -> None:
        config = ChunkingConfig(target_tokens=60, max_tokens=80, overlap_tokens=10)
        chunker = AdaptiveChunker(config=config)

        paragraphs = [
            f"Paragraph {i}: This clause governs liability, confidentiality, and audit obligations marker_{i}."
            for i in range(1, 9)
        ]
        text = "\n\n".join(paragraphs)
        result = chunker.chunk_text(text, document_id="multi_para")

        self.assertGreater(result.total_chunks, 1)
        combined = "\n".join(c.text for c in result.chunks)
        for i in range(1, 9):
            self.assertIn(f"marker_{i}", combined)
        for idx, chunk in enumerate(result.chunks):
            self.assertEqual(chunk.chunk_index, idx)
            self.assertTrue(chunk.text.strip())
            self.assertLessEqual(chunk.token_count, config.effective_max_tokens)

    def test_long_paragraph_and_long_sentence_splitting(self) -> None:
        config = ChunkingConfig(target_tokens=45, max_tokens=60, overlap_tokens=8)
        chunker = AdaptiveChunker(config=config)

        long_para = " ".join(
            f"Sentence {i} explains technical retrieval architecture token_{i}."
            for i in range(1, 25)
        )
        result_para = chunker.chunk_text(long_para, document_id="long_para")
        self.assertGreater(result_para.total_chunks, 2)
        combined_para = " ".join(c.text for c in result_para.chunks)
        for i in range(1, 25):
            self.assertIn(f"token_{i}", combined_para)
        for chunk in result_para.chunks:
            self.assertLessEqual(chunk.token_count, config.effective_max_tokens)

        # Single long sentence without internal periods + one huge unspaced token
        long_sentence = " ".join(f"word_{i}" for i in range(1, 90)) + " " + ("X" * 160)
        result_sent = chunker.chunk_text(long_sentence, document_id="long_sentence")
        self.assertGreater(result_sent.total_chunks, 1)
        joined_sent = " ".join(c.text for c in result_sent.chunks)
        for i in range(1, 90):
            self.assertIn(f"word_{i}", joined_sent)
        self.assertGreaterEqual(sum(c.text.count("X") for c in result_sent.chunks), 160)
        for chunk in result_sent.chunks:
            self.assertLessEqual(chunk.token_count, config.effective_max_tokens)
            self.assertGreater(chunk.character_count, 0)

    def test_headings_and_section_metadata(self) -> None:
        config = ChunkingConfig(target_tokens=50, max_tokens=70, overlap_tokens=8)
        chunker = AdaptiveChunker(config=config)

        text = (
            "ARTICLE I: DEFINITIONS\n\n"
            "Confidential Information means any proprietary technical data disclosed by either party.\n\n"
            "2.1 Payment Terms\n\n"
            "Invoices are payable within thirty calendar days of receipt without deduction."
        )
        result = chunker.chunk_text(text, document_id="legal_doc")

        self.assertGreaterEqual(result.total_chunks, 2)
        sections = [c.metadata.section_title for c in result.chunks]
        self.assertIn("ARTICLE I: DEFINITIONS", sections)
        self.assertIn("2.1 Payment Terms", sections)

    def test_lists_preserved_and_split_at_item_boundaries(self) -> None:
        config = ChunkingConfig(target_tokens=45, max_tokens=65, overlap_tokens=5)
        chunker = AdaptiveChunker(config=config)

        ordered_list = "\n".join(
            f"{i}. Requirement item_{i} specifies validation checks for uploaded financial filings."
            for i in range(1, 10)
        )
        result = chunker.chunk_text(ordered_list, document_id="list_doc")

        self.assertGreater(result.total_chunks, 1)
        for chunk in result.chunks:
            self.assertEqual(chunk.metadata.content_type, "list")
            self.assertLessEqual(chunk.token_count, config.effective_max_tokens)

        joined = "\n".join(c.text for c in result.chunks)
        for i in range(1, 10):
            self.assertIn(f"item_{i}", joined)

    def test_tables_coherent_and_header_preserved_on_overflow(self) -> None:
        # Small table fits inside a single table_unit chunk
        small_table = (
            "FINANCIAL SUMMARY\n\n"
            "| Quarter | Revenue | Margin |\n"
            "| --- | --- | --- |\n"
            "| Q1 | $12.4M | 24% |\n"
            "| Q2 | $14.1M | 26% |"
        )
        chunker = AdaptiveChunker(
            ChunkingConfig(target_tokens=400, max_tokens=500, overlap_tokens=50)
        )
        res_small = chunker.chunk_text(small_table, document_id="fin_small")
        self.assertEqual(res_small.total_chunks, 1)
        self.assertEqual(res_small.chunks[0].metadata.strategy_used, "table_unit")
        self.assertIn("| Q2 | $14.1M | 26% |", res_small.chunks[0].text)

        # Oversized table splits by row while repeating header row
        rows = "\n".join(
            f"| Row_{i} | Value_{i * 10} | Status_OK |" for i in range(1, 16)
        )
        big_table = "| Metric | Amount | Status |\n| --- | --- | --- |\n" + rows
        tight_chunker = AdaptiveChunker(
            ChunkingConfig(target_tokens=45, max_tokens=60, overlap_tokens=5)
        )
        res_big = tight_chunker.chunk_text(big_table, document_id="fin_big")
        self.assertGreater(res_big.total_chunks, 1)
        for chunk in res_big.chunks:
            self.assertEqual(chunk.metadata.content_type, "table")
            self.assertIn("| Metric | Amount | Status |", chunk.text)
            self.assertLessEqual(chunk.token_count, 60)

        # Heuristic multi-space column layout emits an honest layout warning
        spaced_table = (
            "Asset Class        Allocation        Return\n"
            "Equities           60%               9.2%\n"
            "Fixed Income       40%               4.5%"
        )
        res_spaced = chunker.chunk_text(spaced_table, document_id="spaced_table")
        self.assertEqual(res_spaced.chunks[0].metadata.content_type, "table")
        self.assertTrue(any("multi-space" in w.lower() for w in res_spaced.warnings))

    def test_overlap_and_page_attribution(self) -> None:
        config = ChunkingConfig(target_tokens=40, max_tokens=60, overlap_tokens=10)
        chunker = AdaptiveChunker(config=config)

        pages = [
            PageContent(
                page_number=1,
                text="Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu_end_p1.",
                char_count=73,
            ),
            PageContent(
                page_number=2,
                text="Nu xi omicron pi rho sigma tau upsilon phi chi psi omega_p2.",
                char_count=60,
            ),
            PageContent(
                page_number=3,
                text=(
                    "SECTION 3: CONCLUSION\n\n"
                    "Final page summary statement distinct_p3_marker for page attribution verification."
                ),
                char_count=104,
            ),
        ]
        result = chunker.chunk_pages(pages, document_id="multipage_doc")

        self.assertGreaterEqual(result.total_chunks, 2)
        # Pages 1 and 2 pack together cleanly -> page_numbers=[1, 2]
        self.assertEqual(result.chunks[0].page_numbers, [1, 2])
        # Page 3 starts a new section -> page_numbers=[3]
        self.assertEqual(result.chunks[-1].page_numbers, [3])
        self.assertIn("distinct_p3_marker", result.chunks[-1].text)

        # Verify overlap between two consecutive chunks in the same section
        same_section_text = (
            " ".join(f"alpha_{i}" for i in range(1, 35))
            + "\n\n"
            + " ".join(f"beta_{i}" for i in range(1, 35))
        )
        res_overlap = chunker.chunk_text(same_section_text, document_id="overlap_doc")
        self.assertGreaterEqual(res_overlap.total_chunks, 2)
        first_tail_word = res_overlap.chunks[0].text.split()[-1]
        self.assertIn(first_tail_word, res_overlap.chunks[1].text)

    def test_custom_tokenizer_and_model_max_tokens_limit(self) -> None:
        # Custom word-count tokenizer + embedding model cap of 25 tokens
        word_tokenizer = CallableTokenCounter(
            tokenize_fn=lambda s: s.split(),
            tokenizer_name="test_whitespace_tokenizer",
        )
        config = ChunkingConfig(
            target_tokens=400,
            max_tokens=500,
            overlap_tokens=5,
            model_max_tokens=25,
        )
        chunker = AdaptiveChunker(config=config, tokenizer=word_tokenizer)

        text = " ".join(f"term{i}" for i in range(1, 65))
        result = chunker.chunk_text(text, document_id="model_limit_doc")

        self.assertGreaterEqual(result.total_chunks, 3)
        for chunk in result.chunks:
            self.assertLessEqual(chunk.token_count, 25)
            self.assertEqual(chunk.metadata.token_estimator, "test_whitespace_tokenizer")

    def test_end_to_end_with_milestone1_pdf_ingestion(self) -> None:
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text(
            (72, 72),
            "EXECUTIVE SUMMARY\n\n"
            "QUERYRA converts uploaded PDFs into structured chunks.\n\n"
            "- Preserves page numbers\n"
            "- Tracks headings and lists",
        )
        p2 = doc.new_page()
        p2.insert_text(
            (72, 72),
            "APPENDIX A\n\n"
            "| Module | Status |\n"
            "| --- | --- |\n"
            "| Ingestion | Active |\n"
            "| Chunking | Active |",
        )
        pdf_bytes = doc.tobytes()
        doc.close()

        ingestion_response = extract_text_from_pdf(pdf_bytes, filename="queryra_spec.pdf")
        chunker = AdaptiveChunker()
        chunk_result = chunker.chunk_document(ingestion_response, document_id="doc_001")

        self.assertEqual(chunk_result.document_id, "doc_001")
        self.assertGreaterEqual(chunk_result.total_chunks, 2)
        all_text = "\n".join(c.text for c in chunk_result.chunks)
        self.assertIn("Preserves page numbers", all_text)
        self.assertIn("| Chunking | Active |", all_text)
        self.assertTrue(any(1 in c.page_numbers for c in chunk_result.chunks))
        self.assertTrue(any(2 in c.page_numbers for c in chunk_result.chunks))

    def test_unstructured_fallback_strategy(self) -> None:
        # 20 raw lines without blank-line separators triggers unstructured fallback
        unstructured_blob = "\n".join(
            f"Raw OCR line {i} containing continuous unstructured domain_token_{i} text"
            for i in range(1, 21)
        )
        config = ChunkingConfig(
            target_tokens=50,
            max_tokens=70,
            overlap_tokens=10,
            fallback_strategy="fixed",
        )
        chunker = AdaptiveChunker(config=config)
        result = chunker.chunk_text(unstructured_blob, document_id="ocr_blob")

        self.assertGreater(result.total_chunks, 1)
        self.assertTrue(all(c.metadata.strategy_used == "fallback" for c in result.chunks))
        self.assertTrue(all(c.metadata.content_type == "fallback" for c in result.chunks))
        joined = " ".join(c.text for c in result.chunks)
        for i in range(1, 21):
            self.assertIn(f"domain_token_{i}", joined)

    def test_wrapped_legal_clause_and_special_characters(self) -> None:
        text = (
            "2.1 The Seller shall indemnify and hold harmless the Buyer against any\n"
            "claims, losses, or damages arising out of breach of this Agreement.\n\n"
            "2.2 Limitation of Liability\n\n"
            "Liability is capped at $1,250,000.00 (€1,150,000; 12.5%) under 17 U.S.C. § 501.\n\n"
            "• Clause (a): 100% compliance & audit-trail."
        )
        config = ChunkingConfig(target_tokens=55, max_tokens=75, overlap_tokens=8)
        result = AdaptiveChunker(config=config).chunk_text(text, document_id="legal_chars")

        # Wrapped clause 2.1 must stay prose and NOT become a heading
        self.assertIsNone(result.chunks[0].metadata.section_title)
        self.assertEqual(result.chunks[0].metadata.content_type, "prose")
        self.assertIn("against any\nclaims, losses", result.chunks[0].text)

        # Heading 2.2 must still attach cleanly and symbols must survive verbatim
        joined = "\n".join(c.text for c in result.chunks)
        for token in ["$1,250,000.00", "€1,150,000", "12.5%", "§ 501", "• Clause (a):"]:
            self.assertIn(token, joined)
        self.assertTrue(
            any(c.metadata.section_title == "2.2 Limitation of Liability" for c in result.chunks)
        )

    def test_double_spaced_prose_not_misclassified_as_table(self) -> None:
        prose = (
            "The court reviewed the contract carefully.  It concluded that notice was timely.\n"
            "Counsel submitted three exhibits in support.  All motions were denied on Friday."
        )
        result = AdaptiveChunker().chunk_text(prose, document_id="double_spaced_prose")
        self.assertEqual(result.total_chunks, 1)
        self.assertEqual(result.chunks[0].metadata.content_type, "prose")
        self.assertEqual(result.chunks[0].metadata.strategy_used, "structure_aware")
        self.assertEqual(result.warnings, [])

    def test_oversized_table_row_respects_token_limit(self) -> None:
        big_row = "| ID | Payload |\n| --- | --- |\n| 1 | " + ("Z" * 1200) + " |"
        config = ChunkingConfig(target_tokens=50, max_tokens=70, overlap_tokens=5)
        result = AdaptiveChunker(config=config).chunk_text(big_row, document_id="big_row")
        self.assertGreater(result.total_chunks, 1)
        for chunk in result.chunks:
            self.assertLessEqual(chunk.token_count, config.effective_max_tokens)
        self.assertGreaterEqual(sum(c.text.count("Z") for c in result.chunks), 1200)

    def test_multipage_heading_path_hierarchy(self) -> None:
        pages = [
            PageContent(page_number=1, text="# Chapter 1\n\nIntro text on page one.", char_count=36),
            PageContent(page_number=2, text="1.1 Background\n\nBackground details on page two.", char_count=47),
            PageContent(page_number=3, text="1.1.1 Deep Dive\n\nDeep dive details on page three.", char_count=48),
            PageContent(page_number=4, text="# Chapter 2\n\nNew chapter on page four.", char_count=38),
        ]
        config = ChunkingConfig(target_tokens=40, max_tokens=60, overlap_tokens=8)
        result = AdaptiveChunker(config=config).chunk_pages(pages, document_id="hierarchy_doc")

        self.assertEqual(result.total_chunks, 4)
        self.assertEqual(result.chunks[0].metadata.heading_path, ["Chapter 1"])
        self.assertEqual(result.chunks[0].page_numbers, [1])
        self.assertEqual(result.chunks[1].metadata.heading_path, ["Chapter 1", "1.1 Background"])
        self.assertEqual(result.chunks[1].page_numbers, [2])
        self.assertEqual(
            result.chunks[2].metadata.heading_path,
            ["Chapter 1", "1.1 Background", "1.1.1 Deep Dive"],
        )
        self.assertEqual(result.chunks[2].page_numbers, [3])
        self.assertEqual(result.chunks[3].metadata.heading_path, ["Chapter 2"])
        self.assertEqual(result.chunks[3].page_numbers, [4])

    def test_all_caps_legal_disclaimer_not_split_as_heading(self) -> None:
        disclaimer = (
            "IN NO EVENT SHALL SELLER BE LIABLE FOR ANY\n"
            "INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES ARISING HEREUNDER."
        )
        result = AdaptiveChunker().chunk_text(disclaimer, document_id="disclaimer_doc")
        self.assertEqual(result.total_chunks, 1)
        self.assertIsNone(result.chunks[0].metadata.section_title)
        self.assertEqual(result.chunks[0].text, disclaimer)

    def test_zero_overlap_no_accidental_duplication_or_reordering(self) -> None:
        words = [f"seq_{i:03d}" for i in range(1, 91)]
        text = " ".join(words)
        config = ChunkingConfig(target_tokens=30, max_tokens=40, overlap_tokens=0)
        result = AdaptiveChunker(config=config).chunk_text(text, document_id="order_doc")

        self.assertGreater(result.total_chunks, 2)
        reconstructed_words: list[str] = []
        seen_ids: set[str] = set()
        for idx, chunk in enumerate(result.chunks):
            self.assertEqual(chunk.chunk_index, idx)
            self.assertEqual(chunk.chunk_id, f"order_doc::chunk_{idx:04d}")
            self.assertNotIn(chunk.chunk_id, seen_ids)
            seen_ids.add(chunk.chunk_id)
            reconstructed_words.extend(chunk.text.split())

        # With overlap_tokens=0, reconstructed words must match original list in exact order
        self.assertEqual(reconstructed_words, words)


if __name__ == "__main__":
    unittest.main()
