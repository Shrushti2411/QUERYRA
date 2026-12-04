"""Universal adaptive chunker orchestrating analysis, splitting, and metadata."""

from dataclasses import dataclass, field

from backend.app.chunking.analyzer import DocumentStructureAnalyzer
from backend.app.chunking.schemas import (
    Chunk,
    ChunkingConfig,
    ChunkingResult,
    ChunkMetadata,
    DocumentBlock,
)
from backend.app.chunking.splitters import (
    FixedTokenFallbackSplitter,
    ListSplitter,
    RecursiveTextSplitter,
    TableSplitter,
)
from backend.app.chunking.tokenizers import HeuristicTokenCounter, TokenCounter
from backend.app.ingestion.schemas import PDFUploadResponse, PageContent


@dataclass
class _DraftChunk:
    """Mutable accumulator before finalizing immutable Pydantic `Chunk` objects."""

    texts: list[str] = field(default_factory=list)
    pages: set[int] = field(default_factory=set)
    section_title: str | None = None
    heading_path: list[str] = field(default_factory=list)
    content_types: set[str] = field(default_factory=set)
    strategy_used: str = "structure_aware"

    def combined_text(self) -> str:
        return "\n\n".join(t for t in self.texts if t.strip())


class AdaptiveChunker:
    """Structure-aware, token-bounded chunker with recursive & fallback strategies."""

    def __init__(
        self,
        config: ChunkingConfig | None = None,
        tokenizer: TokenCounter | None = None,
        analyzer: DocumentStructureAnalyzer | None = None,
    ) -> None:
        self.config = config or ChunkingConfig()
        self.tokenizer = tokenizer or HeuristicTokenCounter()
        self.analyzer = analyzer or DocumentStructureAnalyzer()

        self._prose_splitter = RecursiveTextSplitter()
        self._list_splitter = ListSplitter()
        self._table_splitter = TableSplitter()
        self._fallback_splitter = (
            FixedTokenFallbackSplitter()
            if self.config.fallback_strategy == "fixed"
            else RecursiveTextSplitter()
        )

    def chunk_document(
        self,
        document: PDFUploadResponse,
        document_id: str | None = None,
    ) -> ChunkingResult:
        """Chunk an extracted `PDFUploadResponse` from Milestone 1 ingestion."""
        doc_id = document_id or document.filename
        return self.chunk_pages(
            pages=document.pages,
            document_id=doc_id,
            source_filename=document.filename,
        )

    def chunk_text(
        self,
        text: str,
        document_id: str = "inline_document",
        page_number: int = 1,
        source_filename: str | None = None,
    ) -> ChunkingResult:
        """Convenience entry point for chunking a plain text string."""
        if not text or not text.strip():
            return ChunkingResult(
                document_id=document_id,
                total_chunks=0,
                chunks=[],
                warnings=["Input text is empty; 0 chunks created."],
            )
        page = PageContent(page_number=page_number, text=text, char_count=len(text))
        return self.chunk_pages(
            pages=[page],
            document_id=document_id,
            source_filename=source_filename,
        )

    def chunk_pages(
        self,
        pages: list[PageContent],
        document_id: str,
        source_filename: str | None = None,
    ) -> ChunkingResult:
        """Analyze pages, adaptively pack/split blocks, and emit `ChunkingResult`."""
        if not pages or not any(p.text.strip() for p in pages):
            return ChunkingResult(
                document_id=document_id,
                total_chunks=0,
                chunks=[],
                warnings=["No extractable text provided; 0 chunks created."],
            )

        blocks, warnings = self.analyzer.analyze_pages(pages)
        if not blocks:
            return ChunkingResult(
                document_id=document_id,
                total_chunks=0,
                chunks=[],
                warnings=warnings or ["No structural blocks extracted; 0 chunks created."],
            )

        target_tokens = self.config.effective_target_tokens
        max_tokens = self.config.effective_max_tokens
        overlap_tokens = min(self.config.overlap_tokens, max(0, target_tokens - 1))

        drafts: list[_DraftChunk] = []
        current: _DraftChunk | None = None
        pending_heading: DocumentBlock | None = None

        def flush_current() -> None:
            nonlocal current
            if current is not None and current.combined_text().strip():
                drafts.append(current)
            current = None

        for block in blocks:
            # 1. Headings: attach to upcoming content so context is never lost
            if block.block_type == "heading":
                flush_current()
                if pending_heading is not None:
                    # Previous heading had no body before the next heading; emit it safely
                    self._append_split_block(
                        drafts=drafts,
                        block=pending_heading,
                        splitter=self._prose_splitter,
                        content_type="heading",
                        strategy="structure_aware",
                        target_tokens=target_tokens,
                        max_tokens=max_tokens,
                        overlap_tokens=0,
                    )
                pending_heading = block
                continue

            # 2. Tables: keep coherent as dedicated units when preserve_tables=True
            if block.block_type == "table" and self.config.preserve_tables:
                flush_current()
                table_text = block.text
                extra_pages = {block.page_number}
                if pending_heading is not None:
                    candidate_with_heading = f"{pending_heading.text}\n\n{block.text}"
                    if self.tokenizer.count_tokens(candidate_with_heading) <= max_tokens:
                        table_text = candidate_with_heading
                        extra_pages.add(pending_heading.page_number)
                    else:
                        self._append_split_block(
                            drafts=drafts,
                            block=pending_heading,
                            splitter=self._prose_splitter,
                            content_type="heading",
                            strategy="structure_aware",
                            target_tokens=target_tokens,
                            max_tokens=max_tokens,
                            overlap_tokens=0,
                        )
                    pending_heading = None

                table_pieces = self._table_splitter.split(
                    table_text, target_tokens, max_tokens, 0, self.tokenizer
                )
                for piece in table_pieces:
                    drafts.append(
                        _DraftChunk(
                            texts=[piece],
                            pages=set(extra_pages),
                            section_title=block.section_title,
                            heading_path=list(block.heading_path),
                            content_types={"table"},
                            strategy_used="table_unit",
                        )
                    )
                continue

            # 3. Prose, list, or unstructured block
            prefix_text = ""
            prefix_pages: set[int] = set()
            if pending_heading is not None:
                prefix_text = pending_heading.text
                prefix_pages.add(pending_heading.page_number)
                pending_heading = None

            block_text = f"{prefix_text}\n\n{block.text}" if prefix_text else block.text
            block_pages = {block.page_number, *prefix_pages}
            block_content_type = self._map_content_type(block.block_type)
            block_strategy = self._map_strategy(block.block_type)

            # Check if block fits inside current accumulator in the same section
            if (
                current is not None
                and current.section_title == block.section_title
                and current.strategy_used != "table_unit"
            ):
                candidate_text = f"{current.combined_text()}\n\n{block_text}"
                if self.tokenizer.count_tokens(candidate_text) <= target_tokens:
                    current.texts.append(block_text)
                    current.pages.update(block_pages)
                    current.content_types.add(block_content_type)
                    continue

            # Flush previous accumulator before starting or splitting new block
            flush_current()

            if self.tokenizer.count_tokens(block_text) <= max_tokens:
                current = _DraftChunk(
                    texts=[block_text],
                    pages=block_pages,
                    section_title=block.section_title,
                    heading_path=list(block.heading_path),
                    content_types={block_content_type},
                    strategy_used=block_strategy,
                )
            else:
                splitter = self._select_splitter(block.block_type)
                pieces = splitter.split(
                    block_text, target_tokens, max_tokens, overlap_tokens, self.tokenizer
                )
                for piece in pieces:
                    drafts.append(
                        _DraftChunk(
                            texts=[piece],
                            pages=set(block_pages),
                            section_title=block.section_title,
                            heading_path=list(block.heading_path),
                            content_types={block_content_type},
                            strategy_used=block_strategy,
                        )
                    )

        # Flush any trailing heading or accumulated prose block
        if pending_heading is not None:
            if (
                current is not None
                and self.tokenizer.count_tokens(
                    f"{current.combined_text()}\n\n{pending_heading.text}"
                )
                <= max_tokens
            ):
                current.texts.append(pending_heading.text)
                current.pages.add(pending_heading.page_number)
            else:
                flush_current()
                self._append_split_block(
                    drafts=drafts,
                    block=pending_heading,
                    splitter=self._prose_splitter,
                    content_type="heading",
                    strategy="structure_aware",
                    target_tokens=target_tokens,
                    max_tokens=max_tokens,
                    overlap_tokens=0,
                )
        flush_current()

        # Apply controlled token overlap between adjacent prose drafts that were
        # packed across separate paragraphs (without crossing into tables).
        drafts = self._apply_cross_draft_overlap(drafts, max_tokens, overlap_tokens)

        chunks = self._finalize_chunks(drafts, document_id, source_filename)
        return ChunkingResult(
            document_id=document_id,
            total_chunks=len(chunks),
            chunks=chunks,
            warnings=warnings,
        )

    def _append_split_block(
        self,
        drafts: list[_DraftChunk],
        block: DocumentBlock,
        splitter,
        content_type: str,
        strategy: str,
        target_tokens: int,
        max_tokens: int,
        overlap_tokens: int,
    ) -> None:
        pieces = splitter.split(block.text, target_tokens, max_tokens, overlap_tokens, self.tokenizer)
        for piece in pieces:
            drafts.append(
                _DraftChunk(
                    texts=[piece],
                    pages={block.page_number},
                    section_title=block.section_title,
                    heading_path=list(block.heading_path),
                    content_types={content_type},
                    strategy_used=strategy,
                )
            )

    def _select_splitter(self, block_type: str):
        if block_type == "list":
            return self._list_splitter
        if block_type == "unstructured":
            return self._fallback_splitter
        return self._prose_splitter

    @staticmethod
    def _map_content_type(block_type: str) -> str:
        return {
            "paragraph": "prose",
            "list": "list",
            "heading": "heading",
            "table": "table",
            "unstructured": "fallback",
        }.get(block_type, "prose")

    def _map_strategy(self, block_type: str) -> str:
        if block_type == "unstructured":
            return "fallback"
        if block_type == "table" and self.config.preserve_tables:
            return "table_unit"
        return "structure_aware"

    def _apply_cross_draft_overlap(
        self,
        drafts: list[_DraftChunk],
        max_tokens: int,
        overlap_tokens: int,
    ) -> list[_DraftChunk]:
        if overlap_tokens <= 0 or len(drafts) <= 1:
            return drafts

        for idx in range(1, len(drafts)):
            prev_draft = drafts[idx - 1]
            curr_draft = drafts[idx]

            # Never bleed overlap across table or section-heading boundaries
            if prev_draft.strategy_used == "table_unit" or curr_draft.strategy_used == "table_unit":
                continue
            if prev_draft.section_title != curr_draft.section_title:
                continue

            prev_text = prev_draft.combined_text()
            curr_text = curr_draft.combined_text()

            # If recursive splitter already added overlap inside a split block, skip
            prev_words = prev_text.split()
            curr_words = curr_text.split()
            if len(prev_words) < 8 or len(curr_words) < 4:
                continue
            if len(prev_words) >= 4 and " ".join(prev_words[-4:]) in curr_text:
                continue

            max_tail_words = max(1, len(prev_words) // 3)
            tail_words: list[str] = []
            for word in reversed(prev_words[-max_tail_words:]):
                trial = " ".join([word, *tail_words])
                if self.tokenizer.count_tokens(trial) > overlap_tokens:
                    break
                tail_words.insert(0, word)

            if not tail_words:
                continue

            tail = " ".join(tail_words)
            candidate = f"{tail}\n\n{curr_text}"
            if self.tokenizer.count_tokens(candidate) <= max_tokens:
                curr_draft.texts = [candidate]
                # Preserve page attribution of the trailing overlap page
                if prev_draft.pages:
                    curr_draft.pages.add(max(prev_draft.pages))

        return drafts

    def _finalize_chunks(
        self,
        drafts: list[_DraftChunk],
        document_id: str,
        source_filename: str | None,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        for draft in drafts:
            text = draft.combined_text().strip()
            if not text:
                continue

            next_index = len(chunks)
            if len(draft.content_types) == 1:
                content_type = next(iter(draft.content_types))
            else:
                content_type = "mixed"

            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}::chunk_{next_index:04d}",
                    document_id=document_id,
                    chunk_index=next_index,
                    text=text,
                    page_numbers=sorted(draft.pages),
                    character_count=len(text),
                    token_count=self.tokenizer.count_tokens(text),
                    metadata=ChunkMetadata(
                        section_title=draft.section_title,
                        heading_path=draft.heading_path,
                        content_type=content_type,
                        strategy_used=draft.strategy_used,
                        token_estimator=self.tokenizer.name,
                        source_filename=source_filename,
                    ),
                )
            )
        return chunks
