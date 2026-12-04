"""Heuristic document structure analysis for plain-text PDF pages.

Detects headings, lists, paragraphs, and potential tables from extracted text
while remaining honest about plain-text extraction limitations (e.g., borderless
multi-column layouts or scanned image PDFs without OCR).
"""

import re

from backend.app.chunking.normalizer import normalize_page_text
from backend.app.chunking.schemas import DocumentBlock
from backend.app.ingestion.schemas import PageContent

_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_NAMED_SECTION_RE = re.compile(
    r"^(?:ARTICLE|SECTION|CHAPTER|PART|APPENDIX|EXHIBIT|CLAUSE)\s+"
    r"[A-Z0-9IVX]+(?:[.\-:–]\s*.*)?$",
    re.IGNORECASE,
)
_DECIMAL_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)+)[.)]?\s+([A-Z][^\n]{1,100})$")
_SINGLE_NUM_LINE_RE = re.compile(r"^\s*(\d+)[.)]\s+(.+)$")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•◦▪‣–—])\s+\S")
_ORDERED_LIST_RE = re.compile(r"^\s*(?:\d+[.)]|\([a-zA-Z0-9]+\)|[a-zA-Z][.)])\s+\S")
_MULTI_SPACE_COL_RE = re.compile(r"\S+\s{3,}\S+")
_DOUBLE_SPACE_SPLIT_RE = re.compile(r"\s{2,}")
_SENTENCE_DOUBLE_SPACE_ONLY_RE = re.compile(r"^[^|]*[.!?]\s{2}\S")
_PIPE_SEPARATOR_RE = re.compile(r"^\|?[\s:\-+]+\|[\s:\-+|]*$")


def _is_list_line(line: str) -> bool:
    return bool(_BULLET_LINE_RE.match(line) or _ORDERED_LIST_RE.match(line))


def _is_pipe_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.count("|") >= 2 or bool(_PIPE_SEPARATOR_RE.match(stripped))


def _is_tab_table_line(line: str) -> bool:
    return "\t" in line and len([c for c in line.split("\t") if c.strip()]) >= 2


def _is_aligned_column_line(line: str) -> bool:
    if _is_list_line(line):
        return False
    stripped = line.strip()
    if not stripped:
        return False
    # 3+ spaces strongly suggests visual column alignment; 2 spaces is accepted
    # only when there are 3+ columns (2+ gaps) and not just a double-spaced sentence.
    if _MULTI_SPACE_COL_RE.search(stripped):
        return True
    cols = _DOUBLE_SPACE_SPLIT_RE.split(stripped)
    if len(cols) >= 3 and not _SENTENCE_DOUBLE_SPACE_ONLY_RE.match(stripped):
        return True
    return False


def _detect_heading(
    line: str,
    prev_blank: bool,
    next_line: str | None,
) -> tuple[bool, int, str]:
    """Return (is_heading, level, clean_title) for a candidate standalone line."""
    stripped = line.strip()
    if not stripped or len(stripped) > 110:
        return False, 0, ""

    # 1. Markdown heading (# Title)
    md_match = _MARKDOWN_HEADING_RE.match(stripped)
    if md_match:
        return True, min(len(md_match.group(1)), 3), md_match.group(2).strip()

    next_starts_lower = bool(next_line and next_line.lstrip()[:1].islower())

    # 2. Explicit legal/academic/technical section labels (Article IV, Section 2.1, Appendix A)
    if _NAMED_SECTION_RE.match(stripped) and len(stripped.split()) <= 12 and not next_starts_lower:
        return True, 1, stripped

    # 3. Hierarchical decimal numbering (e.g. "2.1 Revenue Recognition")
    dec_match = _DECIMAL_HEADING_RE.match(stripped)
    if (
        dec_match
        and prev_blank
        and len(stripped.split()) <= 10
        and not next_starts_lower
        and not stripped.endswith((".", ",", ";", "?", "!"))
    ):
        depth = min(dec_match.group(1).count(".") + 1, 3)
        return True, depth, stripped

    # Avoid misclassifying numbered list items ("1. First item" followed by "2. Second item")
    num_match = _SINGLE_NUM_LINE_RE.match(stripped)
    if num_match:
        if next_line and _SINGLE_NUM_LINE_RE.match(next_line.strip()):
            return False, 0, ""
        if (
            prev_blank
            and len(stripped.split()) <= 8
            and not stripped.endswith((".", ",", ";", "?", "!"))
        ):
            return True, 1, stripped
        return False, 0, ""

    if _is_list_line(stripped) or _is_pipe_table_line(stripped) or _is_tab_table_line(stripped):
        return False, 0, ""

    # 4. ALL-CAPS standalone heading (e.g. "RISK FACTORS", "EXECUTIVE SUMMARY")
    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    next_alpha = [ch for ch in next_line if ch.isalpha()] if next_line else []
    next_is_caps_continuation = bool(next_alpha) and all(ch.isupper() for ch in next_alpha)
    if (
        prev_blank
        and len(alpha_chars) >= 3
        and all(ch.isupper() for ch in alpha_chars)
        and len(stripped.split()) <= 10
        and not stripped.endswith((".", ",", ";", "?", "!"))
        and (len(stripped.split()) <= 4 or not next_is_caps_continuation)
    ):
        return True, 1, stripped

    # 5. Short Title-Case standalone line preceded by a blank line (or page start)
    words = stripped.rstrip(":").split()
    if (
        prev_blank
        and 1 <= len(words) <= 8
        and not stripped.endswith((".", ",", ";", "?", "!"))
        and not _is_aligned_column_line(stripped)
        and sum(1 for w in words if w[0].isupper()) >= max(1, len(words) - 2)
    ):
        next_is_blank = next_line is None or not next_line.strip()
        if next_is_blank or stripped.endswith(":"):
            return True, 2, stripped.rstrip(":")

    return False, 0, ""


class DocumentStructureAnalyzer:
    """Analyzes normalized page text into ordered structural `DocumentBlock`s."""

    def analyze_pages(
        self,
        pages: list[PageContent],
    ) -> tuple[list[DocumentBlock], list[str]]:
        """Analyze an ordered list of pages and return blocks plus layout warnings."""
        all_blocks: list[DocumentBlock] = []
        warnings: list[str] = []
        heading_stack: list[str] = []
        heuristic_table_pages: list[int] = []

        for page in pages:
            normalized = normalize_page_text(page.text)
            if not normalized:
                warnings.append(
                    f"Page {page.page_number} had no extractable text after normalization."
                )
                continue

            page_blocks, heading_stack, saw_heuristic_table = self._analyze_single_page(
                normalized_text=normalized,
                page_number=page.page_number,
                heading_stack=heading_stack,
            )
            all_blocks.extend(page_blocks)
            if saw_heuristic_table:
                heuristic_table_pages.append(page.page_number)

        if heuristic_table_pages:
            pages_str = ", ".join(str(p) for p in heuristic_table_pages)
            warnings.append(
                f"Heuristic multi-space column layout detected on page(s) {pages_str}. "
                "Plain-text extraction cannot guarantee exact cell boundaries for complex or borderless tables."
            )

        return all_blocks, warnings

    def _analyze_single_page(
        self,
        normalized_text: str,
        page_number: int,
        heading_stack: list[str],
    ) -> tuple[list[DocumentBlock], list[str], bool]:
        lines = normalized_text.split("\n")
        blocks: list[DocumentBlock] = []
        saw_heuristic_table = False

        i = 0
        total = len(lines)
        while i < total:
            line = lines[i]
            if not line.strip():
                i += 1
                continue

            prev_blank = i == 0 or not lines[i - 1].strip()
            next_line = lines[i + 1] if i + 1 < total else None
            current_section = heading_stack[-1] if heading_stack else None

            # 1. Check for table run (pipe, tab, or >=2 aligned multi-space rows)
            table_kind = self._classify_table_start(lines, i)
            if table_kind is not None:
                table_lines, next_idx = self._consume_table(lines, i, table_kind)
                confidence = "high" if table_kind in {"pipe", "tab"} else "heuristic"
                if confidence == "heuristic":
                    saw_heuristic_table = True
                blocks.append(
                    DocumentBlock(
                        block_type="table",
                        text="\n".join(table_lines),
                        page_number=page_number,
                        section_title=current_section,
                        heading_path=list(heading_stack),
                        metadata={
                            "table_format": table_kind,
                            "table_confidence": confidence,
                        },
                    )
                )
                i = next_idx
                continue

            # 2. Check for heading
            is_heading, level, clean_title = _detect_heading(line, prev_blank, next_line)
            if is_heading:
                heading_stack = heading_stack[: max(0, level - 1)]
                heading_stack.append(clean_title)
                blocks.append(
                    DocumentBlock(
                        block_type="heading",
                        text=line.strip(),
                        page_number=page_number,
                        section_title=clean_title,
                        heading_path=list(heading_stack),
                        metadata={"heading_level": level},
                    )
                )
                i += 1
                continue

            # 3. Check for list block
            if _is_list_line(line):
                list_lines, next_idx = self._consume_list(lines, i)
                blocks.append(
                    DocumentBlock(
                        block_type="list",
                        text="\n".join(list_lines),
                        page_number=page_number,
                        section_title=current_section,
                        heading_path=list(heading_stack),
                    )
                )
                i = next_idx
                continue

            # 4. Otherwise consume paragraph or unstructured text run
            para_lines, next_idx = self._consume_paragraph(lines, i)
            block_text = "\n".join(para_lines)
            # If a single page blob has many raw newlines and no blank-line separation,
            # mark as unstructured so the fallback strategy can handle it explicitly.
            block_type = (
                "unstructured"
                if len(para_lines) >= 15 and "\n\n" not in block_text
                else "paragraph"
            )
            blocks.append(
                DocumentBlock(
                    block_type=block_type,
                    text=block_text,
                    page_number=page_number,
                    section_title=current_section,
                    heading_path=list(heading_stack),
                )
            )
            i = next_idx

        return blocks, heading_stack, saw_heuristic_table

    @staticmethod
    def _classify_table_start(lines: list[str], start: int) -> str | None:
        line = lines[start]
        if _is_pipe_table_line(line):
            if start + 1 < len(lines) and _is_pipe_table_line(lines[start + 1]):
                return "pipe"
        if _is_tab_table_line(line):
            if start + 1 < len(lines) and _is_tab_table_line(lines[start + 1]):
                return "tab"
        if _is_aligned_column_line(line):
            if start + 1 < len(lines) and _is_aligned_column_line(lines[start + 1]):
                return "aligned_spaces"
        return None

    @staticmethod
    def _consume_table(lines: list[str], start: int, kind: str) -> tuple[list[str], int]:
        collected: list[str] = []
        i = start
        matcher = {
            "pipe": _is_pipe_table_line,
            "tab": _is_tab_table_line,
            "aligned_spaces": _is_aligned_column_line,
        }[kind]

        while i < len(lines) and lines[i].strip() and matcher(lines[i]):
            collected.append(lines[i])
            i += 1
        return collected, i

    def _consume_list(self, lines: list[str], start: int) -> tuple[list[str], int]:
        collected: list[str] = []
        i = start
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                break
            if i > start and self._classify_table_start(lines, i) is not None:
                break
            if i > start:
                is_h, _, _ = _detect_heading(
                    line,
                    prev_blank=False,
                    next_line=lines[i + 1] if i + 1 < len(lines) else None,
                )
                if is_h:
                    break
            collected.append(line)
            i += 1
        return collected, i

    def _consume_paragraph(self, lines: list[str], start: int) -> tuple[list[str], int]:
        collected: list[str] = []
        i = start
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                break
            if i > start:
                if _is_list_line(line) or self._classify_table_start(lines, i) is not None:
                    break
                is_h, _, _ = _detect_heading(
                    line,
                    prev_blank=False,
                    next_line=lines[i + 1] if i + 1 < len(lines) else None,
                )
                if is_h:
                    break
            collected.append(line)
            i += 1
        return collected, i
