"""Modular text splitters for prose, lists, tables, and fallback text.

Each splitter implements `BaseSplitter` so future strategies (e.g., semantic
embedding-similarity splitters or parent-child hierarchical splitters) can be
registered cleanly without changing the orchestrator.
"""

from abc import ABC, abstractmethod
import re

from backend.app.chunking.tokenizers import TokenCounter

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_LIST_ITEM_START_RE = re.compile(r"^\s*(?:[-*•◦▪‣–—]|\d+[.)]|\([a-zA-Z0-9]+\)|[a-zA-Z][.)])\s+")
_PIPE_SEP_RE = re.compile(r"^\|?[\s:\-+]+\|[\s:\-+|]*$")


class BaseSplitter(ABC):
    """Abstract splitter interface for extensibility."""

    @abstractmethod
    def split(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
        overlap_tokens: int,
        token_counter: TokenCounter,
    ) -> list[str]:
        """Split `text` into non-empty units each <= `max_tokens`."""


class RecursiveTextSplitter(BaseSplitter):
    """Splits text recursively: paragraphs -> lines -> sentences -> words -> chars."""

    def split(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
        overlap_tokens: int,
        token_counter: TokenCounter,
    ) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []

        if token_counter.count_tokens(cleaned) <= max_tokens:
            return [cleaned]

        raw_units = self._recursive_split(cleaned, target_tokens, max_tokens, token_counter, level=0)
        return self._apply_overlap(raw_units, max_tokens, overlap_tokens, token_counter)

    def _recursive_split(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
        token_counter: TokenCounter,
        level: int,
    ) -> list[str]:
        if token_counter.count_tokens(text) <= max_tokens:
            return [text]

        if level == 0:
            parts = [p.strip() for p in text.split("\n\n") if p.strip()]
            joiner = "\n\n"
        elif level == 1:
            parts = [p.strip() for p in text.split("\n") if p.strip()]
            joiner = "\n"
        elif level == 2:
            parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
            joiner = " "
        elif level == 3:
            parts = [p.strip() for p in text.split(" ") if p.strip()]
            joiner = " "
        else:
            # Final safe character fallback for oversized single unspaced tokens (e.g. URLs/IDs)
            return self._split_by_characters(text, max_tokens, token_counter)

        # If this separator did not divide the text, escalate to the next finer level.
        if len(parts) <= 1:
            return self._recursive_split(text, target_tokens, max_tokens, token_counter, level + 1)

        chunks: list[str] = []
        current = ""

        for part in parts:
            if token_counter.count_tokens(part) > max_tokens:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(
                    self._recursive_split(part, target_tokens, max_tokens, token_counter, level + 1)
                )
                continue

            candidate = f"{current}{joiner}{part}" if current else part
            candidate_tokens = token_counter.count_tokens(candidate)

            if candidate_tokens <= target_tokens:
                current = candidate
            elif current and candidate_tokens <= max_tokens:
                # Allow slight flexibility up to max_tokens only if current is still tiny
                if token_counter.count_tokens(current) < target_tokens * 0.5:
                    current = candidate
                else:
                    chunks.append(current)
                    current = part
            else:
                if current:
                    chunks.append(current)
                current = part

        if current:
            chunks.append(current)

        return chunks

    @staticmethod
    def _split_by_characters(
        text: str,
        max_tokens: int,
        token_counter: TokenCounter,
    ) -> list[str]:
        pieces: list[str] = []
        start = 0
        n = len(text)
        while start < n:
            end = n
            # Binary search largest slice within max_tokens (min 1 char progress)
            low, high = start + 1, n
            best = start + 1
            while low <= high:
                mid = (low + high) // 2
                if token_counter.count_tokens(text[start:mid]) <= max_tokens:
                    best = mid
                    low = mid + 1
                else:
                    high = mid - 1
            end = best
            piece = text[start:end].strip()
            if piece:
                pieces.append(piece)
            start = end
        return pieces

    @staticmethod
    def _apply_overlap(
        units: list[str],
        max_tokens: int,
        overlap_tokens: int,
        token_counter: TokenCounter,
    ) -> list[str]:
        if overlap_tokens <= 0 or len(units) <= 1:
            return units

        overlapped: list[str] = [units[0]]
        for idx in range(1, len(units)):
            prev_words = units[idx - 1].split()
            curr = units[idx]

            # Build trailing overlap tail up to overlap_tokens, never copying >40% of prev
            max_tail_words = max(1, len(prev_words) // 2)
            tail_words: list[str] = []
            for word in reversed(prev_words[-max_tail_words:]):
                trial_tail = " ".join([word, *tail_words])
                if token_counter.count_tokens(trial_tail) > overlap_tokens:
                    break
                tail_words.insert(0, word)

            if tail_words:
                tail_text = " ".join(tail_words)
                combined = f"{tail_text} {curr}".strip()
                if token_counter.count_tokens(combined) <= max_tokens:
                    overlapped.append(combined)
                    continue

            overlapped.append(curr)

        return overlapped


class ListSplitter(BaseSplitter):
    """Splits long lists along item boundaries, preserving multi-line items."""

    def __init__(self) -> None:
        self._recursive = RecursiveTextSplitter()

    def split(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
        overlap_tokens: int,
        token_counter: TokenCounter,
    ) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if token_counter.count_tokens(cleaned) <= max_tokens:
            return [cleaned]

        items: list[str] = []
        current_lines: list[str] = []
        for line in cleaned.split("\n"):
            if _LIST_ITEM_START_RE.match(line) and current_lines:
                items.append("\n".join(current_lines))
                current_lines = [line]
            else:
                current_lines.append(line)
        if current_lines:
            items.append("\n".join(current_lines))

        chunks: list[str] = []
        buffer = ""
        for item in items:
            if token_counter.count_tokens(item) > max_tokens:
                if buffer:
                    chunks.append(buffer)
                    buffer = ""
                chunks.extend(
                    self._recursive.split(item, target_tokens, max_tokens, overlap_tokens, token_counter)
                )
                continue

            candidate = f"{buffer}\n{item}" if buffer else item
            if token_counter.count_tokens(candidate) <= target_tokens:
                buffer = candidate
            else:
                if buffer:
                    chunks.append(buffer)
                buffer = item

        if buffer:
            chunks.append(buffer)
        return chunks


class TableSplitter(BaseSplitter):
    """Keeps tables coherent; splits oversized tables by row with header preservation."""

    def __init__(self) -> None:
        self._recursive = RecursiveTextSplitter()

    def split(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
        overlap_tokens: int,
        token_counter: TokenCounter,
    ) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if token_counter.count_tokens(cleaned) <= max_tokens:
            return [cleaned]

        rows = [r for r in cleaned.split("\n") if r.strip()]
        if len(rows) <= 1:
            return self._recursive.split(cleaned, target_tokens, max_tokens, 0, token_counter)

        # Detect header block (e.g., row 0 + optional markdown separator row 1)
        header_rows: list[str] = []
        body_start = 0
        if len(rows) >= 2 and _PIPE_SEP_RE.match(rows[1].strip()):
            header_rows = rows[:2]
            body_start = 2
        elif len(rows) >= 2:
            header_rows = rows[:1]
            body_start = 1

        header_text = "\n".join(header_rows)
        # Only repeat header if it leaves reasonable room for data rows
        if header_text and token_counter.count_tokens(header_text) >= int(max_tokens * 0.6):
            header_text = ""
            body_start = 0

        chunks: list[str] = []
        current_rows: list[str] = list(header_rows) if header_text else []

        for row in rows[body_start:]:
            row_with_header = f"{header_text}\n{row}" if header_text else row
            if token_counter.count_tokens(row_with_header) > max_tokens:
                if current_rows and current_rows != header_rows:
                    chunks.append("\n".join(current_rows))
                    current_rows = list(header_rows) if header_text else []
                chunks.extend(
                    self._recursive.split(row, target_tokens, max_tokens, 0, token_counter)
                )
                continue

            candidate_rows = [*current_rows, row]
            candidate_text = "\n".join(candidate_rows)
            if token_counter.count_tokens(candidate_text) <= max_tokens:
                current_rows = candidate_rows
            else:
                if current_rows:
                    chunks.append("\n".join(current_rows))
                current_rows = ([*header_rows, row] if header_text else [row])

        if current_rows and (not header_text or current_rows != header_rows):
            chunks.append("\n".join(current_rows))

        return chunks


class FixedTokenFallbackSplitter(BaseSplitter):
    """Simple word-window fallback splitter when fallback_strategy='fixed'."""

    def split(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
        overlap_tokens: int,
        token_counter: TokenCounter,
    ) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if token_counter.count_tokens(cleaned) <= max_tokens:
            return [cleaned]

        words = cleaned.split()
        if len(words) <= 1:
            return RecursiveTextSplitter()._split_by_characters(cleaned, max_tokens, token_counter)

        chunks: list[str] = []
        idx = 0
        while idx < len(words):
            current: list[str] = []
            while idx < len(words):
                candidate = " ".join([*current, words[idx]])
                if token_counter.count_tokens(candidate) <= target_tokens or not current:
                    if token_counter.count_tokens(candidate) > max_tokens and not current:
                        # Single oversized word fallback
                        chunks.extend(
                            RecursiveTextSplitter()._split_by_characters(
                                words[idx], max_tokens, token_counter
                            )
                        )
                        idx += 1
                        break
                    current.append(words[idx])
                    idx += 1
                else:
                    break
            if current:
                chunks.append(" ".join(current))
                if idx < len(words) and overlap_tokens > 0:
                    # Step back up to overlap_tokens words
                    back = 0
                    overlap_words: list[str] = []
                    for w in reversed(current[:-1]):
                        trial = " ".join([w, *overlap_words])
                        if token_counter.count_tokens(trial) > overlap_tokens:
                            break
                        overlap_words.insert(0, w)
                        back += 1
                    idx -= back
        return chunks
