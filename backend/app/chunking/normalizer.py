"""Text normalization utilities for extracted PDF text."""

import re


def normalize_page_text(text: str) -> str:
    """Clean PDF whitespace artifacts without altering or discarding real content.

    - Unifies CRLF/CR line endings to LF.
    - Removes invisible zero-width space characters.
    - Strips trailing whitespace per line while preserving leading indentation
      (important for list nesting and column-aligned tables).
    - Collapses runs of 3+ blank lines to at most 2 newlines.
    """
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u200b", "").replace("\ufeff", "")
    lines = [line.rstrip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
