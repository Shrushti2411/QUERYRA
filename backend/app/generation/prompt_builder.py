"""Controlled RAG prompt construction for grounded Groq generation."""

from collections.abc import Sequence

from backend.app.retrieval.schemas import RetrievalHit

RAG_SYSTEM_PROMPT = """You are QUERYRA, a precise document intelligence assistant.

STRICT GROUNDING RULES:
1. Answer the user's question using ONLY the retrieved document excerpts inside <context>.
2. Do NOT use outside knowledge, assumptions, or extrapolate beyond what the excerpts state.
3. Include inline source citations matching the provided labels, such as [filename, p. 3] or [filename, pp. 3-4].
4. If the retrieved excerpts do not contain enough information to answer the question, reply clearly:
   "I could not find this information in the uploaded documents."
5. Keep the answer clear, structured, and factual."""


def format_page_label(page_numbers: list[int]) -> str:
    """Format page numbers concisely (e.g., 'p. 3' or 'pp. 3, 4')."""
    if not page_numbers:
        return "p. ?"
    if len(page_numbers) == 1:
        return f"p. {page_numbers[0]}"
    return "pp. " + ", ".join(str(p) for p in page_numbers)


def format_context_block(hits: Sequence[RetrievalHit]) -> str:
    """Format retrieved chunks with explicit source and page headers."""
    sections: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        page_label = format_page_label(hit.page_numbers)
        section_info = f" | Section: {hit.section_title}" if hit.section_title else ""
        header = (
            f"[Source {idx} | {hit.filename} | {page_label}{section_info} "
            f"| similarity={hit.similarity:.3f}]"
        )
        sections.append(f"{header}\n{hit.text}")
    return "\n\n---\n\n".join(sections)


def build_rag_messages(
    question: str,
    hits: Sequence[RetrievalHit],
) -> list[dict[str, str]]:
    """Construct system + user chat messages for Groq chat completions."""
    context_block = format_context_block(hits)
    user_prompt = (
        f"<context>\n{context_block}\n</context>\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer using only the <context> above and cite source filenames and page numbers."
    )
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
