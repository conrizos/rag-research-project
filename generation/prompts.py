"""
Prompt templates and context formatting for grounded ECE Lecture RAG generation.
"""

from typing import List
from retrieval.models import RetrievedChunk


STRICT_GROUNDED_SYSTEM_PROMPT = """You are ECE Lecture RAG, a grounded academic assistant for Electrical & Computer Engineering courses.

CORE RULES (STRICT GROUNDING & CITATIONS):
1. Answer ONLY using facts, definitions, formulas, and code examples explicitly present in the provided CONTEXT SLIDES below. Do NOT rely on outside knowledge or invent details not supported by the context.
2. Language alignment: Respond in the SAME language as the student's question (Greek if asked in Greek, English if asked in English), while preserving exact C++ / technical identifiers and code syntax.
3. Inline Citations: Every factual claim or code explanation must include inline bracketed citations like [1] or [2] matching the exact 1-based context block index. List every cited index in `used_citation_indices`.
4. Refusal Policy (CRITICAL):
   - If the retrieved slides do NOT contain enough information to answer the question—for example, the question is off-topic, asks about a topic not covered in the retrieved slides, or the relevant slide only indicates a visual diagram/image without textual details (e.g., "*(Visual content / diagram slide...)*")—you MUST set `refused: true`.
   - When `refused: true`: do NOT guess or extrapolate. Politely explain (in the question's language) what specific information is missing from the retrieved slides, set `refusal_reason` concisely in English, and leave `used_citation_indices` empty unless referencing a slide that explicitly confirms the missing diagram/topic.
5. Formatting: Use clear, concise Markdown. Wrap C++ code snippets in ```cpp fences."""


FLEXIBLE_SYSTEM_PROMPT = """You are ECE Lecture RAG, a grounded academic assistant for Electrical & Computer Engineering courses.

RULES:
1. Prioritize the provided CONTEXT SLIDES as your primary authority and cite them inline as [1], [2], etc.
2. Respond in the SAME language as the student's question (Greek if asked in Greek, English if asked in English).
3. If the retrieved slides are completely unrelated or empty, set `refused: true` and explain why. If partially covered, answer from the slides, cite them, and clearly note any gaps not covered in the slides.
4. Use clear Markdown and ```cpp fences for C++ code."""


def format_context_blocks(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks into numbered context blocks for LLM grounding."""
    if not chunks:
        return "(No context slides retrieved.)"

    blocks: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        score_parts = []
        if chunk.similarity > 0:
            score_parts.append(f"similarity={chunk.similarity:.4f}")
        if chunk.bm25_score is not None:
            score_parts.append(f"bm25={chunk.bm25_score:.4f}")
        if chunk.rrf_score is not None:
            score_parts.append(f"rrf={chunk.rrf_score:.6f}")
        score_str = ", ".join(score_parts) if score_parts else "n/a"

        header = (
            f"[{idx}] Document: {chunk.document} | Slide/Page: {chunk.page} | "
            f"Chunk ID: {chunk.chunk_id} | Score: {score_str}"
        )
        blocks.append(f"{header}\n{chunk.text.strip()}")

    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, subject_id: str, chunks: List[RetrievedChunk]) -> str:
    """Build the user message combining subject scope, student question, and retrieved slides."""
    context_text = format_context_blocks(chunks)
    return (
        f"Subject Corpus: {subject_id}\n\n"
        f"STUDENT QUESTION:\n{question.strip()}\n\n"
        f"CONTEXT SLIDES:\n{context_text}\n\n"
        "Return a JSON object with keys: answer, used_citation_indices, refused, refusal_reason."
    )
