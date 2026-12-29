"""
Output formatter for the ECE Vector Retrieval Component.
"""

from retrieval.models import RetrievalResult


def format_retrieval_output(result: RetrievalResult) -> str:
    """
    Format a RetrievalResult into the user-friendly output representation:

    Question: <user question>
    Mode: <dense / sparse / hybrid / hybrid_rerank>

    Rank 1
    chunk ID: <chunk_id>
    similarity: <similarity>
    [bm25_score: <score>]
    [rrf_score: <score>]
    [rerank_score: <score>]
    document: <document>
    page: <page>
    [breadcrumbs: <breadcrumbs>]
    text:
    <chunk_text>

    Rank 2
    ...
    """
    lines = [f"Question: {result.question}", f"Mode: {result.mode}", f"Latency: {result.execution_time_ms:.1f}ms", ""]

    if not result.chunks:
        lines.append(f"No matching chunks found for subject '{result.subject_id}'.")
        return "\n".join(lines)

    for chunk in result.chunks:
        lines.append(f"Rank {chunk.rank}")
        lines.append(f"chunk ID: {chunk.chunk_id}")
        if chunk.similarity > 0:
            lines.append(f"similarity: {chunk.similarity:.4f}")
        if chunk.bm25_score is not None:
            lines.append(f"bm25_score: {chunk.bm25_score:.4f}")
        if chunk.rrf_score is not None:
            lines.append(f"rrf_score: {chunk.rrf_score:.6f}")
        if chunk.rerank_score is not None:
            lines.append(f"rerank_score: {chunk.rerank_score:.4f}")
        lines.append(f"document: {chunk.document}")
        lines.append(f"page: {chunk.page}")
        if chunk.breadcrumbs:
            lines.append(f"breadcrumbs: {chunk.breadcrumbs}")
        lines.append("text:")
        lines.append(chunk.text.strip())
        lines.append("")

    return "\n".join(lines).rstrip()
