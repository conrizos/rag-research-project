"""
ECE Lecture RAG — Reciprocal Rank Fusion (RRF)
=============================================
Combines ranked candidate lists from Dense Vector Retrieval and Sparse BM25 Retrieval.

Formula:
    RRF_Score(d) = w_dense * (1.0 / (k + rank_dense(d))) + w_sparse * (1.0 / (k + rank_sparse(d)))
    where k = 60 by default (standard TREC / IR tuning parameter).
    Weighted RRF prevents low-precision keyword matches from demoting high-confidence vector matches.
"""

from typing import List, Dict
from retrieval.models import RetrievedChunk


def reciprocal_rank_fusion(
    dense_results: List[RetrievedChunk],
    sparse_results: List[RetrievedChunk],
    k: int = 60,
    top_k: int = 15,
    weight_dense: float = 0.85,
    weight_sparse: float = 0.15,
) -> List[RetrievedChunk]:
    """
    Fuse two ranked lists of RetrievedChunks using Weighted Reciprocal Rank Fusion.

    Args:
        dense_results: Ranked list from dense pgvector search (ordered by rank 1..N).
        sparse_results: Ranked list from sparse BM25 search (ordered by rank 1..M).
        k: Smoothing constant to control impact of high ranks (default 60).
        top_k: Number of fused candidates to return.
        weight_dense: Multiplier for dense vector rank score (default 1.0).
        weight_sparse: Multiplier for sparse BM25 rank score (default 0.5).

    Returns:
        List of fused RetrievedChunks sorted by rrf_score descending.
    """
    fused_scores: Dict[int, float] = {}
    chunk_map: Dict[int, RetrievedChunk] = {}

    # 1. Accumulate dense scores
    for rank_idx, chunk in enumerate(dense_results, start=1):
        cid = chunk.chunk_id
        score = weight_dense * (1.0 / (k + rank_idx))
        fused_scores[cid] = fused_scores.get(cid, 0.0) + score
        if cid not in chunk_map:
            chunk_map[cid] = chunk.model_copy()

    # 2. Accumulate sparse scores
    for rank_idx, chunk in enumerate(sparse_results, start=1):
        cid = chunk.chunk_id
        score = weight_sparse * (1.0 / (k + rank_idx))
        fused_scores[cid] = fused_scores.get(cid, 0.0) + score
        if cid not in chunk_map:
            chunk_map[cid] = chunk.model_copy()
        else:
            if chunk.bm25_score is not None:
                chunk_map[cid].bm25_score = chunk.bm25_score

    # 3. Sort by fused score descending
    sorted_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)

    # 4. Build output list
    fused_results: List[RetrievedChunk] = []
    for new_rank, cid in enumerate(sorted_ids[:top_k], start=1):
        item = chunk_map[cid].model_copy()
        item.rank = new_rank
        item.rrf_score = round(fused_scores[cid], 6)
        fused_results.append(item)

    return fused_results
