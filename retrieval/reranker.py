"""
ECE Lecture RAG — Local Cross-Encoder Reranker
=============================================
Re-scores candidate chunks retrieved from first-stage retrieval (Dense/Sparse/Hybrid)
using FlashRank's CPU-optimized cross-attention models.
Supports multilingual ranking for Greek and bilingual C++ queries.
"""

import logging
import os
import time
from pathlib import Path
from typing import List, Optional

from retrieval.models import RetrievedChunk

log = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "scratch" / "models"


class FlashRankReranker:
    """
    Local cross-encoder reranker powered by FlashRank.
    """

    def __init__(self, model_name: str = "ms-marco-MultiBERT-L-12", max_length: int = 256):
        """
        Args:
            model_name: Name of the cross-encoder model.
                        'ms-marco-MultiBERT-L-12' (multilingual).
            max_length: Max sequence length for cross-attention (default 256 for fast CPU inference).
        """
        self.model_name = model_name
        self.max_length = max_length
        self._ranker = None

    def _get_ranker(self):
        if self._ranker is None:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            from flashrank import Ranker
            try:
                log.info(f"Initializing FlashRank Ranker with model '{self.model_name}' (max_length={self.max_length})...")
                self._ranker = Ranker(
                    model_name=self.model_name,
                    cache_dir=str(CACHE_DIR),
                    max_length=self.max_length,
                )
            except Exception as e:
                log.warning(
                    f"Could not load requested model '{self.model_name}' ({e}). Falling back..."
                )
                self._ranker = Ranker(
                    model_name=self.model_name,
                    cache_dir=str(CACHE_DIR),
                    max_length=self.max_length,
                )
        return self._ranker

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: int = 3,
    ) -> List[RetrievedChunk]:
        """
        Re-score and re-rank a list of candidate chunks for a query.

        Args:
            query: User's question (in Greek, English, or mixed).
            candidates: Top-N candidates from hybrid/vector/BM25 retrieval.
            top_k: Number of final chunks to return.

        Returns:
            List of top_k RetrievedChunks, re-sorted by cross-encoder score.
        """
        if not candidates or top_k <= 0:
            return []

        if len(candidates) <= 1:
            candidates[0].rank = 1
            return candidates[:top_k]

        from flashrank import RerankRequest

        # Prepare passages for FlashRank
        passages = [
            {
                "id": chunk.chunk_id,
                "text": chunk.text,
                "meta": {
                    "document": chunk.document,
                    "page": chunk.page,
                    "similarity": chunk.similarity,
                    "bm25_score": chunk.bm25_score,
                    "rrf_score": chunk.rrf_score,
                    "breadcrumbs": chunk.breadcrumbs,
                    "source_url": chunk.source_url,
                    "subject_id": chunk.subject_id,
                },
            }
            for chunk in candidates
        ]

        rerank_req = RerankRequest(query=query, passages=passages)
        ranker = self._get_ranker()

        t0 = time.perf_counter()
        results = ranker.rerank(rerank_req)
        duration_ms = (time.perf_counter() - t0) * 1000
        log.debug(f"FlashRank reranked {len(candidates)} candidates in {duration_ms:.1f}ms")

        # Map back to RetrievedChunk models
        chunk_by_id = {c.chunk_id: c for c in candidates}
        reranked_chunks: List[RetrievedChunk] = []

        for new_rank, item in enumerate(results[:top_k], start=1):
            cid = item["id"]
            orig_chunk = chunk_by_id[cid].model_copy()
            orig_chunk.rank = new_rank
            orig_chunk.rerank_score = round(float(item.get("score", 0.0)), 4)
            reranked_chunks.append(orig_chunk)

        return reranked_chunks
