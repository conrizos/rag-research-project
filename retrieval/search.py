"""
Unified Search Engine for the ECE Vector Retrieval Component.
==============================================================
Supports:
1. 'dense': pgvector cosine similarity search.
2. 'sparse': Greek & C++-aware BM25 search.
3. 'hybrid': Dense + Sparse fusion via Reciprocal Rank Fusion (RRF).
4. 'hybrid_rerank': Dense + Sparse -> RRF -> FlashRank Multilingual Cross-Encoder.
"""

import logging
import os
import time
from urllib.parse import unquote, urlparse
from typing import Optional, List, Dict, Any

from dotenv import load_dotenv
from supabase import create_client, Client

from retrieval.embedder import QueryEmbedder
from retrieval.bm25 import LocalBM25Retriever
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import FlashRankReranker
from retrieval.models import RetrievalQuery, RetrievedChunk, RetrievalResult

load_dotenv()
log = logging.getLogger(__name__)


def extract_document_name(row: dict, default_subject: str) -> str:
    """Extract a human-readable document name from row data or source_url."""
    doc = row.get("document")
    if doc:
        doc_str = str(doc)
        if doc_str.startswith(("\\x", r"\x")):
            try:
                hex_str = doc_str[2:]
                decoded = bytes.fromhex(hex_str).decode("utf-8")
                if decoded.strip():
                    return decoded
            except Exception:
                pass
        else:
            return doc_str

    source_url = row.get("source_url")
    if source_url:
        try:
            parsed = urlparse(source_url)
            filename = parsed.path.split("/")[-1]
            if filename:
                return unquote(filename)
        except Exception:
            pass

    return f"Unknown Document ({default_subject})"


class UnifiedRetriever:
    """
    Modular retrieval engine supporting dense vector search, BM25 keyword search,
    hybrid RRF fusion, and local cross-encoder reranking.
    """

    def __init__(
        self,
        supabase_client: Optional[Client] = None,
        embedder: Optional[QueryEmbedder] = None,
        reranker: Optional[FlashRankReranker] = None,
    ):
        url = os.getenv("SUPABASE_URL")
        key = os.getenv("SUPABASE_KEY")
        if not supabase_client and (not url or not key):
            raise ValueError("SUPABASE_URL and SUPABASE_KEY must be set in the environment.")

        self.supabase: Client = supabase_client or create_client(url, key)
        self.embedder: QueryEmbedder = embedder or QueryEmbedder()
        self.reranker: FlashRankReranker = reranker or FlashRankReranker()
        self._bm25_indices: Dict[str, LocalBM25Retriever] = {}
        self._metadata_cache: Dict[str, Dict[int, Dict[str, Any]]] = {}
        self._dense_cache: Dict[str, List[RetrievedChunk]] = {}

    def _get_metadata_cache(self, subject_id: str) -> Dict[int, Dict[str, Any]]:
        """Cache chunk metadata (document, page) for a subject to enrich RPC results."""
        if subject_id not in self._metadata_cache:
            try:
                res = (
                    self.supabase.table("ece_documents")
                    .select("id, document, page, source_url")
                    .eq("subject_id", subject_id)
                    .limit(5000)
                    .execute()
                )
                self._metadata_cache[subject_id] = {r["id"]: r for r in (res.data or [])}
            except Exception as e:
                log.warning(f"Could not load metadata cache for {subject_id}: {e}")
                self._metadata_cache[subject_id] = {}
        return self._metadata_cache[subject_id]

    def _get_bm25_retriever(self, subject_id: str) -> LocalBM25Retriever:
        if subject_id not in self._bm25_indices:
            self._bm25_indices[subject_id] = LocalBM25Retriever(
                subject_id=subject_id, supabase_client=self.supabase
            )
        return self._bm25_indices[subject_id]

    def _dense_search(
        self,
        query: str,
        subject_id: str,
        top_k: int,
        match_threshold: float,
        query_embedding: Optional[List[float]] = None,
    ) -> List[RetrievedChunk]:
        """Execute pgvector RPC search with in-memory caching and automatic retry."""
        cache_key = f"{subject_id}:{query}:{match_threshold}"
        if cache_key in self._dense_cache and len(self._dense_cache[cache_key]) >= top_k:
            return [c.model_copy() for c in self._dense_cache[cache_key][:top_k]]

        fetch_k = max(top_k, 25)
        query_vector = query_embedding if query_embedding is not None else self.embedder.embed(query)
        rpc_params = {
            "query_embedding": query_vector,
            "match_count": fetch_k,
            "match_threshold": match_threshold,
            "filter_subject_id": subject_id,
        }
        raw_rows = []
        for attempt in range(1, 4):
            try:
                response = self.supabase.rpc("match_documents", rpc_params).execute()
                raw_rows = response.data or []
                break
            except Exception as e:
                if attempt == 3:
                    log.error(f"RPC match_documents failed on 3rd attempt: {e}")
                    raise
                log.warning(f"RPC match_documents attempt {attempt} failed ({e}), retrying in {attempt}s...")
                time.sleep(attempt)

        meta_cache = self._get_metadata_cache(subject_id)
        chunks: List[RetrievedChunk] = []
        for idx, row in enumerate(raw_rows, start=1):
            meta = meta_cache.get(row["id"], {})
            doc_name = meta.get("document") or extract_document_name(row, subject_id)
            page_val = meta.get("page") if meta.get("page") is not None else row.get("page", "N/A")

            chunk = RetrievedChunk(
                rank=idx,
                chunk_id=int(row["id"]),
                similarity=float(row.get("similarity", 0.0)),
                document=doc_name,
                page=page_val,
                text=row.get("content", ""),
                subject_id=subject_id,
                source_url=row.get("source_url") or meta.get("source_url"),
            )
            chunks.append(chunk)

        self._dense_cache[cache_key] = [c.model_copy() for c in chunks]
        return chunks[:top_k]

    def _sparse_search(
        self,
        query: str,
        subject_id: str,
        top_k: int,
    ) -> List[RetrievedChunk]:
        """Execute BM25 lexical search."""
        bm25_retriever = self._get_bm25_retriever(subject_id)
        return bm25_retriever.search(query=query, top_k=top_k)

    def retrieve(
        self,
        query: str,
        subject_id: str,
        top_k: int = 3,
        match_threshold: float = 0.0,
        mode: str = "dense",
        first_stage_k: int = 25,
        rerank_candidates_k: int = 6,
        query_embedding: Optional[List[float]] = None,
        weight_dense: float = 0.85,
        weight_sparse: float = 0.15,
    ) -> RetrievalResult:
        """
        Execute scoped retrieval with specified mode:
          - 'dense': standard vector similarity search.
          - 'sparse': lexical BM25 search.
          - 'hybrid': dense + sparse combined via Reciprocal Rank Fusion.
          - 'hybrid_rerank': hybrid candidates reranked with FlashRank cross-encoder.
        """
        query_model = RetrievalQuery(
            query=query,
            subject_id=subject_id,
            top_k=top_k,
            match_threshold=match_threshold,
            mode=mode,
        )

        t_start = time.perf_counter()
        selected_mode = mode.lower()

        if selected_mode == "dense":
            chunks = self._dense_search(
                query=query_model.query,
                subject_id=query_model.subject_id,
                top_k=query_model.top_k,
                match_threshold=query_model.match_threshold,
                query_embedding=query_embedding,
            )

        elif selected_mode == "sparse":
            chunks = self._sparse_search(
                query=query_model.query,
                subject_id=query_model.subject_id,
                top_k=query_model.top_k,
            )

        elif selected_mode == "hybrid":
            dense_chunks = self._dense_search(
                query=query_model.query,
                subject_id=query_model.subject_id,
                top_k=first_stage_k,
                match_threshold=query_model.match_threshold,
                query_embedding=query_embedding,
            )
            sparse_chunks = self._sparse_search(
                query=query_model.query,
                subject_id=query_model.subject_id,
                top_k=first_stage_k,
            )
            chunks = reciprocal_rank_fusion(
                dense_results=dense_chunks,
                sparse_results=sparse_chunks,
                k=60,
                top_k=query_model.top_k,
                weight_dense=weight_dense,
                weight_sparse=weight_sparse,
            )

        elif selected_mode == "hybrid_rerank":
            dense_chunks = self._dense_search(
                query=query_model.query,
                subject_id=query_model.subject_id,
                top_k=first_stage_k,
                match_threshold=query_model.match_threshold,
                query_embedding=query_embedding,
            )
            sparse_chunks = self._sparse_search(
                query=query_model.query,
                subject_id=query_model.subject_id,
                top_k=first_stage_k,
            )
            fused_candidates = reciprocal_rank_fusion(
                dense_results=dense_chunks,
                sparse_results=sparse_chunks,
                k=60,
                top_k=rerank_candidates_k,
                weight_dense=weight_dense,
                weight_sparse=weight_sparse,
            )
            chunks = self.reranker.rerank(
                query=query_model.query,
                candidates=fused_candidates,
                top_k=query_model.top_k,
            )

        else:
            raise ValueError(
                f"Unknown retrieval mode: '{mode}'. Valid modes: 'dense', 'sparse', 'hybrid', 'hybrid_rerank'."
            )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        return RetrievalResult(
            question=query_model.query,
            subject_id=query_model.subject_id,
            top_k=query_model.top_k,
            mode=selected_mode,
            chunks=chunks,
            execution_time_ms=elapsed_ms,
        )


# Backward compatibility alias
VectorRetriever = UnifiedRetriever
