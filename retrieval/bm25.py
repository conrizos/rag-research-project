"""
ECE Lecture RAG — In-Memory BM25 Lexical Retriever
=================================================
Performs sparse keyword search over subject-scoped chunks using BM25Okapi,
with Greek and C++ tokenization and local disk caching for sub-millisecond retrieval.
"""

import logging
import os
import pickle
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from supabase import create_client, Client

from retrieval.models import RetrievedChunk
from retrieval.tokenizer import tokenize_code_and_greek

load_dotenv()
log = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "scratch"


def extract_doc_name(row: dict, default_subject: str) -> str:
    """Extract human-readable document name from row data."""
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
            from urllib.parse import unquote, urlparse
            parsed = urlparse(source_url)
            filename = parsed.path.split("/")[-1]
            if filename:
                return unquote(filename)
        except Exception:
            pass

    return f"Unknown Document ({default_subject})"


class LocalBM25Retriever:
    """
    Maintains an in-memory BM25Okapi index for chunks of a specific subject_id.
    Persists tokenized representations to scratch/ to avoid repeated DB fetches.
    """

    def __init__(self, subject_id: str = "GENERAL", supabase_client: Optional[Client] = None):
        self.subject_id = subject_id
        url = os.getenv("SUPABASE_URL")
        key = os.getenv("SUPABASE_KEY")
        if not supabase_client and (not url or not key):
            raise ValueError("SUPABASE_URL and SUPABASE_KEY must be set in the environment.")
        self.supabase: Client = supabase_client or create_client(url, key)

        self.documents: List[Dict[str, Any]] = []
        self.corpus_tokens: List[List[str]] = []
        self.bm25 = None
        self._load_or_build_index()

    def _cache_path(self) -> Path:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return CACHE_DIR / f"bm25_index_{self.subject_id}.pkl"

    def _load_or_build_index(self, force_refresh: bool = False) -> None:
        """Load index from disk cache or fetch from Supabase and build."""
        cache_file = self._cache_path()
        if not force_refresh and cache_file.exists():
            try:
                with open(cache_file, "rb") as f:
                    data = pickle.load(f)
                    self.documents = data["documents"]
                    self.corpus_tokens = data["corpus_tokens"]
                    self.bm25 = data["bm25"]
                log.info(f"Loaded BM25 index for '{self.subject_id}' with {len(self.documents)} chunks from cache.")
                return
            except Exception as e:
                log.warning(f"Failed to load BM25 cache ({e}), rebuilding from Supabase...")

        # Fetch from Supabase
        log.info(f"Fetching chunks for subject '{self.subject_id}' from Supabase...")
        res = (
            self.supabase.table("ece_documents")
            .select("id, content, document, page, source_url, subject_id")
            .eq("subject_id", self.subject_id)
            .execute()
        )

        rows = res.data or []
        if not rows:
            log.warning(f"No documents found for subject '{self.subject_id}' in ece_documents.")
            return

        self.documents = rows
        self.corpus_tokens = [
            tokenize_code_and_greek(row.get("content") or "") for row in rows
        ]

        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi(self.corpus_tokens)

        # Save cache
        try:
            with open(cache_file, "wb") as f:
                pickle.dump(
                    {
                        "documents": self.documents,
                        "corpus_tokens": self.corpus_tokens,
                        "bm25": self.bm25,
                    },
                    f,
                )
            log.info(f"Saved BM25 index for '{self.subject_id}' ({len(self.documents)} chunks) to {cache_file.name}")
        except Exception as e:
            log.warning(f"Could not write BM25 cache: {e}")

    def search(self, query: str, top_k: int = 25) -> List[RetrievedChunk]:
        """
        Score all chunks against query and return top_k RetrievedChunks.
        """
        if not self.bm25 or not self.documents:
            return []

        tokens = tokenize_code_and_greek(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        # Get top-k indices
        scored_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_indices = [idx for idx in scored_indices if scores[idx] > 0][:top_k]

        results: List[RetrievedChunk] = []
        for rank, idx in enumerate(top_indices, start=1):
            row = self.documents[idx]
            raw_page = row.get("page")
            page_val = raw_page if raw_page is not None else "N/A"

            chunk = RetrievedChunk(
                rank=rank,
                chunk_id=int(row["id"]),
                similarity=0.0,
                bm25_score=round(float(scores[idx]), 4),
                document=extract_doc_name(row, self.subject_id),
                page=page_val,
                text=row.get("content") or "",
                subject_id=row.get("subject_id") or self.subject_id,
                source_url=row.get("source_url"),
            )
            results.append(chunk)

        return results
