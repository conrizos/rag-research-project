"""
Query embedding module for ECE Vector Retrieval Component.
Supports Google Gemini (gemini-embedding-2) and OpenAI (text-embedding-3-small).
"""

import logging
import os
import time
from functools import lru_cache
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-2"
EMBEDDING_DIM = 1536
MAX_RETRIES = 5
RETRY_DELAY = 3


class QueryEmbedder:
    """Handles embedding generation for user queries using Gemini or OpenAI."""

    def __init__(self, provider: str = "gemini", api_key: Optional[str] = None):
        self.provider = provider.lower()
        if self.provider == "gemini":
            self.gemini_key = api_key or os.getenv("GEMINI_API_KEY")
            self.openai_key = os.getenv("OPENAI_API_KEY")
        else:
            self.gemini_key = os.getenv("GEMINI_API_KEY")
            self.openai_key = api_key or os.getenv("OPENAI_API_KEY")
        self.openai_client = None

        if self.provider == "openai":
            if not self.openai_key:
                raise ValueError("OPENAI_API_KEY is not set.")
            from openai import OpenAI
            self.openai_client = OpenAI(api_key=self.openai_key)
        elif self.provider == "gemini":
            if not self.gemini_key:
                # If Gemini key is not set, attempt fallback to OpenAI if key exists
                if self.openai_key:
                    log.warning("GEMINI_API_KEY not set; falling back to OpenAI.")
                    self.provider = "openai"
                    from openai import OpenAI
                    self.openai_client = OpenAI(api_key=self.openai_key)
                else:
                    raise ValueError("GEMINI_API_KEY is not set.")

    def embed(self, query: str) -> list[float]:
        """Embed a single query string into a 1536-dimensional vector with retries."""
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("Query string cannot be empty.")

        return self._embed_cached(normalized_query, self.provider)

    @lru_cache(maxsize=512)
    def _embed_cached(self, query: str, provider: str) -> list[float]:
        """Internal cached embedding to avoid repeated API calls for identical test queries."""
        if provider == "gemini":
            return self._embed_gemini(query)
        return self._embed_openai(query)

    def _embed_gemini(self, query: str) -> list[float]:
        url = f"https://generativelanguage.googleapis.com/v1beta/{GEMINI_EMBEDDING_MODEL}:embedContent?key={self.gemini_key}"
        payload = {
            "model": GEMINI_EMBEDDING_MODEL,
            "content": {"parts": [{"text": query}]},
            "outputDimensionality": EMBEDDING_DIM,
        }
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=30)
                if response.status_code == 429:
                    sleep_time = 35.0
                    try:
                        err_data = response.json()
                        for detail in err_data.get("error", {}).get("details", []):
                            if "retryDelay" in detail:
                                raw_delay = str(detail["retryDelay"]).rstrip("s")
                                sleep_time = min(float(raw_delay) + 2.0, 45.0)
                                break
                    except Exception:
                        pass
                    sleep_time = min(max(sleep_time, 10.0), 45.0)
                    log.warning(f"  ⏳ Gemini 429 quota hit in embedder. Pausing {sleep_time:.1f}s (attempt {attempt}/{MAX_RETRIES})...")
                    time.sleep(sleep_time)
                    continue

                if response.status_code != 200:
                    raise RuntimeError(f"Gemini API returned status {response.status_code}: {response.text}")

                data = response.json()
                embedding = data.get("embedding", {}).get("values")
                if not embedding:
                    raise RuntimeError(f"Invalid Gemini response: {data}")
                return embedding
            except Exception as e:
                if attempt == MAX_RETRIES:
                    log.error(f"Gemini embedding failed after {MAX_RETRIES} attempts: {e}")
                    raise
                log.warning(f"Gemini attempt {attempt} failed: {e}. Retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
        raise RuntimeError("Failed to embed query with Gemini.")

    def _embed_openai(self, query: str) -> list[float]:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.openai_client.embeddings.create(
                    model=OPENAI_EMBEDDING_MODEL,
                    input=[query],
                    dimensions=EMBEDDING_DIM,
                )
                return response.data[0].embedding
            except Exception as e:
                if attempt == MAX_RETRIES:
                    log.error(f"OpenAI embedding failed after {MAX_RETRIES} attempts: {e}")
                    raise
                log.warning(f"OpenAI attempt {attempt} failed: {e}. Retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
        raise RuntimeError("Failed to embed query with OpenAI.")
