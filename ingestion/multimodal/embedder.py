"""
ECE Lecture RAG — Multimodal Embedding Engine
=============================================
Embeds slide images (and optionally text+image) using gemini-embedding-2
via the google-genai Python SDK.  Produces 1536-dim vectors in the **same**
unified embedding space as text-only embeddings, enabling cross-modal
retrieval (text query → image document).

Supports two modes:
  - image_only:        embed the slide PNG alone.
  - hybrid_text_image: embed a text breadcrumb + slide PNG together.
"""

import logging
import os
import time
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

GEMINI_EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM = 1536
MAX_RETRIES = 5
RETRY_BASE_DELAY = 5.0


class MultimodalEmbedder:
    """Embeds images or text+image content via gemini-embedding-2."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        dimensions: int = EMBEDDING_DIM,
    ):
        key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not key:
            raise ValueError(
                "GEMINI_API_KEY must be set in the environment or passed explicitly."
            )

        from google import genai
        from google.genai import types

        self._types = types
        self.client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=60_000),
        )
        self.dimensions = dimensions
        self.model = GEMINI_EMBEDDING_MODEL

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/png",
    ) -> List[float]:
        """Embed a single image into a 1536-dim vector."""
        contents = [
            self._types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ]
        return self._call_embed(contents)

    def embed_text_and_image(
        self,
        text: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
    ) -> List[float]:
        """Embed combined text + image content into a single 1536-dim vector."""
        contents = [
            self._types.Part(text=text),
            self._types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ]
        return self._call_embed(contents)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call_embed(self, contents: list) -> List[float]:
        """Call embed_content with exponential backoff on rate-limit errors."""
        config = self._types.EmbedContentConfig(
            output_dimensionality=self.dimensions,
        )

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                if response.embeddings:
                    return list(response.embeddings[0].values)
                raise RuntimeError(f"Empty embeddings in response: {response}")

            except Exception as e:
                msg = str(e)
                is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                if is_rate_limit:
                    sleep_time = min(
                        RETRY_BASE_DELAY * (2 ** (attempt - 1)), 60.0
                    )
                    log.warning(
                        f"  ⏳ Gemini 429 rate limit (attempt {attempt}/{MAX_RETRIES}). "
                        f"Sleeping {sleep_time:.1f}s..."
                    )
                    time.sleep(sleep_time)
                    continue

                if attempt == MAX_RETRIES:
                    log.error(
                        f"Multimodal embedding failed after {MAX_RETRIES} "
                        f"attempts: {e}"
                    )
                    raise

                log.warning(
                    f"  ⚠ Embed attempt {attempt} failed: {e}. "
                    f"Retrying in {RETRY_BASE_DELAY}s..."
                )
                time.sleep(RETRY_BASE_DELAY)

        raise RuntimeError(
            f"Multimodal embedding failed after {MAX_RETRIES} attempts."
        )
