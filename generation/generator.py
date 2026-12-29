"""
Gemini-powered grounded answer generator with citation verification and refusal handling.
"""

import json
import logging
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv

from generation.models import (
    Citation,
    GeneratedAnswer,
    GenerationConfig,
    LLMStructuredResponse,
)
from generation.prompts import (
    FLEXIBLE_SYSTEM_PROMPT,
    STRICT_GROUNDED_SYSTEM_PROMPT,
    build_user_prompt,
)
from retrieval.models import RetrievedChunk

load_dotenv()
log = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_RETRIES = 4


def _make_snippet(text: str, max_chars: int = 240) -> str:
    """Create a clean single-line preview snippet from chunk text."""
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _detect_greek(text: str) -> bool:
    return bool(re.search(r"[\u0370-\u03FF\u1F00-\u1FFF]", text))


def _default_refusal_message(question: str, reason: str) -> str:
    if _detect_greek(question):
        return (
            "Δεν μπορώ να απαντήσω με ασφάλεια σε αυτή την ερώτηση με βάση τις "
            f"διαθέσιμες διαφάνειες του μαθήματος. ({reason})"
        )
    return (
        "I cannot reliably answer this question based on the retrieved course slides. "
        f"({reason})"
    )


def _sanitize_citations(
    answer_text: str,
    claimed_indices: List[int],
    chunks: List[RetrievedChunk],
) -> tuple[str, List[int]]:
    """
    Remove out-of-range inline [n] citations and unify valid indices referenced
    either in `claimed_indices` or inline in `answer_text`.
    """
    max_idx = len(chunks)

    def _replace_marker(match: re.Match) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= max_idx:
            return match.group(0)
        return ""

    sanitized_answer = re.sub(r"\[(\d+)\]", _replace_marker, answer_text).strip()
    # Collapse any extra spaces left after stripping invalid markers
    sanitized_answer = re.sub(r"[ \t]{2,}", " ", sanitized_answer)

    inline_indices = [
        int(m.group(1))
        for m in re.finditer(r"\[(\d+)\]", sanitized_answer)
        if 1 <= int(m.group(1)) <= max_idx
    ]
    valid_claimed = [i for i in claimed_indices if 1 <= i <= max_idx]

    ordered_unique: List[int] = []
    for idx in inline_indices + valid_claimed:
        if idx not in ordered_unique:
            ordered_unique.append(idx)

    return sanitized_answer, ordered_unique


class GeminiAnswerGenerator:
    """
    Synthesizes grounded answers from retrieved chunks using the Gemini API,
    enforcing structured citations and refusal when evidence is insufficient.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        genai_client: Optional[Any] = None,
        generate_fn: Optional[Callable[[str, str, GenerationConfig], tuple[LLMStructuredResponse, Dict[str, int]]]] = None,
    ):
        self.config = config or GenerationConfig(model=DEFAULT_GEMINI_MODEL)
        self._generate_fn = generate_fn
        self._client = genai_client

        if self._generate_fn is None and self._client is None:
            key = api_key or os.getenv("GEMINI_API_KEY", "")
            if not key:
                raise ValueError("GEMINI_API_KEY must be set in the environment.")
            from google import genai
            from google.genai import types
            self._client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=25000),
            )

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        cfg: GenerationConfig,
    ) -> tuple[LLMStructuredResponse, Dict[str, int]]:
        """Invoke Gemini generate_content with structured JSON schema and retry handling."""
        if self._generate_fn is not None:
            return self._generate_fn(system_prompt, user_prompt, cfg)

        from google.genai import types

        gen_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=cfg.temperature,
            max_output_tokens=cfg.max_output_tokens,
            response_mime_type="application/json",
            response_schema=LLMStructuredResponse,
        )

        last_err: Optional[Exception] = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self._client.models.generate_content(
                    model=cfg.model,
                    contents=user_prompt,
                    config=gen_config,
                )

                usage: Dict[str, int] = {}
                if getattr(response, "usage_metadata", None) is not None:
                    um = response.usage_metadata
                    usage = {
                        "prompt_tokens": int(getattr(um, "prompt_token_count", 0) or 0),
                        "output_tokens": int(getattr(um, "candidates_token_count", 0) or 0),
                        "total_tokens": int(getattr(um, "total_token_count", 0) or 0),
                    }

                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, LLMStructuredResponse):
                    return parsed, usage

                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    raise RuntimeError("Gemini returned an empty response.")

                data = json.loads(raw_text)
                return LLMStructuredResponse(**data), usage

            except Exception as e:
                last_err = e
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    wait_s = min(5 * attempt, 25)
                    log.warning(f"Gemini 429 rate limit on attempt {attempt}/{MAX_RETRIES}, sleeping {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                if attempt < MAX_RETRIES:
                    log.warning(f"Gemini generation attempt {attempt} failed ({e}), retrying...")
                    time.sleep(1.5 * attempt)
                    continue
                raise

        raise RuntimeError(f"Gemini generation failed after {MAX_RETRIES} attempts: {last_err}")

    def generate(
        self,
        question: str,
        subject_id: str,
        chunks: List[RetrievedChunk],
        config_override: Optional[GenerationConfig] = None,
    ) -> GeneratedAnswer:
        """
        Generate a grounded answer with verified inline citations or structured refusal.
        """
        cfg = config_override or self.config
        t0 = time.perf_counter()

        # 1. Deterministic refusal when no chunks are available
        if not chunks:
            reason = "No chunks were retrieved for the specified subject and query."
            return GeneratedAnswer(
                question=question,
                subject_id=subject_id,
                answer=_default_refusal_message(question, reason),
                citations=[],
                refused=True,
                refusal_reason=reason,
                model_used=cfg.model,
                generation_latency_ms=(time.perf_counter() - t0) * 1000.0,
                token_usage={},
            )

        # 2. Deterministic refusal when strict threshold is set and all dense scores fall below it
        if cfg.refusal_threshold > 0.0:
            dense_scores = [c.similarity for c in chunks if c.similarity > 0]
            if dense_scores and max(dense_scores) < cfg.refusal_threshold:
                reason = (
                    f"Highest similarity score ({max(dense_scores):.3f}) is below "
                    f"the refusal threshold ({cfg.refusal_threshold:.3f})."
                )
                return GeneratedAnswer(
                    question=question,
                    subject_id=subject_id,
                    answer=_default_refusal_message(question, reason),
                    citations=[],
                    refused=True,
                    refusal_reason=reason,
                    model_used=cfg.model,
                    generation_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    token_usage={},
                )

        system_prompt = STRICT_GROUNDED_SYSTEM_PROMPT if cfg.strict_grounding else FLEXIBLE_SYSTEM_PROMPT
        user_prompt = build_user_prompt(question=question, subject_id=subject_id, chunks=chunks)

        structured, token_usage = self._call_gemini(system_prompt, user_prompt, cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        sanitized_answer, valid_indices = _sanitize_citations(
            answer_text=structured.answer,
            claimed_indices=structured.used_citation_indices,
            chunks=chunks,
        )

        citations: List[Citation] = []
        for idx in valid_indices:
            chunk = chunks[idx - 1]
            citations.append(
                Citation(
                    citation_index=idx,
                    chunk_id=chunk.chunk_id,
                    document=chunk.document,
                    page=chunk.page,
                    similarity=chunk.similarity,
                    bm25_score=chunk.bm25_score,
                    rrf_score=chunk.rrf_score,
                    rerank_score=chunk.rerank_score,
                    snippet=_make_snippet(chunk.text),
                    source_url=chunk.source_url,
                )
            )

        refused = bool(structured.refused)
        refusal_reason = structured.refusal_reason if refused else None

        # Guard against non-refusal answers that failed to cite any source under strict grounding
        if cfg.strict_grounding and not refused and not citations:
            log.warning("LLM produced a non-refused answer with 0 verified citations under strict grounding.")

        return GeneratedAnswer(
            question=question,
            subject_id=subject_id,
            answer=sanitized_answer,
            citations=citations,
            refused=refused,
            refusal_reason=refusal_reason,
            model_used=cfg.model,
            generation_latency_ms=round(elapsed_ms, 2),
            token_usage=token_usage,
        )
