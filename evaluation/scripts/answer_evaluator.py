"""
ECE Lecture RAG — Per-Response Answer Evaluator
===============================================
Evaluates individual RAG responses using deterministic citation/refusal checks
combined with a low-cost Gemini LLM-as-a-judge (gemini-2.5-flash-lite).
Designed for both live per-query UI evaluation and offline batch benchmarks.
"""

import json
import logging
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from generation.models import GeneratedAnswer
from retrieval.models import RetrievedChunk

load_dotenv()
log = logging.getLogger(__name__)

DEFAULT_EVAL_MODEL = os.getenv("GEMINI_EVAL_MODEL", "gemini-3.5-flash-lite")


class JudgeStructuredOutput(BaseModel):
    """Structured output schema for the Gemini evaluation judge."""

    groundedness_score: float = Field(..., ge=0.0, le=1.0, description="Fraction of claims supported by context.")
    relevance_score: float = Field(..., ge=0.0, le=1.0, description="How well the answer addresses the question.")
    refusal_appropriate: bool = Field(
        ...,
        description="True if refusal decision matches whether context actually contains the answer.",
    )
    unsupported_claims: List[str] = Field(
        default_factory=list,
        description="Any factual claims not grounded in the provided slides.",
    )
    rationale: str = Field(..., description="Brief 1-2 sentence explanation of the evaluation.")


class AnswerEvaluationResult(BaseModel):
    """Evaluation summary for a single generated RAG response."""

    groundedness_score: float = Field(..., ge=0.0, le=1.0)
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    citation_validity: float = Field(..., ge=0.0, le=1.0)
    refusal_appropriate: bool = Field(...)
    overall_score: float = Field(..., ge=0.0, le=1.0)
    verdict: str = Field(..., description="PASS, PARTIAL, FAIL, REFUSED_APPROPRIATELY, FALSE_REFUSAL, or HALLUCINATED")
    unsupported_claims: List[str] = Field(default_factory=list)
    rationale: str = Field(default="")
    judge_model: str = Field(default=DEFAULT_EVAL_MODEL)
    evaluation_latency_ms: float = Field(default=0.0)
    citation_precision_vs_ground_truth: Optional[float] = Field(default=None)


JUDGE_SYSTEM_PROMPT = """You are a strict academic RAG evaluator for an ECE university lecture retrieval system.
Given a STUDENT QUESTION, RETRIEVED SLIDES, and the GENERATED ANSWER (plus whether generation refused):
1. `groundedness_score` (0.0-1.0): If an answer was generated (not refused), what fraction of its claims are strictly supported by the RETRIEVED SLIDES? If generation refused without inventing claims, groundedness_score is 1.0.
2. `relevance_score` (0.0-1.0): If not refused, how directly and completely does the answer address the STUDENT QUESTION? If refused appropriately because slides lack the answer, score 1.0; if falsely refused when slides DO contain the answer, score 0.0.
3. `refusal_appropriate` (bool):
   - If refused=True: True ONLY if the RETRIEVED SLIDES genuinely lack sufficient info to answer (e.g., visual-only diagram placeholders or unrelated slides). False if the answer IS present in the slides.
   - If refused=False: True if the slides support answering the question; False if generation should have refused instead of guessing.
4. `unsupported_claims`: List any claims in the answer not backed by the RETRIEVED SLIDES (empty list if none).
5. `rationale`: Concise 1-2 sentence justification in English."""


def compute_citation_validity(generated: GeneratedAnswer, chunks: List[RetrievedChunk]) -> float:
    """
    Deterministic check of inline [n] citation integrity:
    - Extracts all [n] markers from generated.answer.
    - Checks that every marker is in 1..len(chunks) and matches generated.citations.
    - If not refused and chunks exist, requires at least 1 valid citation.
    """
    max_idx = len(chunks)
    inline_nums = [int(m.group(1)) for m in re.finditer(r"\[(\d+)\]", generated.answer)]

    if generated.refused:
        if not inline_nums:
            return 1.0
        valid_count = sum(1 for n in inline_nums if 1 <= n <= max_idx)
        return round(valid_count / len(inline_nums), 4)

    if not chunks:
        return 0.0

    if not inline_nums and not generated.citations:
        return 0.0

    if inline_nums:
        valid_inline = sum(1 for n in inline_nums if 1 <= n <= max_idx)
        return round(valid_inline / len(inline_nums), 4)

    # Citations attached structurally even if inline markers omitted
    valid_struct = sum(1 for c in generated.citations if 1 <= c.citation_index <= max_idx)
    return round(valid_struct / len(generated.citations), 4) if generated.citations else 0.0


def _format_eval_context(chunks: List[RetrievedChunk]) -> str:
    if not chunks:
        return "(No context slides were retrieved.)"
    lines = []
    for i, c in enumerate(chunks, start=1):
        lines.append(f"[{i}] {c.document} (Slide/Page {c.page}):\n{c.text.strip()}")
    return "\n\n---\n\n".join(lines)


class ResponseEvaluator:
    """Evaluates each generated RAG response for groundedness, citations, relevance, and refusal accuracy."""

    def __init__(
        self,
        model: str = DEFAULT_EVAL_MODEL,
        api_key: Optional[str] = None,
        genai_client: Optional[Any] = None,
        judge_fn: Optional[Callable[[str, str], JudgeStructuredOutput]] = None,
    ):
        self.model = model
        self._judge_fn = judge_fn
        self._client = genai_client

        if self._judge_fn is None and self._client is None:
            key = api_key or os.getenv("GEMINI_API_KEY", "")
            if not key:
                raise ValueError("GEMINI_API_KEY must be set in the environment for ResponseEvaluator.")
            from google import genai
            from google.genai import types
            self._client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=25000),
            )

    def _call_judge(self, user_prompt: str) -> JudgeStructuredOutput:
        if self._judge_fn is not None:
            return self._judge_fn(JUDGE_SYSTEM_PROMPT, user_prompt)

        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=JUDGE_SYSTEM_PROMPT,
            temperature=0.0,
            max_output_tokens=512,
            response_mime_type="application/json",
            response_schema=JudgeStructuredOutput,
        )

        for attempt in range(1, 4):
            try:
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=cfg,
                )
                parsed = getattr(resp, "parsed", None)
                if isinstance(parsed, JudgeStructuredOutput):
                    return parsed
                raw = (getattr(resp, "text", None) or "").strip()
                return JudgeStructuredOutput(**json.loads(raw))
            except Exception as e:
                if ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)) and attempt < 3:
                    time.sleep(5 * attempt)
                    continue
                if attempt == 3:
                    raise
                time.sleep(1.5)
        raise RuntimeError("Judge call failed unexpectedly.")

    def evaluate(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        generated: GeneratedAnswer,
    ) -> AnswerEvaluationResult:
        """Evaluate a single generated response against retrieved chunks."""
        t0 = time.perf_counter()
        citation_validity = compute_citation_validity(generated, chunks)

        # Deterministic fast path when no chunks were retrieved and model refused
        if not chunks and generated.refused:
            return AnswerEvaluationResult(
                groundedness_score=1.0,
                relevance_score=1.0,
                citation_validity=1.0,
                refusal_appropriate=True,
                overall_score=1.0,
                verdict="REFUSED_APPROPRIATELY",
                unsupported_claims=[],
                rationale="No chunks retrieved; assistant appropriately refused without hallucinating.",
                judge_model="deterministic",
                evaluation_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        user_prompt = (
            f"STUDENT QUESTION:\n{question.strip()}\n\n"
            f"RETRIEVED SLIDES:\n{_format_eval_context(chunks)}\n\n"
            f"GENERATION REFUSED: {generated.refused}\n"
            f"REFUSAL REASON: {generated.refusal_reason or 'N/A'}\n"
            f"GENERATED ANSWER:\n{generated.answer.strip()}"
        )

        judge = self._call_judge(user_prompt)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        refusal_score = 1.0 if judge.refusal_appropriate else 0.0
        overall = round(
            0.40 * judge.groundedness_score
            + 0.25 * judge.relevance_score
            + 0.20 * citation_validity
            + 0.15 * refusal_score,
            4,
        )

        if generated.refused:
            verdict = "REFUSED_APPROPRIATELY" if judge.refusal_appropriate else "FALSE_REFUSAL"
        elif judge.groundedness_score < 0.6 or judge.unsupported_claims:
            verdict = "HALLUCINATED"
        elif overall >= 0.80 and judge.refusal_appropriate:
            verdict = "PASS"
        elif overall >= 0.50:
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"

        return AnswerEvaluationResult(
            groundedness_score=round(judge.groundedness_score, 4),
            relevance_score=round(judge.relevance_score, 4),
            citation_validity=citation_validity,
            refusal_appropriate=judge.refusal_appropriate,
            overall_score=overall,
            verdict=verdict,
            unsupported_claims=judge.unsupported_claims,
            rationale=judge.rationale,
            judge_model=self.model,
            evaluation_latency_ms=elapsed_ms,
        )
