"""
Pydantic models for grounded answer generation, citations, and refusal handling.
"""

from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A verified source citation linking an answer claim to a retrieved slide/chunk."""

    citation_index: int = Field(..., ge=1, description="1-based inline citation index [1], [2], ...")
    chunk_id: int = Field(..., description="Unique database ID of the cited chunk.")
    document: str = Field(..., description="Source PDF filename.")
    page: Union[str, int] = Field(default="N/A", description="Slide or page number.")
    similarity: float = Field(default=0.0, description="Dense cosine similarity score.")
    bm25_score: Optional[float] = Field(default=None, description="BM25 score if computed.")
    rrf_score: Optional[float] = Field(default=None, description="RRF score if computed.")
    rerank_score: Optional[float] = Field(default=None, description="Reranker score if computed.")
    snippet: str = Field(..., description="Short excerpt of the cited chunk.")
    source_url: Optional[str] = Field(default=None, description="Public download URL if available.")


class GenerationConfig(BaseModel):
    """Configuration for Gemini answer generation."""

    model: str = Field(default="gemini-3.5-flash-lite", description="Gemini model identifier.")
    temperature: float = Field(default=0.1, ge=0.0, le=1.0, description="Sampling temperature.")
    max_output_tokens: int = Field(default=1024, ge=64, le=8192, description="Max response tokens.")
    strict_grounding: bool = Field(
        default=True,
        description="Require strict adherence to retrieved chunks and refusal when evidence is missing.",
    )
    refusal_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional minimum dense similarity threshold below which generation refuses.",
    )


class LLMStructuredResponse(BaseModel):
    """Structured JSON output schema enforced on Gemini generateContent."""

    answer: str = Field(..., description="Grounded answer in markdown with inline [n] citations, or polite refusal.")
    used_citation_indices: List[int] = Field(
        default_factory=list,
        description="1-based indices of context chunks actually cited in the answer.",
    )
    refused: bool = Field(
        default=False,
        description="True if the retrieved chunks do not contain sufficient information to answer.",
    )
    refusal_reason: Optional[str] = Field(
        default=None,
        description="Brief reason why the question could not be answered from the retrieved slides.",
    )


class GeneratedAnswer(BaseModel):
    """Complete generation payload returned to API and evaluation pipelines."""

    question: str = Field(..., description="Original user query.")
    subject_id: str = Field(..., description="Subject scope queried.")
    answer: str = Field(..., description="Final sanitized answer text with verified inline citations.")
    citations: List[Citation] = Field(default_factory=list, description="Verified citations referenced in the answer.")
    refused: bool = Field(default=False, description="Whether the assistant refused due to insufficient evidence.")
    refusal_reason: Optional[str] = Field(default=None, description="Explanation when refused=True.")
    model_used: str = Field(..., description="Gemini model used for generation.")
    generation_latency_ms: float = Field(default=0.0, description="LLM generation latency in milliseconds.")
    token_usage: Dict[str, int] = Field(
        default_factory=dict,
        description="Token counts reported by Gemini (prompt_tokens, output_tokens, total_tokens).",
    )
