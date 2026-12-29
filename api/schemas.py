"""
Pydantic request and response schemas for the ECE Lecture RAG API.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

from evaluation.answer_evaluator import AnswerEvaluationResult
from generation.models import Citation
from retrieval.models import RetrievedChunk


class QueryRequest(BaseModel):
    """Input payload for POST /api/query. subject_id is mandatory."""

    query: str = Field(..., min_length=1, description="User question in Greek or English.")
    subject_id: str = Field(..., min_length=1, description="Mandatory subject corpus identifier.")
    mode: Literal["dense", "sparse", "hybrid", "hybrid_rerank"] = Field(
        default="dense",
        description="Retrieval mode (baseline: dense).",
    )
    top_k: int = Field(default=3, ge=1, le=20, description="Number of chunks to retrieve (baseline: 3).")
    first_stage_k: int = Field(default=25, ge=5, le=100, description="Candidate pool for hybrid/rerank.")
    threshold: float = Field(default=0.0, ge=0.0, le=1.0, description="Minimum similarity threshold (baseline: 0.0).")
    strict_grounding: bool = Field(default=True, description="Enforce strict grounding and refusal policy.")
    evaluate_response: bool = Field(default=True, description="Run live per-response answer evaluation.")

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Query cannot be empty or whitespace only.")
        return s

    @field_validator("subject_id")
    @classmethod
    def validate_subject_id(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("subject_id is mandatory and cannot be empty.")
        return s


class LatencyMetrics(BaseModel):
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    evaluation_ms: float = 0.0
    total_ms: float = 0.0


class QueryResponse(BaseModel):
    """Full RAG response returned to the frontend."""

    question: str
    subject_id: str
    mode: str
    top_k: int
    answer: str
    refused: bool
    refusal_reason: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    evaluation: Optional[AnswerEvaluationResult] = None
    metrics: LatencyMetrics
    model_used: str
    token_usage: Dict[str, int] = Field(default_factory=dict)


class SubjectInfo(BaseModel):
    subject_id: str
    chunk_count: int


class OptionsResponse(BaseModel):
    subjects: List[SubjectInfo]
    baseline_defaults: Dict[str, Any]
    retrieval_modes: List[Dict[str, str]]
    ingestion_strategies: List[Dict[str, str]]


class IngestFileSummary(BaseModel):
    filename: str
    inserted: int
    skipped: int
    status: str


class IngestResponse(BaseModel):
    subject_id: str
    chunk_strategy: str
    files_processed: int
    total_inserted: int
    total_skipped: int
    details: List[IngestFileSummary] = Field(default_factory=list)
