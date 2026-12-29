"""
Pydantic data models for the ECE Vector Retrieval Component.
"""

from typing import Optional, Union, List
from pydantic import BaseModel, Field, field_validator


class RetrievalQuery(BaseModel):
    """Input query specification for scoped vector retrieval."""

    query: str = Field(..., min_length=1, description="Question or text query to retrieve for.")
    subject_id: str = Field(..., min_length=1, description="Mandatory subject code to scope the vector search.")
    top_k: int = Field(default=3, ge=1, le=100, description="Maximum number of relevant chunks to retrieve.")
    match_threshold: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Minimum cosine similarity threshold to qualify a chunk.",
    )
    mode: str = Field(
        default="dense",
        description="Retrieval pipeline mode: 'dense' (baseline), 'sparse', 'hybrid', or 'hybrid_rerank'.",
    )

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Query string cannot be empty or whitespace only.")
        return stripped

    @field_validator("subject_id")
    @classmethod
    def subject_id_must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("subject_id is mandatory and cannot be empty or whitespace only.")
        return stripped


class RetrievedChunk(BaseModel):
    """Representation of an individual retrieved chunk."""

    rank: int = Field(..., ge=1, description="Relevance rank (1 = highest similarity).")
    chunk_id: int = Field(..., description="Unique database ID of the chunk.")
    similarity: float = Field(default=0.0, description="Cosine similarity score between query and chunk.")
    bm25_score: Optional[float] = Field(default=None, description="Lexical BM25 score if computed.")
    rrf_score: Optional[float] = Field(default=None, description="Reciprocal Rank Fusion score if computed.")
    rerank_score: Optional[float] = Field(default=None, description="Cross-encoder reranking score if computed.")
    document: str = Field(..., description="Source document or filename.")
    page: Union[str, int] = Field(default="N/A", description="Originating page number or 'N/A'.")
    text: str = Field(..., description="Text content of the chunk.")
    subject_id: str = Field(..., description="Subject identifier for the document.")
    breadcrumbs: Optional[str] = Field(default=None, description="Hierarchical context breadcrumbs.")
    source_url: Optional[str] = Field(default=None, description="Public download/storage URL if available.")


class RetrievalResult(BaseModel):
    """Complete response payload for a retrieval operation."""

    question: str = Field(..., description="The original query text.")
    subject_id: str = Field(..., description="Subject code searched.")
    top_k: int = Field(..., description="Requested top-k parameter.")
    mode: str = Field(default="dense", description="Retrieval pipeline execution mode.")
    chunks: List[RetrievedChunk] = Field(default_factory=list, description="Ranked list of retrieved chunks.")
    execution_time_ms: float = Field(default=0.0, description="Total retrieval duration in milliseconds.")
