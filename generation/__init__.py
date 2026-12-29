"""
ECE Lecture RAG — Grounded Answer Generation Package
===================================================
Provides Gemini-based RAG answer synthesis with structured inline citations
and strict refusal behavior when retrieved courseware is insufficient.
"""

from generation.generator import GeminiAnswerGenerator
from generation.models import Citation, GeneratedAnswer, GenerationConfig, LLMStructuredResponse

__all__ = [
    "Citation",
    "GeneratedAnswer",
    "GenerationConfig",
    "LLMStructuredResponse",
    "GeminiAnswerGenerator",
]
