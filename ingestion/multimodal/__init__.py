"""
ECE Lecture RAG — Multimodal Ingestion Subsystem.

Standalone pipeline that embeds lecture slides as images via gemini-embedding-2
(multimodal) into the same ece_documents pgvector table, using a distinct
subject_id to coexist with the text-only baseline.
"""

from ingestion.multimodal.slide_renderer import SlideImage, render_pdf_to_slides
from ingestion.multimodal.embedder import MultimodalEmbedder

__all__ = [
    "SlideImage",
    "render_pdf_to_slides",
    "MultimodalEmbedder",
]
