"""
ECE Lecture RAG — Slide Renderer (PDF → per-slide PNG)
=====================================================
Renders each page of a PDF document as a high-resolution PNG image
using PyMuPDF.  Designed for the multimodal ingestion pipeline where
slide images are embedded via gemini-embedding-2.

Features:
  - Vector-quality rendering via PyMuPDF at configurable DPI.
  - Returns PNG bytes in memory — no temporary files.
  - Captures ALL visual content (diagrams, UML, tables, flowcharts, Greek text)
    that text extraction fundamentally cannot recover.
"""

import logging
from pathlib import Path
from typing import List, Union

import pymupdf
from pydantic import BaseModel

log = logging.getLogger(__name__)

DEFAULT_ZOOM = 2.0  # 2× zoom → 144 DPI (72 DPI base × 2)


class SlideImage(BaseModel):
    """A rendered slide image with metadata."""

    page: int
    image_bytes: bytes
    width: int
    height: int
    filename: str


def render_pdf_to_slides(
    pdf_source: Union[str, Path, bytes],
    filename: str = "document.pdf",
    zoom: float = DEFAULT_ZOOM,
) -> List[SlideImage]:
    """
    Render every page of a PDF as a PNG image.

    Args:
        pdf_source: File path or raw PDF bytes.
        filename:   Original filename for metadata tracking.
        zoom:       Rendering zoom factor (2.0 = 144 DPI).

    Returns:
        List of SlideImage objects, one per page (1-indexed).
    """
    if isinstance(pdf_source, bytes):
        doc = pymupdf.open(stream=pdf_source, filetype="pdf")
    else:
        doc = pymupdf.open(str(pdf_source))

    matrix = pymupdf.Matrix(zoom, zoom)
    slides: List[SlideImage] = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        pixmap = page.get_pixmap(matrix=matrix)
        png_bytes = pixmap.tobytes("png")

        slides.append(
            SlideImage(
                page=page_idx + 1,
                image_bytes=png_bytes,
                width=pixmap.width,
                height=pixmap.height,
                filename=filename,
            )
        )

    doc.close()

    if slides:
        log.info(
            f"Rendered '{filename}' → {len(slides)} slide images "
            f"({slides[0].width}×{slides[0].height} px @ {int(72 * zoom)} DPI)"
        )
    else:
        log.warning(f"No pages found in '{filename}'.")

    return slides
