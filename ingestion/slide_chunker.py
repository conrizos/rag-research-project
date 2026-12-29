"""
ECE Lecture RAG — Slide-by-Slide Chunker (1 Slide = 1 Chunk)
============================================================
Extracts each slide as an atomic, self-contained semantic chunk:
- Detects and cleans slide titles (stripping bullet glyphs like ▪ and •).
- Prepends clean hierarchical breadcrumbs: [Lecture XX > Slide YY: Clean Slide Title].
- Wraps C++ code blocks with ```cpp fences.
- Tracks exact 1:1 page mapping (page_start = page_end = slide_number).
- Computes deterministic SHA-256 content hashes for zero-waste database deduplication.
"""

import hashlib
import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Union
from pydantic import BaseModel

import pymupdf

log = logging.getLogger(__name__)

FOOTER_RE = re.compile(
    r"(\d+\s*Αντικειμενοστρεφής\s*Προγραμματισμός|Αντικειμενοστρεφής\s*Προγραμματισμός\s*–\s*2ο\s*εξάμηνο)",
    re.IGNORECASE,
)

CPP_CODE_RE = re.compile(
    r"(#include|std::|int\s+main|class\s+\w+|struct\s+\w+|template\s*<|cout\s*<<|cin\s*>>|->|public:|private:|protected:|virtual\s+|override\b)",
    re.IGNORECASE,
)


class SlideChunk(BaseModel):
    chunk_index: int
    text: str
    title: str
    page: int
    content_hash: str
    char_count: int


def make_slide_content_hash(text: str, subject_id: str = "GENERAL") -> str:
    key = f"{subject_id}:{text}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class SlideChunker:
    """
    Extracts each PDF slide as an individual chunk with clean titles and breadcrumbs.
    """

    def __init__(self, subject_id: str = "GENERAL"):
        self.subject_id = subject_id

    def chunk_pdf(
        self,
        pdf_source: Union[str, Path, bytes],
        filename: str = "document.pdf",
    ) -> List[SlideChunk]:
        """
        Processes a PDF document and produces 1 SlideChunk per page.
        """
        if isinstance(pdf_source, bytes):
            doc = pymupdf.open(stream=pdf_source, filetype="pdf")
        else:
            doc = pymupdf.open(str(pdf_source))

        clean_doc_name = filename.replace(".pdf", "")
        # Normalize lecture title e.g. "Lecture 2 - Basic C++ Concepts"
        chunks: List[SlideChunk] = []

        for page_idx, page in enumerate(doc, start=1):
            page_dict = page.get_text("dict")
            blocks = page_dict.get("blocks", [])

            slide_title = ""
            page_lines: List[str] = []
            code_buffer: List[str] = []
            in_code_mode = False

            for b in blocks:
                if "lines" not in b:
                    continue

                for l in b["lines"]:
                    line_spans = l.get("spans", [])
                    if not line_spans:
                        continue

                    line_text = "".join(s["text"] for s in line_spans).strip()
                    if not line_text:
                        continue

                    avg_size = sum(s["size"] for s in line_spans) / len(line_spans)

                    # Filter footers and standalone slide numbers
                    if avg_size <= 13.0 and (FOOTER_RE.search(line_text) or line_text.isdigit()):
                        continue

                    # Filter standalone bullet symbols
                    if line_text in ("▪", "•", "▪ ▪", "▪ ▪ ▪", "▪ ▪ ▪ ▪", "▪ ▪ ▪ ▪ ▪", "-"):
                        continue

                    # Check for code syntax or monospaced font
                    is_code_font = any(
                        "mono" in s["font"].lower()
                        or "courier" in s["font"].lower()
                        or "consolas" in s["font"].lower()
                        for s in line_spans
                    )
                    is_code_syntax = bool(CPP_CODE_RE.search(line_text))

                    if is_code_font or is_code_syntax:
                        if not in_code_mode:
                            in_code_mode = True
                        code_buffer.append(line_text)
                        continue
                    else:
                        if in_code_mode:
                            page_lines.append("```cpp")
                            page_lines.extend(code_buffer)
                            page_lines.append("```")
                            code_buffer = []
                            in_code_mode = False

                    # Title detection (clean text >= 22pt without bullet glyphs)
                    clean_heading = re.sub(r"^[▪•\-\*\s]+", "", line_text).strip()
                    has_substance = bool(re.search(r"[a-zA-Zα-ωΑ-Ω0-9]{2,}", clean_heading))

                    if avg_size >= 22.0 and not slide_title and has_substance:
                        slide_title = clean_heading
                        page_lines.append(f"# {clean_heading}")
                    else:
                        clean_line = re.sub(r"^[▪•]\s*", "- ", line_text)
                        page_lines.append(clean_line)

            if in_code_mode and code_buffer:
                page_lines.append("```cpp")
                page_lines.extend(code_buffer)
                page_lines.append("```")

            body_text = "\n".join(page_lines).strip()

            # Fallback title if none detected
            if not slide_title:
                slide_title = f"Slide {page_idx}"

            # If slide has virtually no text but has images, indicate visual content
            if len(body_text) < 15:
                images = page.get_images()
                if images:
                    body_text = f"*(Visual content / diagram slide with {len(images)} graphic elements)*"
                else:
                    body_text = "*(Slide without textual notes)*"

            breadcrumb = f"[{clean_doc_name} > Slide {page_idx}: {slide_title}]"
            full_chunk_text = f"{breadcrumb}\n\n{body_text}"
            c_hash = make_slide_content_hash(full_chunk_text, self.subject_id)

            chunks.append(
                SlideChunk(
                    chunk_index=page_idx,
                    text=full_chunk_text,
                    title=slide_title,
                    page=page_idx,
                    content_hash=c_hash,
                    char_count=len(full_chunk_text),
                )
            )

        doc.close()
        log.info(f"Chunked '{filename}' into {len(chunks)} slide chunks (1 per page).")
        return chunks
