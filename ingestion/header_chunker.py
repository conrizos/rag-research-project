"""
ECE Lecture RAG — Markdown Header-Aware Chunker
==============================================
Hierarchical structure-aware chunker for lecture slides and technical notes.

Features:
1. Parses Markdown header hierarchy (# H1, ## H2, ### H3).
2. Injects breadcrumb context trails into chunk headers:
   [Document: Lecture 05 > Section: Classes > Subsection: Constructors]
3. Intelligent section accumulation: Merges small sub-sections (under 400 chars) up to target_chunk_size (1400 chars).
4. Code block preservation: Ensures fenced C++ code blocks (```cpp ... ```) are never split.
5. Deterministic SHA-256 fingerprinting for zero-waste database deduplication.
"""

import hashlib
import logging
import re
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class HeaderChunk(BaseModel):
    """Domain model for a structured markdown chunk."""
    chunk_index: int
    text: str
    breadcrumbs: str
    dominant_page: int
    page_span: List[int]
    content_hash: str
    char_count: int


def make_content_hash(text: str, subject_id: str = "") -> str:
    """SHA-256 fingerprint scoped by subject_id."""
    key = f"{subject_id}:{text}" if subject_id else text
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class HeaderAwareChunker:
    """
    Parses Markdown pages into hierarchical, code-block-safe chunks with breadcrumbs.
    """

    def __init__(
        self,
        target_chunk_size: int = 1400,
        min_chunk_size: int = 400,
        chunk_overlap: int = 200,
        subject_id: str = "GENERAL",
    ):
        self.target_chunk_size = target_chunk_size
        self.min_chunk_size = min_chunk_size
        self.chunk_overlap = chunk_overlap
        self.subject_id = subject_id

    def chunk_pages(
        self,
        pages: List[Dict[str, Any]],
        document_name: str,
    ) -> List[HeaderChunk]:
        """
        Processes list of per-page markdown dictionaries and generates structured chunks.
        """
        raw_sections = self._extract_hierarchical_sections(pages, document_name)
        if not raw_sections:
            return []

        chunks: List[HeaderChunk] = []
        chunk_idx = 1

        # Accumulation buffer
        curr_text_parts: List[str] = []
        curr_breadcrumbs = ""
        curr_pages: List[int] = []

        def flush_buffer():
            nonlocal chunk_idx, curr_text_parts, curr_breadcrumbs, curr_pages
            if not curr_text_parts:
                return

            body = "\n\n".join(curr_text_parts).strip()
            if not body:
                curr_text_parts = []
                curr_pages = []
                return

            span_str = f"Slides {min(curr_pages)}-{max(curr_pages)}" if len(curr_pages) > 1 else (f"Slide {curr_pages[0]}" if curr_pages else "")
            header_prefix = f"[{curr_breadcrumbs} > {span_str}]\n" if (span_str and curr_breadcrumbs) else f"[{curr_breadcrumbs}]\n"
            full_text = f"{header_prefix}\n{body}"
            c_hash = make_content_hash(full_text, self.subject_id)
            dom_page = curr_pages[0] if curr_pages else 1

            chunks.append(
                HeaderChunk(
                    chunk_index=chunk_idx,
                    text=full_text,
                    breadcrumbs=curr_breadcrumbs,
                    dominant_page=dom_page,
                    page_span=list(dict.fromkeys(curr_pages)),
                    content_hash=c_hash,
                    char_count=len(full_text),
                )
            )
            chunk_idx += 1
            curr_text_parts = []
            curr_pages = []

        for sec in raw_sections:
            sec_text = sec["body"].strip()
            if not sec_text:
                continue

            sec_breadcrumbs = sec["breadcrumbs"]
            sec_pages = sec["pages"]

            # If section itself is oversized, flush current buffer and split section
            if len(sec_text) > self.target_chunk_size:
                flush_buffer()
                span_str = f"Slides {min(sec_pages)}-{max(sec_pages)}" if len(sec_pages) > 1 else (f"Slide {sec_pages[0]}" if sec_pages else "")
                header_prefix = f"[{sec_breadcrumbs} > {span_str}]\n" if (span_str and sec_breadcrumbs) else f"[{sec_breadcrumbs}]\n"
                sub_chunks = self._split_oversized_section(
                    sec_text,
                    header_prefix,
                    sec["dominant_page"],
                    sec_pages,
                    sec_breadcrumbs,
                )
                for sc in sub_chunks:
                    sc.chunk_index = chunk_idx
                    chunks.append(sc)
                    chunk_idx += 1
                continue

            # Check if adding this section exceeds target_chunk_size
            current_buffer_len = sum(len(p) for p in curr_text_parts) + (len(curr_text_parts) * 2)
            if current_buffer_len + len(sec_text) > self.target_chunk_size:
                flush_buffer()

            # Add to buffer
            curr_text_parts.append(sec_text)
            curr_pages.extend(sec_pages)
            curr_breadcrumbs = sec_breadcrumbs

        # Final flush
        flush_buffer()

        log.info(
            f"Chunked '{document_name}' into {len(chunks)} header-aware chunks (target size: {self.target_chunk_size})."
        )
        return chunks

    def _extract_hierarchical_sections(
        self,
        pages: List[Dict[str, Any]],
        document_name: str,
    ) -> List[Dict[str, Any]]:
        """
        Scans markdown pages and segments by # and ## headers.
        """
        sections: List[Dict[str, Any]] = []
        current_h1 = ""
        current_h2 = ""
        current_h3 = ""
        current_body_lines = []
        current_pages = []

        clean_doc_name = document_name.replace(".pdf", "")

        for p in pages:
            page_num = p["page_number"]
            md_text = p.get("markdown", "")
            lines = md_text.split("\n")

            in_code_block = False

            for line in lines:
                stripped = line.strip()

                if stripped.startswith("```"):
                    in_code_block = not in_code_block
                    current_body_lines.append(line)
                    if page_num not in current_pages:
                        current_pages.append(page_num)
                    continue

                if not in_code_block:
                    h1_match = re.match(r"^#\s+(.+)$", stripped)
                    h2_match = re.match(r"^##\s+(.+)$", stripped)
                    h3_match = re.match(r"^###\s+(.+)$", stripped)

                    if h1_match or h2_match or h3_match:
                        if current_body_lines and any(l.strip() for l in current_body_lines):
                            breadcrumbs = self._format_breadcrumbs(clean_doc_name, current_h1, current_h2, current_h3)
                            sections.append({
                                "breadcrumbs": breadcrumbs,
                                "body": "\n".join(current_body_lines),
                                "pages": list(current_pages),
                                "dominant_page": current_pages[0] if current_pages else page_num,
                            })
                            current_body_lines = []
                            current_pages = []

                        if h1_match:
                            current_h1 = h1_match.group(1).strip()
                            current_h2 = ""
                            current_h3 = ""
                        elif h2_match:
                            current_h2 = h2_match.group(1).strip()
                            current_h3 = ""
                        elif h3_match:
                            current_h3 = h3_match.group(1).strip()

                        continue

                current_body_lines.append(line)
                if page_num not in current_pages:
                    current_pages.append(page_num)

        if current_body_lines and any(l.strip() for l in current_body_lines):
            breadcrumbs = self._format_breadcrumbs(clean_doc_name, current_h1, current_h2, current_h3)
            sections.append({
                "breadcrumbs": breadcrumbs,
                "body": "\n".join(current_body_lines),
                "pages": list(current_pages),
                "dominant_page": current_pages[0] if current_pages else 1,
            })

        return sections

    def _format_breadcrumbs(self, doc_name: str, h1: str, h2: str, h3: str) -> str:
        parts = [doc_name]
        for h in (h1, h2, h3):
            clean_h = re.sub(r"^[▪•\-\*\s]+|[▪•\-\*\s]+$", "", h).strip()
            if clean_h and re.search(r"[a-zA-Zα-ωΑ-Ω0-9]", clean_h):
                parts.append(clean_h)
        return " > ".join(parts)

    def _split_oversized_section(
        self,
        body: str,
        header_prefix: str,
        dominant_page: int,
        pages: List[int],
        breadcrumbs: str,
    ) -> List[HeaderChunk]:
        """
        Splits a large section text on paragraph boundaries or safe line breaks without
        cutting inside code blocks.
        """
        chunks: List[HeaderChunk] = []
        paragraphs = re.split(r"(\n\s*\n)", body)

        current_piece = []
        current_len = len(header_prefix) + 1
        in_code_block = False

        for p in paragraphs:
            p_len = len(p)
            code_markers = p.count("```")
            if code_markers % 2 != 0:
                in_code_block = not in_code_block

            if current_len + p_len > self.target_chunk_size and not in_code_block and current_piece:
                chunk_body = "".join(current_piece).strip()
                if chunk_body:
                    full_text = f"{header_prefix}\n{chunk_body}"
                    c_hash = make_content_hash(full_text, self.subject_id)
                    chunks.append(
                        HeaderChunk(
                            chunk_index=0,
                            text=full_text,
                            breadcrumbs=breadcrumbs,
                            dominant_page=dominant_page,
                            page_span=pages,
                            content_hash=c_hash,
                            char_count=len(full_text),
                        )
                    )
                current_piece = [p]
                current_len = len(header_prefix) + 1 + p_len
            else:
                current_piece.append(p)
                current_len += p_len

        chunk_body = "".join(current_piece).strip()
        if chunk_body:
            full_text = f"{header_prefix}\n{chunk_body}"
            c_hash = make_content_hash(full_text, self.subject_id)
            chunks.append(
                HeaderChunk(
                    chunk_index=0,
                    text=full_text,
                    breadcrumbs=breadcrumbs,
                    dominant_page=dominant_page,
                    page_span=pages,
                    content_hash=c_hash,
                    char_count=len(full_text),
                )
            )

        return chunks
