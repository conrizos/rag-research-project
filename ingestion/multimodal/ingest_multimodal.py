"""
ECE Lecture RAG — Multimodal Ingestion Pipeline
===============================================
Standalone ingestion pipeline that renders PDF slides as images and embeds
them via gemini-embedding-2 (multimodal) into the existing ece_documents
pgvector table under a distinct subject_id.

USAGE
-----
# Image-only embedding (pure visual signal)
python -m ingestion.multimodal.ingest_multimodal \
  --folder source_pdfs/OOP_all --subject oop_multimodal --mode image_only

# Hybrid text+image embedding (combined text breadcrumb + visual)
python -m ingestion.multimodal.ingest_multimodal \
  --folder source_pdfs/OOP_all --subject oop_mm_hybrid --mode hybrid_text_image

NOTES
-----
- Writes to the SAME ece_documents table as the text pipeline.
- Uses a different subject_id to keep multimodal vectors isolated.
- The 'content' column stores extracted text (for LLM generation context).
- The 'embedding' column stores the multimodal vector from gemini-embedding-2.
- Existing text-only baseline code is NEVER modified.
"""

import argparse
import hashlib
import logging
import os
import sys
import time
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dotenv import load_dotenv
from supabase import create_client, Client

from ingestion.slide_chunker import SlideChunker
from ingestion.multimodal.slide_renderer import render_pdf_to_slides, SlideImage
from ingestion.multimodal.embedder import MultimodalEmbedder

load_dotenv()

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
SUPABASE_URL: str = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY: str = os.environ.get("SUPABASE_KEY", "")

HASH_CHECK_BATCH_SIZE = 50
DEFAULT_EMBED_DELAY = 4.0  # seconds between embed calls (rate-limit safety)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Hashing & Deduplication
# ─────────────────────────────────────────────
def make_multimodal_hash(subject_id: str, filename: str, page: int) -> str:
    """
    Deterministic SHA-256 hash for a multimodal slide embedding.
    Scoped by subject_id + filename + page so it never collides with
    text-pipeline hashes (which hash on content text).
    """
    key = f"{subject_id}:multimodal:{filename}:page_{page}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def find_existing_hashes(supabase: Client, hashes: list[str]) -> set[str]:
    """Query Supabase to find which content_hashes already exist."""
    if not hashes:
        return set()

    existing: set[str] = set()
    unique_hashes = list(dict.fromkeys(hashes))

    for i in range(0, len(unique_hashes), HASH_CHECK_BATCH_SIZE):
        batch = unique_hashes[i : i + HASH_CHECK_BATCH_SIZE]
        try:
            response = (
                supabase.table("ece_documents")
                .select("content_hash")
                .in_("content_hash", batch)
                .execute()
            )
            for row in response.data or []:
                existing.add(row["content_hash"])
        except Exception as e:
            log.warning(f"  ⚠ Hash pre-check failed (batch {i}): {e}")

    return existing


# ─────────────────────────────────────────────
# Core Ingestion for One PDF
# ─────────────────────────────────────────────
def ingest_pdf_multimodal(
    supabase: Client,
    embedder: MultimodalEmbedder,
    subject_id: str,
    filename: str,
    pdf_bytes: bytes,
    mode: str = "image_only",
    zoom: float = 2.0,
    embed_delay: float = DEFAULT_EMBED_DELAY,
) -> tuple[int, int]:
    """
    Full multimodal ingestion for one PDF:
      1. Render slides to PNG images
      2. Extract text via SlideChunker (for content column & LLM context)
      3. Embed each slide image via gemini-embedding-2
      4. Upsert to ece_documents with the multimodal embedding

    Returns (inserted_count, skipped_count).
    """
    # ── 1. Render slides to PNG ──────────────────────────────────────
    slides = render_pdf_to_slides(pdf_bytes, filename, zoom=zoom)
    if not slides:
        log.warning(f"  ⚠ No slides rendered from '{filename}' — skipping.")
        return 0, 0

    # ── 2. Extract text for the content column ───────────────────────
    # Reuse the existing SlideChunker so the text representation in the
    # content column matches the text-only baseline exactly.
    text_chunker = SlideChunker(subject_id=subject_id)
    text_chunks = text_chunker.chunk_pdf(pdf_bytes, filename)
    text_by_page: dict[int, str] = {tc.page: tc.text for tc in text_chunks}

    # ── 3. Pre-check hashes for deduplication ────────────────────────
    hashes = [
        make_multimodal_hash(subject_id, filename, s.page) for s in slides
    ]
    existing_hashes = find_existing_hashes(supabase, hashes)

    new_slides: list[SlideImage] = []
    new_hashes: list[str] = []
    skipped = 0
    seen_hashes: set[str] = set()

    for slide, h in zip(slides, hashes):
        if h in existing_hashes or h in seen_hashes:
            skipped += 1
        else:
            new_slides.append(slide)
            new_hashes.append(h)
            seen_hashes.add(h)

    if not new_slides:
        log.info(
            f"    ⏩ All {len(slides)} slides already in DB — "
            f"skipping embedding."
        )
        return 0, skipped

    if skipped > 0:
        log.info(
            f"    ⚡ {skipped} slides already in DB. "
            f"Embedding {len(new_slides)} new slides."
        )

    # ── 4. Embed and upsert each slide ───────────────────────────────
    inserted = 0

    for idx, (slide, content_hash) in enumerate(zip(new_slides, new_hashes)):
        # Text content for the content column (LLM generation needs this)
        text_content = text_by_page.get(
            slide.page,
            f"[{filename.replace('.pdf', '')} > Slide {slide.page}]",
        )

        # -- Embed ---------------------------------------------------
        try:
            if mode == "hybrid_text_image":
                # Use the first line (breadcrumb) as the text signal
                breadcrumb = text_content.split("\n")[0] if text_content else ""
                embedding = embedder.embed_text_and_image(
                    text=breadcrumb,
                    image_bytes=slide.image_bytes,
                )
            else:  # image_only
                embedding = embedder.embed_image(slide.image_bytes)
        except Exception as e:
            log.error(
                f"    ✗ Failed to embed slide {slide.page} of "
                f"'{filename}': {e}"
            )
            continue

        # -- Upsert to ece_documents ----------------------------------
        row = {
            "subject_id": subject_id,
            "document": filename,
            "page": slide.page,
            "content": text_content,
            "embedding": embedding,
            "content_hash": content_hash,
            "source_url": None,
        }

        try:
            response = (
                supabase.table("ece_documents")
                .upsert(
                    [row],
                    on_conflict="content_hash",
                    ignore_duplicates=True,
                )
                .execute()
            )
            row_inserted = len(response.data) if response.data else 0
            inserted += row_inserted
            status = "✓ inserted" if row_inserted else "⏩ dup"
            log.info(
                f"    → Slide {slide.page:>3}/{len(slides)} [{status}] "
                f"({len(embedding)}d vector, "
                f"{len(slide.image_bytes):,} bytes PNG)"
            )
        except Exception as e:
            log.error(f"    ✗ Upsert failed for slide {slide.page}: {e}")

        # Rate-limit delay (skip after last slide)
        if idx < len(new_slides) - 1:
            time.sleep(embed_delay)

    return inserted, skipped


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ECE Lecture RAG — Multimodal Slide Ingestion Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m ingestion.multimodal.ingest_multimodal "
            "--folder source_pdfs/OOP_all --subject oop_multimodal\n"
            "  python -m ingestion.multimodal.ingest_multimodal "
            "--folder source_pdfs/OOP_all --subject oop_mm_hybrid "
            "--mode hybrid_text_image\n"
        ),
    )
    parser.add_argument(
        "--folder",
        "-f",
        type=str,
        required=True,
        help="Path to folder containing PDF lecture files.",
    )
    parser.add_argument(
        "--subject",
        "-s",
        type=str,
        required=True,
        help=(
            "Subject ID for multimodal vectors "
            "(e.g. oop_multimodal, oop_mm_hybrid)."
        ),
    )
    parser.add_argument(
        "--mode",
        "-m",
        choices=["image_only", "hybrid_text_image"],
        default="image_only",
        help=(
            "Embedding mode: 'image_only' (pure visual, default) or "
            "'hybrid_text_image' (slide breadcrumb + image combined)."
        ),
    )
    parser.add_argument(
        "--zoom",
        type=float,
        default=2.0,
        help="PNG rendering zoom factor (default: 2.0 = 144 DPI).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_EMBED_DELAY,
        help=(
            f"Delay in seconds between embedding API calls "
            f"(default: {DEFAULT_EMBED_DELAY}s)."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Resolve folder path ──────────────────────────────────────────
    folder = Path(args.folder)
    if not folder.exists():
        project_root = Path(__file__).resolve().parent.parent.parent
        alt = project_root / args.folder
        if alt.exists():
            folder = alt
        else:
            log.error(f"Folder not found: '{args.folder}'")
            sys.exit(1)

    # ── Collect PDFs ─────────────────────────────────────────────────
    pdf_files = sorted(folder.rglob("*.pdf"))
    if not pdf_files:
        log.error(f"No PDF files found in '{folder}'")
        sys.exit(1)

    # ── Banner ───────────────────────────────────────────────────────
    log.info("=" * 64)
    log.info("ECE Lecture RAG — Multimodal Ingestion Pipeline")
    log.info(f"  Subject:   {args.subject}")
    log.info(f"  Mode:      {args.mode}")
    log.info(f"  Model:     gemini-embedding-2 (1536-dim, multimodal)")
    log.info(f"  Folder:    {folder.resolve()}")
    log.info(f"  PDFs:      {len(pdf_files)}")
    log.info(f"  Zoom:      {args.zoom}× ({int(72 * args.zoom)} DPI)")
    log.info(f"  Delay:     {args.delay}s between embed calls")
    log.info("=" * 64)

    # ── Clients ──────────────────────────────────────────────────────
    if not SUPABASE_URL or not SUPABASE_KEY:
        log.error("SUPABASE_URL and SUPABASE_KEY must be set in .env")
        sys.exit(1)

    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    embedder = MultimodalEmbedder()

    # ── Process each PDF ─────────────────────────────────────────────
    grand_inserted = 0
    grand_skipped = 0
    t_start = time.perf_counter()

    for pdf_path in pdf_files:
        log.info(f"\n[{args.subject}] {pdf_path.name}")
        try:
            pdf_bytes = pdf_path.read_bytes()
        except Exception as e:
            log.error(f"  ✗ Could not read '{pdf_path.name}': {e}")
            continue

        inserted, skipped = ingest_pdf_multimodal(
            supabase=supabase,
            embedder=embedder,
            subject_id=args.subject,
            filename=pdf_path.name,
            pdf_bytes=pdf_bytes,
            mode=args.mode,
            zoom=args.zoom,
            embed_delay=args.delay,
        )
        grand_inserted += inserted
        grand_skipped += skipped

        result = f"✓ {inserted} slides embedded"
        if skipped:
            result += f", {skipped} duplicates skipped"
        log.info(f"  {result}")

    elapsed = time.perf_counter() - t_start

    log.info("\n" + "=" * 64)
    log.info(
        f"  DONE. {len(pdf_files)} PDF(s) | "
        f"{grand_inserted} slides embedded | "
        f"{grand_skipped} duplicates skipped | "
        f"{elapsed:.1f}s total"
    )
    log.info("=" * 64)


if __name__ == "__main__":
    main()
