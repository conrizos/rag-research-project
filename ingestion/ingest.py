"""
ECE Lecture RAG — PDF Ingestion Pipeline v2
============================================
Dual-mode ingestion: local files OR Supabase Storage bucket.
Dual-provider embedding: Gemini (gemini-embedding-2, 1536-dim) & OpenAI (text-embedding-3-small).

USAGE
-----
# Local mode with Gemini (default provider) and custom chunking strategy
python ingestion/ingest.py --folder source_pdfs/500_100 --subject oop_500_100 --chunk-size 500 --chunk-overlap 100
python ingestion/ingest.py --folder source_pdfs/1000_200 --subject oop_1000_200 --chunk-size 1000 --chunk-overlap 200
python ingestion/ingest.py --folder source_pdfs/1500_300 --subject oop_1500_300 --chunk-size 1500 --chunk-overlap 300
python ingestion/ingest.py --folder source_pdfs/2000_400 --subject oop_2000_400 --chunk-size 2000 --chunk-overlap 400

DEDUPLICATION & TOKEN OPTIMIZATION
-----------------------------------
Each chunk is fingerprinted with a SHA-256 hash (scoped by subject_id) stored in `content_hash`.
Pre-embedding deduplication queries existing hashes from Supabase before calling
the embedding API, guaranteeing zero wasted tokens on re-runs or duplicate chunks.
A unique index ensures the DB rejects duplicate chunks silently.
"""

import argparse
import hashlib
import io
import logging
import os
import re
import sys
import time
import zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from typing import Generator
from urllib.parse import quote

import pypdf
import requests
from dotenv import load_dotenv
from supabase import create_client, Client

from ingestion.markdown_extractor import extract_pdf_to_markdown_pages
from ingestion.header_chunker import HeaderAwareChunker
from ingestion.slide_chunker import SlideChunker

# ─────────────────────────────────────────────
# 0. CONFIGURATION
# ─────────────────────────────────────────────
load_dotenv()

SUPABASE_URL: str = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY: str = os.environ.get("SUPABASE_KEY", "")
OPENAI_API_KEY: str = os.environ.get("OPENAI_API_KEY", "")
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")

SOURCE_DIR = Path(__file__).resolve().parent.parent / "source_pdfs"
DEFAULT_SUBJECT_ID = "GENERAL"

OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 8
HASH_CHECK_BATCH_SIZE = 50
MAX_RETRIES = 3
RETRY_DELAY = 5

# ─────────────────────────────────────────────
# 1. LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# 2. CLIENTS
# ─────────────────────────────────────────────
openai_client = None
if OPENAI_API_KEY:
    try:
        from openai import OpenAI
        openai_client = OpenAI(api_key=OPENAI_API_KEY)
    except Exception as e:
        log.warning(f"Could not initialize OpenAI client: {e}")

supabase: Client | None = create_client(SUPABASE_URL, SUPABASE_KEY) if (SUPABASE_URL and SUPABASE_KEY) else None


# ─────────────────────────────────────────────
# 3. TEXT UTILITIES
# ─────────────────────────────────────────────
def clean_extracted_text(text: str) -> str:
    """
    Clean and normalize extracted PDF text:
    - Normalizes line endings
    - Repairs words broken across lines by newline/whitespace artifacts (e.g. 'word\n \nword')
    - Collapses multiple horizontal spaces and tabs into single spaces
    - Cleans excessive blank lines while preserving paragraph boundaries
    """
    if not text:
        return ""
    # Map common private-use parenthesis artifacts found in canvas/Notion PDF exports
    text = text.replace("\ue081", "(").replace("\ue082", ")")
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Repair words broken by newline/whitespace artifacts (e.g., 'neural\n \nnetwork')
    text = re.sub(r"(?<=\S)[ \t]*\n[ \t]*\n(?=\S)", " ", text)
    # Collapse multiple horizontal spaces/tabs to a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Clean leading/trailing line whitespace and reduce excess blank lines
    lines = [line.strip() for line in text.split("\n")]
    cleaned_lines = []
    blank = False
    for line in lines:
        if line:
            cleaned_lines.append(line)
            blank = False
        elif not blank:
            cleaned_lines.append("")
            blank = True
    return "\n".join(cleaned_lines).strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks by character count."""
    chunks, start = [], 0
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    while start < len(text):
        chunk = text[start: start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
        start += chunk_size - chunk_overlap
    return chunks


def extract_pages_from_pdf_bytes(pdf_bytes: bytes, source_name: str) -> list[tuple[int, str]]:
    """
    Parse a PDF from raw bytes and return a list of (page_number, cleaned_page_text).
    Page numbers are 1-indexed.
    """
    pages: list[tuple[int, str]] = []
    try:
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        for i, page in enumerate(reader.pages):
            page_num = i + 1
            try:
                t = page.extract_text()
                if t:
                    cleaned = clean_extracted_text(t)
                    if cleaned:
                        pages.append((page_num, cleaned))
            except Exception as e:
                log.warning(f"    ⚠ Page {page_num} of '{source_name}' unreadable: {e}")
    except Exception as e:
        log.error(f"  ✗ Failed to parse PDF '{source_name}': {e}")
        return []
    return pages


def chunk_pages(
    pages: list[tuple[int, str]], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> list[tuple[int, str]]:
    """
    Split per-page texts into overlapping chunks while tracking originating page number.
    Returns list of (page_number, chunk_text).
    """
    chunk_list: list[tuple[int, str]] = []
    for page_num, text in pages:
        page_chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for c in page_chunks:
            chunk_list.append((page_num, c))
    return chunk_list


def chunk_pages_continuous(
    pages: list[tuple[int, str]], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> list[tuple[int, str]]:
    """
    Concatenate all pages and slice into true cross-page character chunks.
    Page number assigned to each chunk is the dominant originating page.
    """
    if not pages:
        return []

    full_text_parts = []
    page_spans = []  # (start_char, end_char, page_num)
    current_pos = 0

    for page_num, text in pages:
        t = text.strip()
        if not t:
            continue
        start_pos = current_pos
        end_pos = start_pos + len(t)
        page_spans.append((start_pos, end_pos, page_num))
        full_text_parts.append(t)
        current_pos = end_pos + 1  # newline separator

    full_text = "\n".join(full_text_parts)
    if not full_text:
        return []

    chunks: list[tuple[int, str]] = []
    start = 0
    step = chunk_size - chunk_overlap
    if step <= 0:
        step = chunk_size

    while start < len(full_text):
        chunk_slice = full_text[start : start + chunk_size]
        chunk_str = chunk_slice.strip()
        if chunk_str:
            slice_start = start
            slice_end = start + len(chunk_slice)
            page_char_counts = {}
            for p_start, p_end, p_num in page_spans:
                overlap_len = max(0, min(slice_end, p_end) - max(slice_start, p_start))
                if overlap_len > 0:
                    page_char_counts[p_num] = page_char_counts.get(p_num, 0) + overlap_len
            if page_char_counts:
                dominant_page = max(page_char_counts.items(), key=lambda x: x[1])[0]
            else:
                dominant_page = pages[0][0]
            chunks.append((dominant_page, chunk_str))

        if start + chunk_size >= len(full_text):
            break
        start += step

    return chunks


def make_content_hash(text: str, subject_id: str = "") -> str:
    """SHA-256 fingerprint of a chunk scoped by subject_id — 64-char hex string."""
    key = f"{subject_id}:{text}" if subject_id else text
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def find_existing_hashes(hashes: list[str]) -> set[str]:
    """
    Query Supabase to check which content_hashes already exist in ece_documents.
    Queries in batches of HASH_CHECK_BATCH_SIZE to avoid URL length limits.
    Returns a set of hashes that already exist in the database.
    """
    if not hashes:
        return set()

    existing_hashes: set[str] = set()
    unique_hashes = list(dict.fromkeys(hashes))

    for i in range(0, len(unique_hashes), HASH_CHECK_BATCH_SIZE):
        batch = unique_hashes[i: i + HASH_CHECK_BATCH_SIZE]
        try:
            response = (
                supabase.table("ece_documents")
                .select("content_hash")
                .in_("content_hash", batch)
                .execute()
            )
            if response.data:
                for row in response.data:
                    existing_hashes.add(row["content_hash"])
        except Exception as e:
            log.warning(
                f"  ⚠ Failed to pre-check content hashes (falling back to standard upsert): {e}"
            )
            return existing_hashes

    return existing_hashes


# ─────────────────────────────────────────────
# 4A. LOCAL FILE DISCOVERY
# ─────────────────────────────────────────────
def _iter_files_in_folder(
    folder: Path, subject_id: str
) -> Generator[tuple[str, str, bytes, None], None, None]:
    """Helper to yield PDFs and PDFs inside ZIPs from a specific directory or file."""
    files = sorted(folder.rglob("*")) if folder.is_dir() else [folder]
    for fp in files:
        if fp.is_dir() or fp.name.startswith("."):
            continue
        suffix = fp.suffix.lower()
        if suffix == ".pdf":
            try:
                yield subject_id, fp.name, fp.read_bytes(), None
            except Exception as e:
                log.error(f"  ✗ Could not read '{fp}': {e}")

        elif suffix == ".zip":
            log.info(f"  📦 Extracting ZIP: {fp.name}")
            try:
                with zipfile.ZipFile(fp, "r") as zf:
                    # Filter out macOS AppleDouble files like __MACOSX and ._*
                    pdf_entries = [
                        n for n in zf.namelist()
                        if n.lower().endswith(".pdf")
                        and not n.startswith("__MACOSX")
                        and not Path(n).name.startswith("._")
                    ]
                    if not pdf_entries:
                        log.warning(f"  ⚠ No valid PDFs inside {fp.name}")
                    for entry in pdf_entries:
                        try:
                            fname = Path(entry).name
                            log.info(f"    → {fname}")
                            yield subject_id, fname, zf.read(entry), None
                        except Exception as e:
                            log.error(f"  ✗ Could not read '{entry}': {e}")
            except zipfile.BadZipFile as e:
                log.error(f"  ✗ Bad ZIP '{fp.name}': {e}")

        elif suffix == ".rar":
            log.warning(f"  ⚠ RAR skipped: '{fp.name}'. Extract manually and re-run.")


def iter_local_pdfs(
    source_dir: Path,
    target_folder: Path | None = None,
    subject_override: str | None = None,
) -> Generator[tuple[str, str, bytes, None], None, None]:
    """
    Yields (subject_id, filename, pdf_bytes, source_url=None)
    Supports: direct PDFs and ZIPs containing PDFs in subject subfolders.
    """
    if target_folder is not None:
        subject_id = subject_override or target_folder.name
        yield from _iter_files_in_folder(target_folder, subject_id)
        return

    for item in sorted(source_dir.iterdir()):
        subject_id = subject_override or (item.name if item.is_dir() else DEFAULT_SUBJECT_ID)
        yield from _iter_files_in_folder(item, subject_id)


# ─────────────────────────────────────────────
# 4B. SUPABASE STORAGE DISCOVERY
# ─────────────────────────────────────────────
def build_public_url(bucket_name: str, file_name: str) -> str:
    """Construct the Supabase Storage public URL for a file."""
    encoded_bucket = quote(bucket_name, safe="")
    encoded_file = quote(file_name, safe="")
    return f"{SUPABASE_URL}/storage/v1/object/public/{encoded_bucket}/{encoded_file}"


def iter_storage_pdfs(
    bucket_name: str,
    subject_id: str,
) -> Generator[tuple[str, str, bytes, str], None, None]:
    """
    Lists all files in a Supabase Storage bucket, downloads each PDF
    (and PDFs inside ZIPs), and yields (subject_id, filename, pdf_bytes, source_url).
    """
    log.info(f"  🗄  Listing bucket: '{bucket_name}'")
    try:
        items = supabase.storage.from_(bucket_name).list()
    except Exception as e:
        log.error(f"  ✗ Could not list bucket '{bucket_name}': {e}")
        return

    if not items:
        log.warning(f"  ⚠ Bucket '{bucket_name}' is empty.")
        return

    for item in sorted(items, key=lambda x: x.get("name", "")):
        file_name: str = item.get("name", "")
        if not file_name:
            continue

        suffix = Path(file_name).suffix.lower()

        if suffix == ".pdf":
            public_url = build_public_url(bucket_name, file_name)
            log.info(f"  📄 Downloading: {file_name}")
            try:
                pdf_bytes: bytes = supabase.storage.from_(bucket_name).download(file_name)
                yield subject_id, file_name, pdf_bytes, public_url
            except Exception as e:
                log.error(f"  ✗ Download failed for '{file_name}': {e}")

        elif suffix == ".zip":
            log.info(f"  📦 Downloading ZIP: {file_name}")
            try:
                zip_bytes: bytes = supabase.storage.from_(bucket_name).download(file_name)
                with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                    pdf_entries = [
                        n for n in zf.namelist()
                        if n.lower().endswith(".pdf")
                        and not n.startswith("__MACOSX")
                        and not Path(n).name.startswith("._")
                    ]
                    if not pdf_entries:
                        log.warning(f"  ⚠ No PDFs inside {file_name}")
                    for entry in pdf_entries:
                        try:
                            fname = Path(entry).name
                            log.info(f"    → {fname}")
                            public_url = build_public_url(bucket_name, file_name)
                            yield subject_id, fname, zf.read(entry), public_url
                        except Exception as e:
                            log.error(f"  ✗ Could not read '{entry}' in zip: {e}")
            except Exception as e:
                log.error(f"  ✗ Failed to process ZIP '{file_name}': {e}")

        else:
            log.info(f"  ⏩ Skipping non-PDF/ZIP: {file_name}")


# ─────────────────────────────────────────────
# 5. EMBEDDING ENGINES
# ─────────────────────────────────────────────
def embed_gemini_batch(texts: list[str], dimensions: int = 1536) -> list[list[float]]:
    """Embed texts using Google Gemini embedding model with 1536 dimensions and rate-limit backoff."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")

    url = f"https://generativelanguage.googleapis.com/v1beta/{GEMINI_EMBEDDING_MODEL}:batchEmbedContents?key={GEMINI_API_KEY}"
    payload = {
        "requests": [
            {
                "model": GEMINI_EMBEDDING_MODEL,
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": dimensions,
            }
            for t in texts
        ]
    }
    
    max_rate_limit_retries = 5
    for attempt in range(max_rate_limit_retries):
        response = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=45)
        if response.status_code == 429:
            sleep_time = 35.0
            try:
                err_data = response.json()
                for detail in err_data.get("error", {}).get("details", []):
                    if "retryDelay" in detail:
                        raw_delay = str(detail["retryDelay"]).rstrip("s")
                        sleep_time = min(float(raw_delay) + 2.0, 45.0)
                        break
            except Exception:
                pass
            sleep_time = min(max(sleep_time, 10.0), 45.0)
            log.warning(
                f"  ⏳ Gemini 429 Quota Exceeded (Free tier 100 RPM). "
                f"Auto-pausing for {sleep_time:.1f}s before retry ({attempt + 1}/{max_rate_limit_retries})..."
            )
            time.sleep(sleep_time)
            continue

        if response.status_code != 200:
            raise RuntimeError(f"Gemini API returned status {response.status_code}: {response.text}")

        data = response.json()
        embeddings = data.get("embeddings", [])
        if not embeddings:
            raise RuntimeError(f"No embeddings in Gemini response: {data}")

        return [e["values"] for e in embeddings]

    raise RuntimeError(f"Gemini rate limit exceeded after {max_rate_limit_retries} backoff attempts.")


def embed_openai_batch(texts: list[str], dimensions: int = 1536) -> list[list[float]]:
    """Embed texts using OpenAI embedding model with 1536 dimensions."""
    if not openai_client:
        raise ValueError("OpenAI client is not configured (check OPENAI_API_KEY).")

    response = openai_client.embeddings.create(
        model=OPENAI_EMBEDDING_MODEL,
        input=texts,
        dimensions=dimensions,
    )
    return [item.embedding for item in response.data]


def embed_batch(texts: list[str], provider: str = "gemini") -> list[list[float]]:
    """Embed a batch of texts with retry and fallback logic."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if provider == "gemini":
                return embed_gemini_batch(texts, dimensions=1536)
            else:
                return embed_openai_batch(texts, dimensions=1536)
        except Exception as e:
            if attempt == MAX_RETRIES:
                log.error(f"  ✗ Embedding failed with {provider} after {MAX_RETRIES} attempts: {e}")
                # Try fallback provider if primary was gemini and openai key exists
                if provider == "gemini" and OPENAI_API_KEY:
                    log.info("  🔄 Falling back to OpenAI embeddings...")
                    try:
                        return embed_openai_batch(texts, dimensions=1536)
                    except Exception as fb_err:
                        log.error(f"  ✗ Fallback also failed: {fb_err}")
                raise
            log.warning(f"  ⚠ Attempt {attempt} failed: {e}. Retrying in {RETRY_DELAY}s...")
            time.sleep(RETRY_DELAY)


# ─────────────────────────────────────────────
# 6. SUPABASE UPSERT WITH DEDUPLICATION
# ─────────────────────────────────────────────
def upsert_chunks(
    subject_id: str,
    filename: str,
    chunks: list[tuple[int, str]] | list[str],
    embeddings: list[list[float]],
    source_url: str | None,
) -> tuple[int, int]:
    """
    Insert chunk rows into ece_documents with document and page metadata.
    Each row includes a content_hash scoped by subject_id.
    """
    rows = []
    for item, embedding in zip(chunks, embeddings):
        if isinstance(item, tuple):
            page_num, chunk_text = item
        else:
            page_num, chunk_text = None, item

        rows.append(
            {
                "subject_id": subject_id,
                "document": filename,
                "page": page_num,
                "content": chunk_text,
                "embedding": embedding,
                "content_hash": make_content_hash(chunk_text, subject_id),
                "source_url": source_url,
            }
        )

    response = (
        supabase.table("ece_documents")
        .upsert(rows, on_conflict="content_hash", ignore_duplicates=True)
        .execute()
    )

    inserted = len(response.data) if response.data else 0
    skipped = len(rows) - inserted
    return inserted, skipped


# ─────────────────────────────────────────────
# 7. CORE INGESTION FOR ONE PDF
# ─────────────────────────────────────────────
def ingest_pdf(
    subject_id: str,
    filename: str,
    pdf_bytes: bytes,
    source_url: str | None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    provider: str = "gemini",
    continuous: bool = False,
    chunk_strategy: str = "fixed",
) -> tuple[int, int]:
    """
    Full pipeline: extract pages → chunk with page tracking → pre-check hashes → embed new chunks → upsert.
    Returns (total_inserted, total_skipped).
    """
    if chunk_strategy == "markdown_headers":
        md_pages = extract_pdf_to_markdown_pages(pdf_bytes, filename)
        if not md_pages:
            log.warning(f"  ⚠ No markdown extracted from '{filename}' — skipping.")
            return 0, 0
        chunker = HeaderAwareChunker(
            target_chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            subject_id=subject_id,
        )
        header_chunks = chunker.chunk_pages(md_pages, filename)
        chunk_items = [(hc.dominant_page, hc.text) for hc in header_chunks]
        strategy_desc = f"markdown_headers (target_size={chunk_size})"
        log.info(f"    → {len(chunk_items)} header chunks across {len(md_pages)} pages | Strategy: {strategy_desc}")
    elif chunk_strategy == "slide_level":
        slide_chunker = SlideChunker(subject_id=subject_id)
        slide_chunks = slide_chunker.chunk_pdf(pdf_bytes, filename)
        chunk_items = [(sc.page, sc.text) for sc in slide_chunks]
        strategy_desc = "slide_level (1 slide = 1 chunk)"
        log.info(f"    → {len(chunk_items)} slide chunks across {len(slide_chunks)} pages | Strategy: {strategy_desc}")
    else:
        pages = extract_pages_from_pdf_bytes(pdf_bytes, filename)
        if not pages:
            log.warning(f"  ⚠ No extractable text in '{filename}' — skipping.")
            return 0, 0

        if continuous:
            chunk_items = chunk_pages_continuous(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        else:
            chunk_items = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        strategy_desc = f"{chunk_size}_{chunk_overlap} (continuous)" if continuous else f"{chunk_size}_{chunk_overlap}"
        log.info(f"    → {len(chunk_items)} chunks across {len(pages)} pages | Strategy: {strategy_desc}")

    if not chunk_items:
        log.warning(f"  ⚠ No chunks produced for '{filename}' — skipping.")
        return 0, 0

    # 1. Pre-calculate scoped content hashes
    chunk_hashes = [make_content_hash(c[1], subject_id) for c in chunk_items]

    # 2. Pre-check against Supabase
    existing_hashes = find_existing_hashes(chunk_hashes)

    # 3. Filter out chunks already in DB or duplicated within doc
    new_chunks: list[tuple[int, str]] = []
    seen_in_this_doc: set[str] = set()
    already_in_db_count = 0
    duplicate_within_doc_count = 0

    for item, h in zip(chunk_items, chunk_hashes):
        if h in existing_hashes:
            already_in_db_count += 1
        elif h in seen_in_this_doc:
            duplicate_within_doc_count += 1
        else:
            seen_in_this_doc.add(h)
            new_chunks.append(item)

    pre_skipped = already_in_db_count + duplicate_within_doc_count

    if not new_chunks:
        log.info(
            f"    ⏩ All {len(chunk_items)} chunks already exist in DB — skipping embedding."
        )
        return 0, pre_skipped

    if pre_skipped > 0:
        log.info(
            f"    ⚡ Token Saver: {already_in_db_count} chunks already in DB, "
            f"{duplicate_within_doc_count} duplicate chunks within doc skipped before embedding. "
            f"Only embedding {len(new_chunks)} new chunks."
        )

    total_inserted = 0
    total_skipped = pre_skipped

    for batch_start in range(0, len(new_chunks), EMBED_BATCH_SIZE):
        batch = new_chunks[batch_start: batch_start + EMBED_BATCH_SIZE]
        raw_texts = [c[1] for c in batch]
        embeddings = embed_batch(raw_texts, provider=provider)
        inserted, skipped = upsert_chunks(
            subject_id=subject_id,
            filename=filename,
            chunks=batch,
            embeddings=embeddings,
            source_url=source_url,
        )
        total_inserted += inserted
        total_skipped += skipped
        status = f"{inserted} inserted"
        if skipped:
            status += f", {skipped} duplicate(s) skipped"
        log.info(f"    → Batch {batch_start // EMBED_BATCH_SIZE + 1}: {status}")
        time.sleep(4.0)

    return total_inserted, total_skipped


# ─────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ECE Lecture RAG — Ingestion Pipeline v2")
    parser.add_argument(
        "--source",
        choices=["local", "storage"],
        default="local",
        help="Ingest from local source_pdfs/ folder (default) or Supabase Storage bucket.",
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default=None,
        help="[storage mode] Name of the Supabase Storage bucket (e.g. oop-lectures).",
    )
    parser.add_argument(
        "--subject",
        "-s",
        type=str,
        default=None,
        help="Subject identifier (e.g. oop_1000_200). Chunks will be tagged with this subject_id.",
    )
    parser.add_argument(
        "--folder",
        "-f",
        type=str,
        default=None,
        help="[local mode] Relative or absolute path to a specific folder to ingest.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
        help=f"Chunk size in characters (default: {CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=CHUNK_OVERLAP,
        help=f"Chunk overlap in characters (default: {CHUNK_OVERLAP}).",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai"],
        default="gemini",
        help="Embedding provider: gemini (default) or openai.",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Enable continuous cross-page character chunking across slide boundaries.",
    )
    parser.add_argument(
        "--chunk-strategy",
        choices=["fixed", "markdown_headers", "slide_level"],
        default="slide_level",
        help="Chunking strategy: 'slide_level' (1 slide = 1 chunk, baseline), 'fixed' (character window), or 'markdown_headers' (pymupdf4llm hierarchical chunks).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model_display = GEMINI_EMBEDDING_MODEL if args.provider == "gemini" else OPENAI_EMBEDDING_MODEL
    log.info("=" * 60)
    log.info("ECE Lecture RAG — Ingestion Pipeline v2")
    log.info(f"  Mode:       {args.source}")
    log.info(f"  Provider:   {args.provider} ({model_display})")
    if args.chunk_strategy == "slide_level":
        mode_detail = "slide_level (1 slide = 1 chunk, baseline)"
    elif args.chunk_strategy == "markdown_headers":
        mode_detail = f"markdown_headers (target {args.chunk_size} chars / {args.chunk_overlap} overlap)"
    else:
        mode_detail = f"fixed ({args.chunk_size} chars / {args.chunk_overlap} overlap)"
        if args.continuous:
            mode_detail += " (continuous cross-page stream)"
    log.info(f"  Chunks:     {mode_detail}")
    log.info(f"  Dedup:      ON (pre-embedding scoped content_hash check)")
    log.info("=" * 60)

    if args.source == "storage":
        if not args.bucket:
            log.error("--bucket is required in storage mode. Example: --bucket oop-lectures")
            sys.exit(1)
        subject_id = args.subject or args.bucket.upper().replace("-", "_")
        log.info(f"  Bucket:  {args.bucket}")
        log.info(f"  Subject: {subject_id}\n")
        pdf_generator = iter_storage_pdfs(args.bucket, subject_id)
    else:
        if not SOURCE_DIR.exists():
            log.error(f"source_pdfs directory not found at '{SOURCE_DIR.resolve()}'")
            sys.exit(1)

        target_folder: Path | None = None
        if args.folder:
            candidate = Path(args.folder)
            if candidate.exists():
                target_folder = candidate
            elif (SOURCE_DIR / args.folder).exists():
                target_folder = SOURCE_DIR / args.folder
            elif (Path.cwd() / args.folder).exists():
                target_folder = Path.cwd() / args.folder
            else:
                log.error(f"Target folder '{args.folder}' does not exist.")
                sys.exit(1)
            log.info(f"  Target:  {target_folder.resolve()}")
        elif args.subject:
            subject_folder = SOURCE_DIR / args.subject
            if subject_folder.exists():
                target_folder = subject_folder
                log.info(f"  Target:  {target_folder.resolve()} (filtered by subject)")
            else:
                log.info(f"  Subject: {args.subject} (scanning {SOURCE_DIR.resolve()})")
        else:
            log.info(f"  Source:  {SOURCE_DIR.resolve()} (all folders)")

        log.info("")
        pdf_generator = iter_local_pdfs(
            SOURCE_DIR,
            target_folder=target_folder,
            subject_override=args.subject,
        )

    grand_inserted = grand_skipped = pdf_count = 0

    for subject_id, filename, pdf_bytes, source_url in pdf_generator:
        log.info(f"\n[{subject_id}] {filename}")
        inserted, skipped = ingest_pdf(
            subject_id=subject_id,
            filename=filename,
            pdf_bytes=pdf_bytes,
            source_url=source_url,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            provider=args.provider,
            continuous=args.continuous,
            chunk_strategy=args.chunk_strategy,
        )
        grand_inserted += inserted
        grand_skipped += skipped
        pdf_count += 1

        result = f"✓ {inserted} chunks ingested"
        if skipped:
            result += f", {skipped} duplicates skipped"
        log.info(f"  {result}")

    log.info("\n" + "=" * 60)
    log.info(f"  DONE. {pdf_count} PDF(s) | {grand_inserted} inserted | {grand_skipped} duplicates skipped")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
