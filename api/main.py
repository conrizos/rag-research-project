"""
ECE Lecture RAG — FastAPI Backend
=================================
Exposes REST endpoints for:
  - GET  /                   -> Zero-build web frontend
  - GET  /api/health         -> Service health and active baseline config
  - GET  /api/options        -> Available subjects in Supabase + baseline options
  - POST /api/query          -> Scoped retrieval + Gemini grounded generation + live evaluation
  - POST /api/ingest/upload  -> Folder/PDF ingestion using selected chunking strategy
"""

import io
import logging
import os
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    IngestFileSummary,
    IngestResponse,
    LatencyMetrics,
    OptionsResponse,
    QueryRequest,
    QueryResponse,
    SubjectInfo,
)
from evaluation.answer_evaluator import DEFAULT_EVAL_MODEL, ResponseEvaluator
from generation.generator import DEFAULT_GEMINI_MODEL, GeminiAnswerGenerator
from generation.models import GenerationConfig
from retrieval.search import UnifiedRetriever

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

# Discarded experimental chunking corpora excluded from the production subject dropdown
DISCARDED_EXPERIMENT_SUBJECTS = {
    "500_100",
    "1000_200",
    "1500_300",
    "2000_400",
    "oop_500_100",
    "oop_1000_200",
    "oop_1500_300",
    "oop_2000_400",
    "oop_markdown_headers",
    "markdown_headers",
    "GENERAL",
}

app = FastAPI(
    title="ECE Lecture RAG — Text Retrieval API",
    version="1.0.0",
    description="Grounded Text RAG API powered by Slide-Level Dense Retrieval and Gemini.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_retriever: Optional[UnifiedRetriever] = None
_generator: Optional[GeminiAnswerGenerator] = None
_evaluator: Optional[ResponseEvaluator] = None


def get_retriever() -> UnifiedRetriever:
    global _retriever
    if _retriever is None:
        _retriever = UnifiedRetriever()
    return _retriever


def get_generator() -> GeminiAnswerGenerator:
    global _generator
    if _generator is None:
        _generator = GeminiAnswerGenerator(config=GenerationConfig(model=DEFAULT_GEMINI_MODEL))
    return _generator


def get_evaluator() -> ResponseEvaluator:
    global _evaluator
    if _evaluator is None:
        _evaluator = ResponseEvaluator(model=DEFAULT_EVAL_MODEL)
    return _evaluator


def fetch_available_subjects(retriever: UnifiedRetriever) -> List[SubjectInfo]:
    """Paginate through ece_documents to list active subject_ids and chunk counts."""
    counts: Dict[str, int] = {}
    batch_size = 1000
    offset = 0

    while True:
        res = (
            retriever.supabase.table("ece_documents")
            .select("subject_id")
            .range(offset, offset + batch_size - 1)
            .execute()
        )
        rows = res.data or []
        for row in rows:
            sid = (row.get("subject_id") or "").strip()
            if sid and sid not in DISCARDED_EXPERIMENT_SUBJECTS:
                counts[sid] = counts.get(sid, 0) + 1
        if len(rows) < batch_size:
            break
        offset += batch_size

    # Prioritize baseline oop_slide_level first, then alphabetical
    sorted_items = sorted(
        counts.items(),
        key=lambda kv: (0 if kv[0] == "oop_slide_level" else 1, kv[0].lower()),
    )
    return [SubjectInfo(subject_id=sid, chunk_count=cnt) for sid, cnt in sorted_items]


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "baseline": {
            "chunk_strategy": "slide_level",
            "retrieval_mode": "dense",
            "top_k": 3,
            "threshold": 0.0,
            "generation_model": DEFAULT_GEMINI_MODEL,
            "evaluation_model": DEFAULT_EVAL_MODEL,
        },
    }


@app.get("/api/options", response_model=OptionsResponse)
def get_options():
    try:
        retriever = get_retriever()
        subjects = fetch_available_subjects(retriever)
    except Exception as e:
        log.error(f"Failed to fetch subjects from Supabase: {e}")
        raise HTTPException(status_code=500, detail=f"Could not fetch subjects: {e}")

    return OptionsResponse(
        subjects=subjects,
        baseline_defaults={
            "subject_id": None,  # Mandatory user selection, never preset
            "mode": "dense",
            "top_k": 3,
            "first_stage_k": 25,
            "threshold": 0.0,
            "chunk_strategy": "slide_level",
            "strict_grounding": True,
            "evaluate_response": True,
        },
        retrieval_modes=[
            {"value": "dense", "label": "Dense Vector (Baseline)"},
            {"value": "hybrid", "label": "Hybrid Fusion (Dense + BM25)"},
            {"value": "sparse", "label": "Sparse Lexical (BM25)"},
            {"value": "hybrid_rerank", "label": "Hybrid + FlashRank (Experimental)"},
        ],
        ingestion_strategies=[
            {"value": "slide_level", "label": "Slide-by-Slide (Baseline 1:1)"},
            {"value": "multimodal", "label": "Multimodal (Slide Images via Gemini)"},
            {"value": "fixed", "label": "Fixed Character Window"},
            {"value": "markdown_headers", "label": "Markdown Headers"},
        ],
    )


@app.post("/api/query", response_model=QueryResponse)
def query_rag(req: QueryRequest):
    t_total = time.perf_counter()

    try:
        retriever = get_retriever()
        generator = get_generator()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Backend initialization error: {e}")

    try:
        retrieval_res = retriever.retrieve(
            query=req.query,
            subject_id=req.subject_id,
            top_k=req.top_k,
            match_threshold=req.threshold,
            mode=req.mode,
            first_stage_k=req.first_stage_k,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.error(f"Retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=f"Retrieval error: {e}")

    try:
        gen_cfg = GenerationConfig(
            model=DEFAULT_GEMINI_MODEL,
            strict_grounding=req.strict_grounding,
            refusal_threshold=req.threshold,
        )
        gen_res = generator.generate(
            question=req.query,
            subject_id=req.subject_id,
            chunks=retrieval_res.chunks,
            config_override=gen_cfg,
        )
    except Exception as e:
        log.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Generation error: {e}")

    eval_res = None
    eval_ms = 0.0
    if req.evaluate_response:
        try:
            evaluator = get_evaluator()
            eval_res = evaluator.evaluate(
                question=req.query,
                chunks=retrieval_res.chunks,
                generated=gen_res,
            )
            eval_ms = eval_res.evaluation_latency_ms
        except Exception as e:
            log.warning(f"Live response evaluation failed (non-fatal): {e}")

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

    return QueryResponse(
        question=req.query,
        subject_id=req.subject_id,
        mode=req.mode,
        top_k=req.top_k,
        answer=gen_res.answer,
        refused=gen_res.refused,
        refusal_reason=gen_res.refusal_reason,
        citations=gen_res.citations,
        retrieved_chunks=retrieval_res.chunks,
        evaluation=eval_res,
        metrics=LatencyMetrics(
            retrieval_ms=round(retrieval_res.execution_time_ms, 2),
            generation_ms=round(gen_res.generation_latency_ms, 2),
            evaluation_ms=round(eval_ms, 2),
            total_ms=total_ms,
        ),
        model_used=gen_res.model_used,
        token_usage=gen_res.token_usage,
    )


@app.post("/api/ingest/upload", response_model=IngestResponse)
async def ingest_uploaded_folder(
    subject_id: str = Form(...),
    chunk_strategy: str = Form("slide_level"),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(200),
    continuous: bool = Form(False),
    provider: str = Form("gemini"),
    files: List[UploadFile] = File(...),
):
    """Ingest uploaded PDF/ZIP files (from folder upload) into Supabase under subject_id."""
    from ingestion.ingest import ingest_pdf

    clean_subject = subject_id.strip()
    if not clean_subject:
        raise HTTPException(status_code=400, detail="subject_id is required for ingestion.")
    if chunk_strategy not in ("slide_level", "multimodal", "fixed", "markdown_headers"):
        raise HTTPException(status_code=400, detail=f"Invalid chunk_strategy: {chunk_strategy}")
    if provider not in ("gemini", "openai"):
        raise HTTPException(status_code=400, detail=f"Invalid provider: {provider}")
    if not files:
        raise HTTPException(status_code=400, detail="At least one PDF or ZIP file is required.")

    details: List[IngestFileSummary] = []
    total_inserted = 0
    total_skipped = 0
    processed_count = 0

    for up in files:
        raw_name = Path(up.filename or "document").name
        if raw_name.startswith("."):
            continue
        suffix = Path(raw_name).suffix.lower()
        content_bytes = await up.read()

        if suffix == ".pdf":
            try:
                if chunk_strategy == "multimodal":
                    from ingestion.multimodal.embedder import MultimodalEmbedder
                    from ingestion.multimodal.ingest_multimodal import ingest_pdf_multimodal
                    ins, skp = ingest_pdf_multimodal(
                        supabase=get_retriever().supabase,
                        embedder=MultimodalEmbedder(),
                        subject_id=clean_subject,
                        filename=raw_name,
                        pdf_bytes=content_bytes,
                        mode="image_only",
                    )
                else:
                    ins, skp = ingest_pdf(
                        subject_id=clean_subject,
                        filename=raw_name,
                        pdf_bytes=content_bytes,
                        source_url=None,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        provider=provider,
                        continuous=continuous,
                        chunk_strategy=chunk_strategy,
                    )
                total_inserted += ins
                total_skipped += skp
                processed_count += 1
                details.append(
                    IngestFileSummary(filename=raw_name, inserted=ins, skipped=skp, status="ok")
                )
            except Exception as e:
                log.error(f"Ingestion failed for '{raw_name}': {e}")
                details.append(
                    IngestFileSummary(filename=raw_name, inserted=0, skipped=0, status=f"error: {e}")
                )

        elif suffix == ".zip":
            try:
                with zipfile.ZipFile(io.BytesIO(content_bytes), "r") as zf:
                    pdf_entries = [
                        n
                        for n in zf.namelist()
                        if n.lower().endswith(".pdf")
                        and not n.startswith("__MACOSX")
                        and not Path(n).name.startswith("._")
                    ]
                    for entry in pdf_entries:
                        fname = Path(entry).name
                        ins, skp = ingest_pdf(
                            subject_id=clean_subject,
                            filename=fname,
                            pdf_bytes=zf.read(entry),
                            source_url=None,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            provider=provider,
                            continuous=continuous,
                            chunk_strategy=chunk_strategy,
                        )
                        total_inserted += ins
                        total_skipped += skp
                        processed_count += 1
                        details.append(
                            IngestFileSummary(filename=fname, inserted=ins, skipped=skp, status="ok")
                        )
            except Exception as e:
                log.error(f"ZIP ingestion failed for '{raw_name}': {e}")
                details.append(
                    IngestFileSummary(filename=raw_name, inserted=0, skipped=0, status=f"error: {e}")
                )
        else:
            details.append(
                IngestFileSummary(filename=raw_name, inserted=0, skipped=0, status="skipped (not PDF/ZIP)")
            )

    # Invalidate retriever caches for this subject so new chunks are immediately queryable
    if _retriever is not None:
        _retriever._metadata_cache.pop(clean_subject, None)
        _retriever._bm25_indices.pop(clean_subject, None)
        keys_to_drop = [k for k in _retriever._dense_cache if k.startswith(f"{clean_subject}:")]
        for k in keys_to_drop:
            _retriever._dense_cache.pop(k, None)

    return IngestResponse(
        subject_id=clean_subject,
        chunk_strategy=chunk_strategy,
        files_processed=processed_count,
        total_inserted=total_inserted,
        total_skipped=total_skipped,
        details=details,
    )
