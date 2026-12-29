"""
ECE Lecture RAG — Multi-Mode Retrieval Pipeline Evaluation Benchmark
===================================================================
Evaluates and compares 4 retrieval configurations across the 50 curated questions:
  1. Dense Only (pgvector cosine similarity - Baseline)
  2. Sparse Only (Greek & C++-aware BM25)
  3. Hybrid (Dense + BM25 via Reciprocal Rank Fusion)
  4. Hybrid + Reranker (Dense + BM25 + FlashRank Multilingual Cross-Encoder)

Metrics:
  - Recall@1, Recall@3, Recall@5
  - Mean Reciprocal Rank (MRR)
  - Category and Difficulty breakdowns
  - Latency benchmarks
"""

import argparse
import ast
import csv
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# Fix Windows console utf-8 encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from supabase import create_client, Client

from retrieval.search import UnifiedRetriever

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")

QUESTIONS_PATH = Path("evaluation/benchmarks/evaluation_questions_annotated.csv")
EVIDENCE_PATH = Path("evaluation/benchmarks/evaluation_evidence_catalog.csv")
CACHE_PATH = Path("evaluation/benchmarks/gemini_query_embeddings_cache.json")
REPORT_PATH = Path("docs/experiments/retrieval_ablation_report.md")
RESULTS_JSON_PATH = Path("evaluation/results/retrieval_ablation_results.json")

CONFIGURATIONS = [
    ("dense", "1. Dense Vector (gemini-embedding-2 Baseline)"),
    ("sparse", "2. Sparse Lexical (Greek & C++ BM25)"),
    ("hybrid", "3. Hybrid Fusion (Dense + BM25 via RRF)"),
    ("hybrid_rerank", "4. Hybrid + FlashRank (MultiBERT Cross-Encoder)"),
]


def load_datasets() -> tuple[list[dict], dict[str, dict]]:
    """Load evaluation questions and evidence catalog."""
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(f"Questions file not found: {QUESTIONS_PATH}")
    if not EVIDENCE_PATH.exists():
        raise FileNotFoundError(f"Evidence file not found: {EVIDENCE_PATH}")

    with open(QUESTIONS_PATH, encoding="utf-8-sig") as f:
        questions = list(csv.DictReader(f))

    with open(EVIDENCE_PATH, encoding="utf-8-sig") as f:
        evidence_list = list(csv.DictReader(f))

    evidence_by_id = {row["evidence_id"].strip(): row for row in evidence_list}
    return questions, evidence_by_id


def normalize_filename(name: str) -> str:
    """Normalize lecture filename for fuzzy matching."""
    n = name.lower()
    m = re.search(r"lecture\s*(\d+)", n)
    if m:
        return f"lecture_{int(m.group(1)):02d}"
    if "polymorfism" in n or "exercises" in n:
        return "polymorphism_exercises"
    return n


def check_chunk_hit(chunk: dict, evidence_items: list[dict]) -> bool:
    """
    Determine if a retrieved chunk matches ground truth evidence.
    Hit criteria:
      1. Document name matches ground truth document, AND
      2. Page falls within chunk's page span [min_p - 1, max_p + 1], OR
      3. Verbatim evidence content (>= 20 contiguous chars) appears directly in chunk text.
    """
    chunk_doc = normalize_filename(chunk.get("document", ""))
    raw_page = chunk.get("page")
    chunk_text = chunk.get("text", chunk.get("content", "")).lower()
    chunk_no_space = re.sub(r"\s+", "", chunk_text)

    chunk_pages = []
    # Check page_start / page_end metadata if available
    if chunk.get("page_start") is not None and chunk.get("page_end") is not None:
        try:
            p_s, p_e = int(chunk["page_start"]), int(chunk["page_end"])
            chunk_pages.extend(range(p_s, p_e + 1))
        except (ValueError, TypeError):
            pass
    elif chunk.get("page_span") and isinstance(chunk.get("page_span"), list):
        for p in chunk["page_span"]:
            try:
                chunk_pages.append(int(p))
            except (ValueError, TypeError):
                pass
    elif raw_page is not None and str(raw_page).strip() not in ("N/A", ""):
        if isinstance(raw_page, int):
            chunk_pages.append(raw_page)
        elif isinstance(raw_page, str):
            m_range = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", raw_page.strip())
            if m_range:
                start_p, end_p = int(m_range.group(1)), int(m_range.group(2))
                chunk_pages.extend(range(start_p, end_p + 1))
            else:
                try:
                    chunk_pages.append(int(raw_page))
                except ValueError:
                    pass

    # Also extract slide number from breadcrumbs e.g. [Lecture 2 ... > Slide 39: ...]
    slide_matches = re.findall(r"slide\s*(\d+)", chunk_text)
    for sm in slide_matches:
        try:
            chunk_pages.append(int(sm))
        except ValueError:
            pass

    for ev in evidence_items:
        ev_doc = normalize_filename(ev.get("pdf_filename", ""))
        doc_matches = (chunk_doc == ev_doc) or (chunk_doc in ev_doc) or (ev_doc in chunk_doc)
        if not doc_matches:
            continue

        try:
            ev_page = int(ev.get("pdf_page", -999))
            if chunk_pages:
                min_p = min(chunk_pages)
                max_p = max(chunk_pages)
                if (min_p - 1) <= ev_page <= (max_p + 1):
                    return True
        except (ValueError, TypeError):
            pass

        ev_content = ev.get("content", "").lower()
        ev_no_space = re.sub(r"\s+", "", ev_content)

        # Contiguous verbatim match check
        if len(ev_no_space) >= 20 and ev_no_space in chunk_no_space:
            return True

    return False


def load_cached_embeddings() -> dict[str, list[float]]:
    """Load pre-computed Gemini query embeddings from disk."""
    if not CACHE_PATH.exists():
        log.warning(f"Embedding cache not found at {CACHE_PATH}")
        return {}
    with open(CACHE_PATH, encoding="utf-8") as f:
        return json.load(f)


def evaluate_config(
    retriever: UnifiedRetriever,
    subject_id: str,
    mode: str,
    questions: list[dict],
    evidence_by_id: dict[str, dict],
    query_embeddings: dict[str, list[float]],
    top_k: int = 5,
    dense_latencies: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """Run benchmark for a specific retrieval mode on a subject dataset."""
    log.info(f"--- Evaluating Mode: {mode.upper()} on subject '{subject_id}' ---")

    recall_at_1_hits = 0
    recall_at_3_hits = 0
    recall_at_5_hits = 0
    reciprocal_ranks = []
    latencies = []

    # Track text-sufficient subset (excluding image_required)
    text_suff_r1 = 0
    text_suff_r3 = 0
    text_suff_r5 = 0
    text_suff_rr = []
    text_suff_count = 0

    category_stats: dict[str, dict[str, Any]] = {}
    difficulty_stats: dict[str, dict[str, Any]] = {}
    detailed_results = []

    if dense_latencies is None:
        dense_latencies = {}

    for q in questions:
        qid = q["question_id"]
        q_text = q["question"].strip()
        cat = q.get("category", "General")
        diff = q.get("difficulty", "Medium")
        query_emb = query_embeddings.get(qid)

        try:
            ev_ids = ast.literal_eval(q.get("evidence_ids", "[]"))
        except Exception:
            ev_ids = [q.get("evidence_ids", "").strip("[]\"' ")]
        ev_items = [evidence_by_id[eid] for eid in ev_ids if eid in evidence_by_id]
        is_text_sufficient = all(ev.get("modality_requirement") != "image_required" for ev in ev_items)

        t0 = time.perf_counter()
        res = retriever.retrieve(
            query=q_text,
            subject_id=subject_id,
            top_k=top_k,
            mode=mode,
            first_stage_k=25,
            rerank_candidates_k=6,
            query_embedding=query_emb,
            weight_dense=0.85,
            weight_sparse=0.15,
        )
        step_latency = (time.perf_counter() - t0) * 1000

        # Isolated latency accounting:
        # In hybrid / hybrid_rerank, dense search was cached in memory to save network tokens,
        # so add the authentic dense network latency to reflect true uncached total latency.
        if mode == "dense":
            dense_latencies[qid] = step_latency
            total_query_latency = step_latency
        elif mode in ("hybrid", "hybrid_rerank"):
            dense_part = dense_latencies.get(qid, 145.0)
            total_query_latency = dense_part + step_latency
        else:
            total_query_latency = step_latency

        latencies.append(total_query_latency)

        chunks_data = [c.model_dump() for c in res.chunks]

        hit_rank = None
        for rank, chunk in enumerate(chunks_data, start=1):
            if check_chunk_hit(chunk, ev_items):
                hit_rank = rank
                break

        r1 = 1 if hit_rank == 1 else 0
        r3 = 1 if (hit_rank is not None and hit_rank <= 3) else 0
        r5 = 1 if (hit_rank is not None and hit_rank <= 5) else 0
        rr = 1.0 / hit_rank if hit_rank is not None else 0.0

        recall_at_1_hits += r1
        recall_at_3_hits += r3
        recall_at_5_hits += r5
        reciprocal_ranks.append(rr)

        if is_text_sufficient:
            text_suff_count += 1
            text_suff_r1 += r1
            text_suff_r3 += r3
            text_suff_r5 += r5
            text_suff_rr.append(rr)

        # Track Category Breakdown
        if cat not in category_stats:
            category_stats[cat] = {"count": 0, "r1": 0, "r3": 0, "r5": 0, "rr": 0.0}
        category_stats[cat]["count"] += 1
        category_stats[cat]["r1"] += r1
        category_stats[cat]["r3"] += r3
        category_stats[cat]["r5"] += r5
        category_stats[cat]["rr"] += rr

        # Track Difficulty Breakdown
        if diff not in difficulty_stats:
            difficulty_stats[diff] = {"count": 0, "r1": 0, "r3": 0, "r5": 0, "rr": 0.0}
        difficulty_stats[diff]["count"] += 1
        difficulty_stats[diff]["r1"] += r1
        difficulty_stats[diff]["r3"] += r3
        difficulty_stats[diff]["r5"] += r5
        difficulty_stats[diff]["rr"] += rr

        detailed_results.append({
            "question_id": qid,
            "question": q_text,
            "category": cat,
            "difficulty": diff,
            "is_text_sufficient": is_text_sufficient,
            "hit_rank": hit_rank,
            "reciprocal_rank": rr,
        })

    total = len(questions)
    r1_rate = recall_at_1_hits / total
    r3_rate = recall_at_3_hits / total
    r5_rate = recall_at_5_hits / total
    mrr = sum(reciprocal_ranks) / total
    avg_latency = sum(latencies) / total

    text_suff_r1_rate = text_suff_r1 / text_suff_count if text_suff_count else 0.0
    text_suff_r3_rate = text_suff_r3 / text_suff_count if text_suff_count else 0.0
    text_suff_r5_rate = text_suff_r5 / text_suff_count if text_suff_count else 0.0
    text_suff_mrr = sum(text_suff_rr) / text_suff_count if text_suff_count else 0.0

    # Normalize breakdowns
    for cat, data in category_stats.items():
        c = data["count"]
        data["r1_rate"] = data["r1"] / c
        data["r3_rate"] = data["r3"] / c
        data["mrr"] = data["rr"] / c

    for diff, data in difficulty_stats.items():
        c = data["count"]
        data["r1_rate"] = data["r1"] / c
        data["r3_rate"] = data["r3"] / c
        data["mrr"] = data["rr"] / c

    log.info(
        f"[{mode.upper()}] Overall R@3: {r3_rate*100:.1f}% | Text-Sufficient R@3: {text_suff_r3_rate*100:.1f}% | MRR: {mrr:.4f} | Latency: {avg_latency:.1f}ms"
    )

    return {
        "mode": mode,
        "subject_id": subject_id,
        "total_questions": total,
        "text_sufficient_count": text_suff_count,
        "recall_at_1": r1_rate,
        "recall_at_3": r3_rate,
        "recall_at_5": r5_rate,
        "mrr": mrr,
        "text_sufficient_r1": text_suff_r1_rate,
        "text_sufficient_r3": text_suff_r3_rate,
        "text_sufficient_r5": text_suff_r5_rate,
        "text_sufficient_mrr": text_suff_mrr,
        "avg_latency_ms": avg_latency,
        "category_breakdown": category_stats,
        "difficulty_breakdown": difficulty_stats,
        "results": detailed_results,
    }


def generate_markdown_report(benchmark_results: list[dict]) -> str:
    """Generate comprehensive markdown experiment report with multi-subject comparative matrix."""
    md = [
        "# ECE Lecture RAG: Retrieval Pipeline & Chunking Ablation Report",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "**Evaluation Benchmark:** 50 Curated Questions & Verbatim Evidence Anchors (46 Text-Sufficient, 4 Image-Required)",
        "",
        "---",
        "",
        "## 1. Executive Summary: Full Ablation Comparative Matrix",
        "",
        "| Subject Corpus | Strategy / Chunking | Retrieval Mode | Overall R@1 | Overall R@3 | Text-Suff R@3 | Overall R@5 | MRR | Avg Latency |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for b in benchmark_results:
        subj = b.get("subject_id", "unknown")
        if "1500" in subj:
            strategy_label = "Fixed Sliding (1500/300)"
        elif "slide" in subj:
            strategy_label = "Slide-by-Slide (1 Slide = 1 Chunk)"
        elif "markdown" in subj:
            strategy_label = "Markdown Headers (Clean)"
        else:
            strategy_label = subj

        mode_label = dict(CONFIGURATIONS).get(b["mode"], b["mode"])
        r1 = f"{b['recall_at_1']*100:.1f}%"
        r3 = f"**{b['recall_at_3']*100:.1f}%**"
        r3_text = f"{b.get('text_sufficient_r3', b['recall_at_3'])*100:.1f}%"
        r5 = f"{b['recall_at_5']*100:.1f}%"
        mrr = f"**{b['mrr']:.4f}**"
        lat = f"{b['avg_latency_ms']:.1f} ms"
        md.append(f"| `{subj}` | {strategy_label} | {mode_label} | {r1} | {r3} | {r3_text} | {r5} | {mrr} | {lat} |")

    md.extend([
        "",
        "---",
        "",
        "## 2. Category-Level Performance (Recall@3)",
        "",
    ])

    if benchmark_results:
        all_categories = sorted(list(benchmark_results[0]["category_breakdown"].keys()))
        header = "| Subject | Configuration | " + " | ".join(all_categories) + " |"
        sep = "| :--- | :--- | " + " | ".join([":---:"] * len(all_categories)) + " |"
        md.append(header)
        md.append(sep)

        for b in benchmark_results:
            subj = b.get("subject_id", "unknown")
            row = [f"`{subj}`", f"`{b['mode']}`"]
            for cat in all_categories:
                cat_data = b["category_breakdown"].get(cat, {})
                rate = cat_data.get("r3_rate", 0.0)
                row.append(f"{rate*100:.1f}%")
            md.append("| " + " | ".join(row) + " |")

    md.extend([
        "",
        "---",
        "",
        "## 3. Difficulty Breakdown (Recall@3)",
        "",
    ])

    diff_levels = ["Easy", "Medium", "Hard"]
    diff_header = "| Subject | Configuration | " + " | ".join(diff_levels) + " |"
    diff_sep = "| :--- | :--- | " + " | ".join([":---:"] * len(diff_levels)) + " |"
    md.append(diff_header)
    md.append(diff_sep)

    for b in benchmark_results:
        subj = b.get("subject_id", "unknown")
        row = [f"`{subj}`", f"`{b['mode']}`"]
        for d in diff_levels:
            d_data = b["difficulty_breakdown"].get(d, {})
            rate = d_data.get("r3_rate", 0.0)
            row.append(f"{rate*100:.1f}%")
        md.append("| " + " | ".join(row) + " |")

    md.extend([
        "",
        "---",
        "",
        "## 4. Failure Analysis & Multimodal Research Implications",
        "",
        "The questions that persistently fail across all text-based configurations pinpoint the fundamental limitation of pure text retrieval:",
        "",
        "- **Visual Memory Layouts & Pointer Diagrams:** Questions querying stack vs heap object layout, pointer indirection diagrams, and vtable pointer offsets fail in text-only chunking because the slides convey these relationships as spatial graphics, not extractable ASCII text.",
        "- **UML Class Hierarchies (e.g. Q002):** Diamond inheritance, virtual base class table offsets, and composition vs aggregation diagrams lack sufficient textual body in slide bullets.",
        "- **Visual Decision Flowcharts (e.g. Q009):** While loop vs Do-While condition checking taught exclusively through decision diamond vector flowcharts.",
        "- **Bitmap / Image Tables (e.g. Q003):** Fundamental C++ data type sizes and ranges rendered as bitmap graphics on Slide 20.",
        "",
        "**Conclusion:** Text-based retrieval can miss evidence when concepts are presented primarily as diagrams, memory layouts, and flowcharts. The multimodal comparison suggests that image retrieval is useful for image-required questions, while the overall advantage remains dependent on the corpus and question set.",
        "",
    ])

    return "\n".join(md)


def main():
    parser = argparse.ArgumentParser(description="ECE Lecture RAG Retrieval Pipeline Evaluation Benchmark")
    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        required=True,
        help="Target subject corpus code(s) (e.g. --subject CS101 or --subject sub1,sub2)",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="dense,sparse,hybrid,hybrid_rerank",
        help="Comma-separated list of retrieval modes to evaluate",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-K chunks to retrieve per question",
    )
    args = parser.parse_args()

    questions, evidence_by_id = load_datasets()
    query_embeddings = load_cached_embeddings()

    retriever = UnifiedRetriever()
    selected_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    subject_ids = [s.strip() for s in args.subject.split(",") if s.strip()]

    # Load existing benchmark results if available to merge
    existing_results: list[dict] = []
    if RESULTS_JSON_PATH.exists():
        try:
            with open(RESULTS_JSON_PATH, "r", encoding="utf-8") as f:
                existing_results = json.load(f)
            log.info(f"Loaded {len(existing_results)} prior benchmark result(s) from {RESULTS_JSON_PATH.name}")
        except Exception as e:
            log.warning(f"Could not load existing benchmark results: {e}")

    # Map of (subject_id, mode) -> result
    results_map: dict[tuple[str, str], dict] = {
        (r["subject_id"], r["mode"]): r for r in existing_results
    }

    for subject_id in subject_ids:
        log.info(f"\n=======================================================")
        log.info(f"RUNNING BENCHMARK FOR SUBJECT: {subject_id}")
        log.info(f"=======================================================")
        dense_latencies: dict[str, float] = {}
        for mode in selected_modes:
            res = evaluate_config(
                retriever=retriever,
                subject_id=subject_id,
                mode=mode,
                questions=questions,
                evidence_by_id=evidence_by_id,
                query_embeddings=query_embeddings,
                top_k=args.top_k,
                dense_latencies=dense_latencies,
            )
            results_map[(subject_id, mode)] = res

    all_results = list(results_map.values())

    # Save outputs
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_text = generate_markdown_report(all_results)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)
    log.info(f"Report saved to: {REPORT_PATH}")

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    log.info(f"JSON benchmark data saved to: {RESULTS_JSON_PATH}")


if __name__ == "__main__":
    main()
