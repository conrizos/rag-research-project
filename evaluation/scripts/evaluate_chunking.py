"""
ECE Lecture RAG — Chunking Strategy Evaluation Benchmark
=========================================================
Evaluates retrieval performance across 4 chunking strategies:
  - oop_500_100  (chunk_size=500,  overlap=100)
  - oop_1000_200 (chunk_size=1000, overlap=200 - Baseline)
  - oop_1500_300 (chunk_size=1500, overlap=300)
  - oop_2000_400 (chunk_size=2000, overlap=400)

Metrics:
  - Recall@1, Recall@3, Recall@5 (Hit Rate @ k)
  - Mean Reciprocal Rank (MRR)
  - Mean Cosine Similarity of top retrieved chunk
  - Category and Difficulty breakdowns
"""

import ast
import csv
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# Fix Windows console utf-8 encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from supabase import create_client, Client

from retrieval.embedder import QueryEmbedder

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
REPORT_PATH = Path("docs/experiments/chunking_experiment_report.md")
RESULTS_JSON_PATH = Path("evaluation/results/chunking_benchmark_results.json")

STRATEGIES = [
    ("oop_500_100", "500 chars / 100 overlap (Sub-slide)"),
    ("oop_1000_200", "1000 chars / 200 overlap (1-Slide Baseline)"),
    ("oop_1500_300", "1500 chars / 300 overlap (Continuous cross-page)"),
    ("oop_2000_400", "2000 chars / 400 overlap (Continuous cross-page)"),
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
    # Normalize lecture numbers: 'lecture 1 - ...' -> 'l01', 'lecture 10' -> 'l10'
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
      2. Page is within +-1 of evidence page (or within chunk's page span), OR
      3. Whitespace-insensitive code/text snippet overlap matches key phrases.
    """
    chunk_doc = normalize_filename(chunk.get("document", ""))
    raw_page = chunk.get("page")
    chunk_text = chunk.get("content", "").lower()
    chunk_no_space = re.sub(r"\s+", "", chunk_text)

    # Parse chunk page(s)
    chunk_pages = []
    if raw_page is not None:
        if isinstance(raw_page, int):
            chunk_pages = [raw_page]
        elif isinstance(raw_page, str):
            # Check for range format like "12-14"
            m_range = re.match(r"^(\d+)\s*-\s*(\d+)$", raw_page.strip())
            if m_range:
                start_p, end_p = int(m_range.group(1)), int(m_range.group(2))
                chunk_pages = list(range(start_p, end_p + 1))
            else:
                try:
                    chunk_pages = [int(raw_page)]
                except ValueError:
                    pass

    for ev in evidence_items:
        ev_doc = normalize_filename(ev.get("pdf_filename", ""))
        
        # Document match check
        doc_matches = (chunk_doc == ev_doc) or (chunk_doc in ev_doc) or (ev_doc in chunk_doc)
        if not doc_matches:
            continue

        # Page match check with +-1 tolerance
        try:
            ev_page = int(ev.get("pdf_page", -999))
            if chunk_pages:
                if any(abs(cp - ev_page) <= 1 for cp in chunk_pages):
                    return True
        except (ValueError, TypeError):
            pass

        # Text snippet overlap check (both token-based and whitespace-collapsed)
        ev_content = ev.get("content", "").lower()
        ev_no_space = re.sub(r"\s+", "", ev_content)

        # 1. Whitespace-insensitive substring match
        if len(ev_no_space) >= 15 and ev_no_space in chunk_no_space:
            return True

        # 2. Key terms overlap check (words >= 4 chars)
        terms = [w for w in re.split(r"\W+", ev_content) if len(w) >= 4]
        if terms:
            matched_terms = [t for t in terms if t in chunk_text or t in chunk_no_space]
            if len(matched_terms) / len(terms) >= 0.35:
                return True

    return False


def get_cached_embeddings(questions: list[dict], embedder: QueryEmbedder) -> dict[str, list[float]]:
    """Load or generate cached query embeddings."""
    cache: dict[str, list[float]] = {}
    if CACHE_PATH.exists():
        try:
            with open(CACHE_PATH, encoding="utf-8") as f:
                cache = json.load(f)
            log.info(f"Loaded {len(cache)} cached query embeddings from {CACHE_PATH}")
        except Exception as e:
            log.warning(f"Could not load cache: {e}")

    updated = False
    for i, q in enumerate(questions, 1):
        qid = q["question_id"]
        query_text = q["question"].strip()
        if qid not in cache:
            log.info(f"[{i}/{len(questions)}] Embedding query {qid}: {query_text[:50]}...")
            emb = embedder.embed(query_text)
            cache[qid] = emb
            updated = True
            time.sleep(0.5)

    if updated:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        log.info(f"Saved {len(cache)} query embeddings to {CACHE_PATH}")

    return cache


def evaluate_strategy(
    supabase: Client,
    strategy_id: str,
    questions: list[dict],
    evidence_by_id: dict[str, dict],
    query_embeddings: dict[str, list[float]],
    top_k: int = 5,
) -> dict[str, Any]:
    """Run full benchmark for a single chunking strategy."""
    log.info(f"\n========================================================")
    log.info(f"Evaluating Strategy: {strategy_id}")
    log.info(f"========================================================")

    total_questions = len(questions)
    recall_at_1_hits = 0
    recall_at_3_hits = 0
    recall_at_5_hits = 0
    reciprocal_ranks = []
    similarities_top1 = []
    similarities_top3 = []

    # Pre-fetch all chunk metadata (document, page) for this strategy to enrich RPC results
    meta_res = supabase.table("ece_documents").select("id, document, page").eq("subject_id", strategy_id).limit(2000).execute()
    id_to_meta = {r["id"]: r for r in (meta_res.data or [])}
    log.info(f"Loaded metadata for {len(id_to_meta)} chunks in {strategy_id}")

    category_stats: dict[str, dict[str, Any]] = {}
    difficulty_stats: dict[str, dict[str, Any]] = {}
    query_results = []

    for q in questions:
        qid = q["question_id"]
        cat = q.get("category", "General")
        diff = q.get("difficulty", "Medium")
        query_emb = query_embeddings[qid]

        # Parse ground-truth evidence IDs
        try:
            ev_ids = ast.literal_eval(q.get("evidence_ids", "[]"))
        except Exception:
            ev_ids = [q.get("evidence_ids", "").strip("[]\"' ")]
        ev_items = [evidence_by_id[eid] for eid in ev_ids if eid in evidence_by_id]

        # Call Supabase RPC match_documents
        rpc_params = {
            "query_embedding": query_emb,
            "match_count": top_k,
            "match_threshold": 0.0,
            "filter_subject_id": strategy_id,
        }
        res = supabase.rpc("match_documents", rpc_params).execute()
        chunks = res.data or []

        # Enrich chunk with document name and page number
        for c in chunks:
            m = id_to_meta.get(c["id"], {})
            c["document"] = m.get("document")
            c["page"] = m.get("page")

        hit_rank = None
        for rank, chunk in enumerate(chunks, 1):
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

        top1_sim = chunks[0]["similarity"] if chunks else 0.0
        top3_sim = sum(c["similarity"] for c in chunks[:3]) / min(len(chunks), 3) if chunks else 0.0
        similarities_top1.append(top1_sim)
        similarities_top3.append(top3_sim)

        # Track Category Breakdown
        if cat not in category_stats:
            category_stats[cat] = {"count": 0, "r1": 0, "r3": 0, "rr": 0.0}
        category_stats[cat]["count"] += 1
        category_stats[cat]["r1"] += r1
        category_stats[cat]["r3"] += r3
        category_stats[cat]["rr"] += rr

        # Track Difficulty Breakdown
        if diff not in difficulty_stats:
            difficulty_stats[diff] = {"count": 0, "r1": 0, "r3": 0, "rr": 0.0}
        difficulty_stats[diff]["count"] += 1
        difficulty_stats[diff]["r1"] += r1
        difficulty_stats[diff]["r3"] += r3
        difficulty_stats[diff]["rr"] += rr

        query_results.append({
            "question_id": qid,
            "question": q["question"],
            "category": cat,
            "difficulty": diff,
            "hit_rank": hit_rank,
            "recall@1": r1,
            "recall@3": r3,
            "recall@5": r5,
            "reciprocal_rank": rr,
            "top1_similarity": round(top1_sim, 4),
            "retrieved_chunks": [
                {
                    "rank": idx + 1,
                    "document": c.get("document"),
                    "page": c.get("page"),
                    "similarity": round(c.get("similarity", 0), 4),
                    "snippet": c.get("content", "")[:120].replace("\n", " ") + "...",
                }
                for idx, c in enumerate(chunks[:3])
            ],
        })

    m_r1 = recall_at_1_hits / total_questions
    m_r3 = recall_at_3_hits / total_questions
    m_r5 = recall_at_5_hits / total_questions
    m_mrr = sum(reciprocal_ranks) / total_questions
    avg_top1_sim = sum(similarities_top1) / total_questions
    avg_top3_sim = sum(similarities_top3) / total_questions

    log.info(f"Results for {strategy_id}:")
    log.info(f"  Recall@1: {m_r1:.1%} ({recall_at_1_hits}/{total_questions})")
    log.info(f"  Recall@3: {m_r3:.1%} ({recall_at_3_hits}/{total_questions})")
    log.info(f"  Recall@5: {m_r5:.1%} ({recall_at_5_hits}/{total_questions})")
    log.info(f"  MRR:      {m_mrr:.4f}")
    log.info(f"  Avg Sim:  {avg_top1_sim:.4f} (top1) | {avg_top3_sim:.4f} (top3)")

    return {
        "strategy_id": strategy_id,
        "total_questions": total_questions,
        "recall@1": round(m_r1, 4),
        "recall@3": round(m_r3, 4),
        "recall@5": round(m_r5, 4),
        "mrr": round(m_mrr, 4),
        "avg_top1_similarity": round(avg_top1_sim, 4),
        "avg_top3_similarity": round(avg_top3_sim, 4),
        "category_breakdown": {
            k: {
                "count": v["count"],
                "recall@3": round(v["r3"] / v["count"], 4),
                "mrr": round(v["rr"] / v["count"], 4),
            }
            for k, v in category_stats.items()
        },
        "difficulty_breakdown": {
            k: {
                "count": v["count"],
                "recall@3": round(v["r3"] / v["count"], 4),
                "mrr": round(v["rr"] / v["count"], 4),
            }
            for k, v in difficulty_stats.items()
        },
        "query_details": query_results,
    }


def generate_markdown_report(results: list[dict[str, Any]]) -> str:
    """Produce comprehensive markdown report comparing all strategies."""
    # Find winning strategy by Recall@3 and MRR
    best_strategy = max(results, key=lambda x: (x["recall@3"], x["mrr"]))

    lines = [
        "# ECE Lecture RAG: Chunking Strategy Benchmark Report",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Embedding Model:** Google Gemini (`gemini-embedding-2`, 1536-dimensional)",
        f"**Evaluation Dataset:** 50 Curated Questions & Verbatim Evidence Anchors",
        "",
        "---",
        "",
        "## 1. Executive Summary & Recommendation",
        "",
        f"> [!IMPORTANT]",
        f"> **Winning Strategy: `{best_strategy['strategy_id']}`**  ",
        f"> - **Recall@3:** {best_strategy['recall@3']:.1%} (Questions where relevant chunk appears in top-3)  ",
        f"> - **MRR:** {best_strategy['mrr']:.4f}  ",
        f"> - **Recall@1:** {best_strategy['recall@1']:.1%} (Direct top-1 hit rate)  ",
        f"> - **Top-1 Cosine Similarity:** {best_strategy['avg_top1_similarity']:.4f}",
        "",
        "---",
        "",
        "## 2. Comparative Performance Matrix",
        "",
        "| Chunking Strategy | Chunk Size / Overlap | Recall@1 | Recall@3 | Recall@5 | MRR | Avg Sim (Top 1) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in results:
        desc = next((d for sid, d in STRATEGIES if sid == r["strategy_id"]), r["strategy_id"])
        is_best = " ⭐" if r["strategy_id"] == best_strategy["strategy_id"] else ""
        lines.append(
            f"| `{r['strategy_id']}`{is_best} | {desc} | {r['recall@1']:.1%} | **{r['recall@3']:.1%}** | {r['recall@5']:.1%} | **{r['mrr']:.4f}** | {r['avg_top1_similarity']:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Breakdown by Question Category (Recall@3)",
        "",
    ])

    # Categories
    categories = sorted(list(results[0]["category_breakdown"].keys()))
    header = "| Strategy | " + " | ".join(categories) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(categories)) + " |"
    lines.append(header)
    lines.append(sep)

    for r in results:
        row = [f"`{r['strategy_id']}`"]
        for cat in categories:
            val = r["category_breakdown"].get(cat, {}).get("recall@3", 0.0)
            row.append(f"{val:.1%}")
        lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Breakdown by Difficulty (Recall@3)",
        "",
    ])

    difficulties = ["Easy", "Medium", "Hard"]
    header = "| Strategy | " + " | ".join(difficulties) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(difficulties)) + " |"
    lines.append(header)
    lines.append(sep)

    for r in results:
        row = [f"`{r['strategy_id']}`"]
        for diff in difficulties:
            val = r["difficulty_breakdown"].get(diff, {}).get("recall@3", 0.0)
            row.append(f"{val:.1%}")
        lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "---",
        "",
        "## 5. Architectural Recommendations for RAG Baseline",
        "",
        "1. **Context Window vs Retrieval Granularity:**",
        "   - Larger chunks (1500-2000 chars) preserve full code blocks and complex inheritance explanations without truncation.",
        "   - Smaller chunks (500 chars) yield higher pinpoint similarity for definitions but suffer from severed syntax and missing context.",
        "2. **Optimal Baseline Configuration:**",
        f"   - Adopt **`{best_strategy['strategy_id']}`** as the default RAG knowledge store for text-based retrieval before proceeding to multimodal experiments.",
        "",
    ])

    return "\n".join(lines)


def main():
    log.info("Starting Chunking Strategy Evaluation Benchmark...")
    questions, evidence_by_id = load_datasets()
    log.info(f"Loaded {len(questions)} evaluation questions and {len(evidence_by_id)} evidence items.")

    embedder = QueryEmbedder(provider="gemini")
    query_embeddings = get_cached_embeddings(questions, embedder)

    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

    all_results = []
    for strategy_id, desc in STRATEGIES:
        res = evaluate_strategy(
            supabase=supabase,
            strategy_id=strategy_id,
            questions=questions,
            evidence_by_id=evidence_by_id,
            query_embeddings=query_embeddings,
            top_k=5,
        )
        all_results.append(res)

    # Save JSON results
    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    log.info(f"\nSaved raw JSON benchmark results to {RESULTS_JSON_PATH}")

    # Generate and save Markdown Report
    report_content = generate_markdown_report(all_results)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_content)
    log.info(f"Generated comprehensive report at {REPORT_PATH}")
    print("\n" + report_content)


if __name__ == "__main__":
    main()
