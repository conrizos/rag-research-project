"""
ECE Lecture RAG — Controlled Evaluation: Text-Only vs Image-Only vs Hybrid (RRF) RAG
=====================================================================================
Evaluates 120 questions across 4 ECE subjects (OOP, Digital Design, Electronics, EMF1)
under identical query embeddings, top-k cutoffs (1, 3, 5, 10), and slide-level evidence.

Outputs:
  - evaluation/results/comparison_results.json
  - evaluation/results/MULTIMODAL_COMPARISON_REPORT.md
  - evaluation/results/hit_rate_comparison.png
  - evaluation/results/modality_improvement.png
"""

import ast
import csv
import json
import logging
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
import numpy as np
from dotenv import load_dotenv

from evaluation.answer_evaluator import ResponseEvaluator
from evaluation.evaluate_pipeline import check_chunk_hit
from generation.generator import GeminiAnswerGenerator
from generation.models import GenerationConfig
from retrieval.embedder import QueryEmbedder
from retrieval.models import RetrievedChunk
from retrieval.search import UnifiedRetriever

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

QUESTIONS_PATH = Path("evaluation/benchmarks/multicourse_questions.csv")
EVIDENCE_PATH = Path("evaluation/benchmarks/multicourse_evidence_catalog.csv")
QUERY_CACHE_PATH = Path("evaluation/benchmarks/multicourse_query_embeddings_cache.json")
OUT_DIR = Path("evaluation/results")

COURSE_SUBJECTS = {
    "oop": ("oop_slide_level", "oop_multimodal"),
    "digital_design": ("dd_slide_level", "dd_multimodal"),
    "electronics": ("electronics_slide_level", "electronics_multimodal"),
    "emf1": ("emf1_slide_level", "emf1_multimodal"),
}

K_VALUES = [1, 3, 5, 10]


def load_multicourse_dataset() -> Tuple[List[dict], Dict[str, dict]]:
    with open(QUESTIONS_PATH, encoding="utf-8-sig") as f:
        questions = list(csv.DictReader(f))
    with open(EVIDENCE_PATH, encoding="utf-8-sig") as f:
        evidence = {r["evidence_id"].strip(): r for r in csv.DictReader(f)}
    return questions, evidence


def get_or_compute_query_embeddings(
    questions: List[dict], embedder: QueryEmbedder
) -> Dict[str, List[float]]:
    cache: Dict[str, List[float]] = {}
    if QUERY_CACHE_PATH.exists():
        with open(QUERY_CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)

    updated = False
    for q in questions:
        qid = q["question_id"]
        if qid not in cache:
            cache[qid] = embedder.embed(q["question"].strip())
            updated = True
            time.sleep(0.15)

    if updated:
        QUERY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(QUERY_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        log.info(f"Saved {len(cache)} query embeddings to {QUERY_CACHE_PATH}")
    return cache


def rrf_fuse_slides(
    text_chunks: List[RetrievedChunk],
    image_chunks: List[RetrievedChunk],
    k_rrf: int = 60,
    top_k: int = 10,
) -> List[RetrievedChunk]:
    """
    Combine Text-only and Image-only ranked lists using Reciprocal Rank Fusion (RRF)
    keyed by (document, page) so identical slides reinforce each other.
    """
    scores: Dict[Tuple[str, str], float] = defaultdict(float)
    best_chunk: Dict[Tuple[str, str], RetrievedChunk] = {}

    for rank, ch in enumerate(text_chunks, start=1):
        key = (ch.document, str(ch.page))
        scores[key] += 1.0 / (k_rrf + rank)
        if key not in best_chunk:
            best_chunk[key] = ch

    for rank, ch in enumerate(image_chunks, start=1):
        key = (ch.document, str(ch.page))
        scores[key] += 1.0 / (k_rrf + rank)
        if key not in best_chunk:
            best_chunk[key] = ch

    ranked_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
    fused: List[RetrievedChunk] = []
    for idx, key in enumerate(ranked_keys, start=1):
        ch = best_chunk[key].model_copy()
        ch.rank = idx
        ch.rrf_score = round(scores[key], 6)
        fused.append(ch)
    return fused


def mcnemar_test(hits_a: List[int], hits_b: List[int]) -> Dict[str, Any]:
    """Paired McNemar's test (with continuity correction) between two binary hit lists."""
    n01 = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 1)  # A miss, B hit
    n10 = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 0)  # A hit, B miss
    n_disc = n01 + n10
    if n_disc == 0:
        return {"n01_b_wins": 0, "n10_a_wins": 0, "chi2": 0.0, "p_value": 1.0}
    chi2 = ((abs(n01 - n10) - 1) ** 2) / n_disc if abs(n01 - n10) >= 1 else 0.0
    # 1-df chi-square survival function via erfc
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "n01_b_wins": n01,
        "n10_a_wins": n10,
        "chi2": round(chi2, 4),
        "p_value": round(p_val, 6),
    }


def compute_metrics(records: List[dict]) -> Dict[str, Any]:
    n = len(records) or 1
    metrics: Dict[str, Any] = {"count": len(records)}
    for k in K_VALUES:
        hits = sum(1 for r in records if r["hit_rank"] is not None and r["hit_rank"] <= k)
        metrics[f"hit_rate_{k}"] = round(hits / n, 4)
        metrics[f"recall_{k}"] = round(hits / n, 4)
    mrr = sum((1.0 / r["hit_rank"]) if r["hit_rank"] is not None else 0.0 for r in records) / n
    metrics["mrr"] = round(mrr, 4)
    metrics["avg_latency_ms"] = round(sum(r["latency_ms"] for r in records) / n, 2)
    latencies = sorted(r["latency_ms"] for r in records)
    metrics["p95_latency_ms"] = round(latencies[int(0.95 * (len(latencies) - 1))], 2) if latencies else 0.0
    return metrics


def run_retrieval_evaluation(
    questions: List[dict],
    evidence_by_id: Dict[str, dict],
    query_embeddings: Dict[str, List[float]],
    retriever: UnifiedRetriever,
) -> Dict[str, List[dict]]:
    """Run Text-only, Image-only, and Hybrid (RRF) across all 120 questions."""
    results: Dict[str, List[dict]] = {"text_only": [], "image_only": [], "hybrid": []}

    for idx, q in enumerate(questions, start=1):
        qid = q["question_id"]
        course_id = q["course_id"]
        text_subj, img_subj = COURSE_SUBJECTS[course_id]
        q_text = q["question"].strip()
        q_emb = query_embeddings[qid]

        ev_ids = ast.literal_eval(q["evidence_ids"])
        ev_items = [evidence_by_id[eid] for eid in ev_ids if eid in evidence_by_id]
        modality = ev_items[0]["modality_requirement"] if ev_items else "text_sufficient"
        ev_type = q.get("evidence_type", "text")

        # 1. Text-only
        t0 = time.perf_counter()
        res_txt = retriever.retrieve(
            query=q_text, subject_id=text_subj, top_k=25, mode="dense", query_embedding=q_emb
        )
        lat_txt = (time.perf_counter() - t0) * 1000.0

        # 2. Image-only
        t1 = time.perf_counter()
        res_img = retriever.retrieve(
            query=q_text, subject_id=img_subj, top_k=25, mode="dense", query_embedding=q_emb
        )
        lat_img = (time.perf_counter() - t1) * 1000.0

        # 3. Hybrid (RRF)
        t2 = time.perf_counter()
        fused_chunks = rrf_fuse_slides(res_txt.chunks, res_img.chunks, k_rrf=60, top_k=10)
        lat_hyb = lat_txt + lat_img + (time.perf_counter() - t2) * 1000.0

        for cond, chunks, lat in [
            ("text_only", res_txt.chunks[:10], lat_txt),
            ("image_only", res_img.chunks[:10], lat_img),
            ("hybrid", fused_chunks, lat_hyb),
        ]:
            hit_rank = None
            for rank, ch in enumerate(chunks, start=1):
                if check_chunk_hit(ch.model_dump(), ev_items):
                    hit_rank = rank
                    break
            results[cond].append({
                "question_id": qid,
                "course_id": course_id,
                "modality": modality,
                "evidence_type": ev_type,
                "hit_rank": hit_rank,
                "latency_ms": round(lat, 2),
                "top3_chunks": chunks[:3],
                "question": q_text,
                "ev_items": ev_items,
            })

        if idx % 20 == 0:
            log.info(f"Retrieval progress: {idx}/{len(questions)} questions evaluated")

    return results


def run_answer_quality_eval(
    questions: List[dict],
    retrieval_results: Dict[str, List[dict]],
    per_course: int = 6,
) -> Dict[str, Dict[str, float]]:
    """Run GeminiAnswerGenerator + ResponseEvaluator on a stratified sample (6 per course = 24 Qs)."""
    generator = GeminiAnswerGenerator(config=GenerationConfig(strict_grounding=True))
    evaluator = ResponseEvaluator()

    # Select 3 text_sufficient + 3 image_required per course
    sample_qids = set()
    for cid in COURSE_SUBJECTS:
        txt_cands = [r["question_id"] for r in retrieval_results["text_only"] if r["course_id"] == cid and r["modality"] == "text_sufficient"]
        img_cands = [r["question_id"] for r in retrieval_results["text_only"] if r["course_id"] == cid and r["modality"] == "image_required"]
        sample_qids.update(txt_cands[: per_course // 2])
        sample_qids.update(img_cands[: per_course // 2])

    log.info(f"Running answer-quality evaluation on {len(sample_qids)} stratified questions × 3 conditions...")
    quality_summary: Dict[str, Dict[str, float]] = {}

    for cond in ["text_only", "image_only", "hybrid"]:
        grounded, relevance, overall, cit_prec = [], [], [], []
        for rec in retrieval_results[cond]:
            if rec["question_id"] not in sample_qids:
                continue
            chunks = rec["top3_chunks"]
            gen = generator.generate(question=rec["question"], subject_id=rec["course_id"], chunks=chunks)
            ev = evaluator.evaluate(question=rec["question"], chunks=chunks, generated=gen)
            grounded.append(ev.groundedness_score)
            relevance.append(ev.relevance_score)
            overall.append(ev.overall_score)
            if gen.citations:
                cited_ids = {c.chunk_id for c in gen.citations}
                cited_dicts = [c.model_dump() for c in chunks if c.chunk_id in cited_ids]
                hits = sum(1 for ch in cited_dicts if check_chunk_hit(ch, rec["ev_items"]))
                cit_prec.append(hits / len(cited_dicts))
            time.sleep(8.5)

        n = len(grounded) or 1
        quality_summary[cond] = {
            "sample_size": len(grounded),
            "mean_groundedness": round(sum(grounded) / n, 4),
            "mean_relevance": round(sum(relevance) / n, 4),
            "mean_citation_precision": round(sum(cit_prec) / len(cit_prec), 4) if cit_prec else 0.0,
            "mean_overall_score": round(sum(overall) / n, 4),
        }
    return quality_summary


def generate_charts(overall: dict, by_modality: dict, by_course: dict) -> None:
    if not HAS_MATPLOTLIB:
        log.warning("matplotlib not installed — skipping chart generation.")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Hit Rate@1/3/5/10
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(K_VALUES))
    w = 0.25
    for idx, (cond, label, color) in enumerate([
        ("text_only", "Text-only", "#4C72B0"),
        ("image_only", "Image-only", "#DD8452"),
        ("hybrid", "Hybrid (RRF)", "#55A868"),
    ]):
        vals = [overall[cond][f"hit_rate_{k}"] * 100 for k in K_VALUES]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=label, color=color)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Hit Rate@{k}" for k in K_VALUES])
    ax.set_ylabel("Hit Rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Overall Retrieval Hit Rate@K: Text-only vs Image-only vs Hybrid (120 Qs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hit_rate_comparison.png", dpi=200)
    plt.close(fig)

    # 2. Modality & Subject Hit Rate@3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    mods = ["text_sufficient", "image_required"]
    xm = np.arange(len(mods))
    for idx, (cond, label, color) in enumerate([
        ("text_only", "Text-only", "#4C72B0"),
        ("image_only", "Image-only", "#DD8452"),
        ("hybrid", "Hybrid (RRF)", "#55A868"),
    ]):
        vals = [by_modality[mod][cond]["hit_rate_3"] * 100 for mod in mods]
        bars = ax1.bar(xm + (idx - 1) * w, vals, w, label=label, color=color)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(xm)
    ax1.set_xticklabels(["Text-Sufficient (n=68)", "Image-Required (n=52)"])
    ax1.set_ylabel("Hit Rate@3 (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Hit Rate@3 by Evidence Modality")
    ax1.legend()

    courses = list(COURSE_SUBJECTS.keys())
    xc = np.arange(len(courses))
    for idx, (cond, label, color) in enumerate([
        ("text_only", "Text-only", "#4C72B0"),
        ("image_only", "Image-only", "#DD8452"),
        ("hybrid", "Hybrid (RRF)", "#55A868"),
    ]):
        vals = [by_course[c][cond]["hit_rate_3"] * 100 for c in courses]
        ax2.bar(xc + (idx - 1) * w, vals, w, label=label, color=color)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(["OOP", "Digital Design", "Electronics", "EMF1"])
    ax2.set_ylabel("Hit Rate@3 (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Hit Rate@3 by ECE Subject")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "modality_improvement.png", dpi=200)
    plt.close(fig)


def render_markdown_report(payload: dict) -> str:
    ov = payload["overall"]
    bm = payload["by_modality"]
    bc = payload["by_course"]
    bt = payload["by_evidence_type"]
    sig = payload["statistical_significance"]
    aq = payload["answer_quality"]

    lines = [
        "# Controlled Evaluation: Text-Only vs Image-Only vs Hybrid (RRF) RAG",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')} | **Dataset:** 120 Questions across 4 ECE Subjects",
        "",
        "## 1. Overall Comparison",
        "",
        "| Condition | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | Avg Latency | P95 Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond, label in [("text_only", "Text-only"), ("image_only", "Image-only"), ("hybrid", "Hybrid (RRF)")]:
        m = ov[cond]
        lines.append(
            f"| {label} | {m['hit_rate_1']*100:.1f}% | {m['hit_rate_3']*100:.1f}% | "
            f"{m['hit_rate_5']*100:.1f}% | {m['hit_rate_10']*100:.1f}% | {m['mrr']:.4f} | "
            f"{m['avg_latency_ms']:.1f} ms | {m['p95_latency_ms']:.1f} ms |"
        )

    lines.extend([
        "",
        "## 2. Modality-Specific Results (Text-Sufficient vs Image-Required)",
        "",
        "| Modality | Condition | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | Δ Hit@3 vs Text (pp) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mod in ["text_sufficient", "image_required"]:
        base_r3 = bm[mod]["text_only"]["hit_rate_3"] * 100
        for cond, label in [("text_only", "Text-only"), ("image_only", "Image-only"), ("hybrid", "Hybrid (RRF)")]:
            m = bm[mod][cond]
            delta = (m["hit_rate_3"] * 100) - base_r3
            delta_str = "—" if cond == "text_only" else f"{delta:+.1f} pp"
            lines.append(
                f"| `{mod}` (n={m['count']}) | {label} | {m['hit_rate_1']*100:.1f}% | "
                f"{m['hit_rate_3']*100:.1f}% | {m['hit_rate_5']*100:.1f}% | {m['hit_rate_10']*100:.1f}% | "
                f"{m['mrr']:.4f} | {delta_str} |"
            )

    lines.extend([
        "",
        "## 3. Subject Breakdown (Hit Rate@3 & MRR)",
        "",
        "| Subject | Text-only R@3 | Image-only R@3 | Hybrid R@3 | Text MRR | Image MRR | Hybrid MRR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid in COURSE_SUBJECTS:
        t, i, h = bc[cid]["text_only"], bc[cid]["image_only"], bc[cid]["hybrid"]
        lines.append(
            f"| `{cid}` | {t['hit_rate_3']*100:.1f}% | {i['hit_rate_3']*100:.1f}% | {h['hit_rate_3']*100:.1f}% | "
            f"{t['mrr']:.4f} | {i['mrr']:.4f} | {h['mrr']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Visual & Evidence Category Breakdown (Hit Rate@3)",
        "",
        "| Evidence Type | n | Text-only R@3 | Image-only R@3 | Hybrid R@3 | Δ Image vs Text |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for etype, data in sorted(bt.items()):
        t, i, h = data["text_only"], data["image_only"], data["hybrid"]
        delta = (i["hit_rate_3"] - t["hit_rate_3"]) * 100
        lines.append(
            f"| `{etype}` | {t['count']} | {t['hit_rate_3']*100:.1f}% | {i['hit_rate_3']*100:.1f}% | "
            f"{h['hit_rate_3']*100:.1f}% | {delta:+.1f} pp |"
        )

    lines.extend([
        "",
        "## 5. Statistical Significance (McNemar's Test)",
        "",
        "| Comparison | Cutoff | B Wins (Miss→Hit) | A Wins (Hit→Miss) | χ² | p-value |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name, s in sig.items():
        lines.append(f"| {name} | {s['cutoff']} | {s['n01_b_wins']} | {s['n10_a_wins']} | {s['chi2']} | {s['p_value']} |")

    lines.extend([
        "",
        "## 6. Answer-Quality Comparison (Stratified Sample, n=24)",
        "",
        "| Condition | Groundedness | Relevance | Citation Precision | Overall Score |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for cond, label in [("text_only", "Text-only"), ("image_only", "Image-only"), ("hybrid", "Hybrid (RRF)")]:
        q = aq[cond]
        lines.append(
            f"| {label} | {q['mean_groundedness']*100:.1f}% | {q['mean_relevance']*100:.1f}% | "
            f"{q['mean_citation_precision']*100:.1f}% | {q['mean_overall_score']*100:.1f}% |"
        )

    return "\n".join(lines) + "\n"


def main():
    questions, evidence_by_id = load_multicourse_dataset()
    log.info(f"Loaded {len(questions)} questions and {len(evidence_by_id)} evidence items.")

    embedder = QueryEmbedder(provider="gemini")
    query_embeddings = get_or_compute_query_embeddings(questions, embedder)
    retriever = UnifiedRetriever(embedder=embedder)

    ret_results = run_retrieval_evaluation(questions, evidence_by_id, query_embeddings, retriever)

    overall = {c: compute_metrics(ret_results[c]) for c in ret_results}
    by_modality = {
        mod: {c: compute_metrics([r for r in ret_results[c] if r["modality"] == mod]) for c in ret_results}
        for mod in ["text_sufficient", "image_required"]
    }
    by_course = {
        cid: {c: compute_metrics([r for r in ret_results[c] if r["course_id"] == cid]) for c in ret_results}
        for cid in COURSE_SUBJECTS
    }
    ev_types = sorted({r["evidence_type"] for r in ret_results["text_only"]})
    by_evidence_type = {
        et: {c: compute_metrics([r for r in ret_results[c] if r["evidence_type"] == et]) for c in ret_results}
        for et in ev_types
    }

    sig = {}
    for k in [3, 5]:
        t_hits = [1 if (r["hit_rank"] is not None and r["hit_rank"] <= k) else 0 for r in ret_results["text_only"]]
        i_hits = [1 if (r["hit_rank"] is not None and r["hit_rank"] <= k) else 0 for r in ret_results["image_only"]]
        h_hits = [1 if (r["hit_rank"] is not None and r["hit_rank"] <= k) else 0 for r in ret_results["hybrid"]]
        sig[f"Image-only vs Text-only (@{k})"] = {"cutoff": f"@{k}", **mcnemar_test(t_hits, i_hits)}
        sig[f"Hybrid vs Text-only (@{k})"] = {"cutoff": f"@{k}", **mcnemar_test(t_hits, h_hits)}

    answer_quality = run_answer_quality_eval(questions, ret_results, per_course=4)

    generate_charts(overall, by_modality, by_course)

    # Strip non-serializable objects before saving JSON
    serializable_records = {
        c: [
            {k: v for k, v in r.items() if k not in ("top3_chunks", "ev_items")}
            for r in ret_results[c]
        ]
        for c in ret_results
    }
    payload = {
        "overall": overall,
        "by_modality": by_modality,
        "by_course": by_course,
        "by_evidence_type": by_evidence_type,
        "statistical_significance": sig,
        "answer_quality": answer_quality,
        "records": serializable_records,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "comparison_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    with open(OUT_DIR / "MULTIMODAL_COMPARISON_REPORT.md", "w", encoding="utf-8") as f:
        f.write(render_markdown_report(payload))

    log.info(f"Saved report, JSON, and charts to {OUT_DIR}")


if __name__ == "__main__":
    main()
