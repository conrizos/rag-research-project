"""
ECE Lecture RAG — End-to-End Text RAG Baseline Evaluation Benchmark
====================================================================
Evaluates the complete RAG pipeline (Retrieval + Grounded Generation +
Citations + Refusal + Answer Evaluation) across the 50 curated questions
without modifying the retrieval/chunking ablation scripts.

Outputs:
  - evaluation/results/rag_baseline/rag_benchmark_results.json
  - evaluation/results/rag_baseline/RAG_BASELINE_REPORT.md
"""

import argparse
import ast
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

from evaluation.answer_evaluator import ResponseEvaluator
from evaluation.evaluate_pipeline import (
    check_chunk_hit,
    load_cached_embeddings,
    load_datasets,
)
from generation.generator import GeminiAnswerGenerator
from generation.models import GenerationConfig
from retrieval.search import UnifiedRetriever

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

OUT_DIR = Path("evaluation/results/rag_baseline")
RESULTS_JSON = OUT_DIR / "rag_benchmark_results.json"
REPORT_MD = OUT_DIR / "RAG_BASELINE_REPORT.md"


def compute_citation_precision(cited_chunks: List[dict], ev_items: List[dict]) -> Optional[float]:
    """Fraction of cited chunks that match ground-truth evidence items."""
    if not cited_chunks:
        return None
    hits = sum(1 for ch in cited_chunks if check_chunk_hit(ch, ev_items))
    return round(hits / len(cited_chunks), 4)


def run_benchmark(
    subject_id: str,
    mode: str = "dense",
    top_k: int = 3,
    limit: Optional[int] = None,
    sleep_s: float = 0.5,
) -> Dict[str, Any]:
    """Execute end-to-end RAG evaluation over the 50-question curated dataset."""
    questions, evidence_by_id = load_datasets()
    if limit is not None and limit > 0:
        questions = questions[:limit]

    query_embeddings = load_cached_embeddings()
    retriever = UnifiedRetriever()
    generator = GeminiAnswerGenerator(config=GenerationConfig(strict_grounding=True))
    evaluator = ResponseEvaluator()

    records: List[Dict[str, Any]] = []
    retrieval_hits = 0
    text_suff_total = 0
    text_suff_hits = 0
    image_req_total = 0
    image_req_refused = 0
    appropriate_refusals = 0

    grounded_scores: List[float] = []
    relevance_scores: List[float] = []
    citation_validities: List[float] = []
    citation_precisions: List[float] = []
    overall_scores: List[float] = []
    total_latencies: List[float] = []

    for idx, q in enumerate(questions, start=1):
        qid = q["question_id"]
        q_text = q["question"].strip()
        try:
            ev_ids = ast.literal_eval(q.get("evidence_ids", "[]"))
        except Exception:
            ev_ids = [q.get("evidence_ids", "").strip("[]\"' ")]
        ev_items = [evidence_by_id[eid] for eid in ev_ids if eid in evidence_by_id]
        is_text_sufficient = all(ev.get("modality_requirement") != "image_required" for ev in ev_items)

        t_start = time.perf_counter()
        ret_res = retriever.retrieve(
            query=q_text,
            subject_id=subject_id,
            top_k=top_k,
            mode=mode,
            query_embedding=query_embeddings.get(qid),
        )
        gen_res = generator.generate(
            question=q_text,
            subject_id=subject_id,
            chunks=ret_res.chunks,
        )
        eval_res = evaluator.evaluate(
            question=q_text,
            chunks=ret_res.chunks,
            generated=gen_res,
        )
        e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        chunks_dump = [c.model_dump() for c in ret_res.chunks]
        ret_hit = any(check_chunk_hit(ch, ev_items) for ch in chunks_dump)
        if ret_hit:
            retrieval_hits += 1

        if is_text_sufficient:
            text_suff_total += 1
            if ret_hit:
                text_suff_hits += 1
        else:
            image_req_total += 1
            if gen_res.refused:
                image_req_refused += 1

        if eval_res.refusal_appropriate:
            appropriate_refusals += 1

        cited_chunk_ids = {c.chunk_id for c in gen_res.citations}
        cited_chunk_dicts = [ch for ch in chunks_dump if ch["chunk_id"] in cited_chunk_ids]
        cit_prec = compute_citation_precision(cited_chunk_dicts, ev_items)
        if cit_prec is not None:
            citation_precisions.append(cit_prec)
        eval_res.citation_precision_vs_ground_truth = cit_prec

        grounded_scores.append(eval_res.groundedness_score)
        relevance_scores.append(eval_res.relevance_score)
        citation_validities.append(eval_res.citation_validity)
        overall_scores.append(eval_res.overall_score)
        total_latencies.append(e2e_ms)

        log.info(
            f"[{idx}/{len(questions)}] {qid} | ret_hit={ret_hit} | refused={gen_res.refused} | "
            f"verdict={eval_res.verdict} | grounded={eval_res.groundedness_score:.2f} | {e2e_ms:.0f}ms"
        )

        records.append({
            "question_id": qid,
            "question": q_text,
            "category": q.get("category", "General"),
            "difficulty": q.get("difficulty", "Medium"),
            "is_text_sufficient": is_text_sufficient,
            "retrieval_hit": ret_hit,
            "retrieval_latency_ms": ret_res.execution_time_ms,
            "generation": gen_res.model_dump(),
            "evaluation": eval_res.model_dump(),
            "end_to_end_latency_ms": e2e_ms,
        })

        if sleep_s > 0 and idx < len(questions):
            time.sleep(sleep_s)

    n = len(records) or 1
    summary = {
        "subject_id": subject_id,
        "mode": mode,
        "top_k": top_k,
        "generator_model": generator.config.model,
        "judge_model": evaluator.model,
        "total_questions": len(records),
        "retrieval_recall_at_k": round(retrieval_hits / n, 4),
        "text_sufficient_recall_at_k": round(text_suff_hits / text_suff_total, 4) if text_suff_total else 0.0,
        "mean_groundedness": round(sum(grounded_scores) / n, 4),
        "mean_relevance": round(sum(relevance_scores) / n, 4),
        "mean_citation_validity": round(sum(citation_validities) / n, 4),
        "mean_citation_precision_gt": round(sum(citation_precisions) / len(citation_precisions), 4) if citation_precisions else 0.0,
        "refusal_appropriateness_rate": round(appropriate_refusals / n, 4),
        "image_required_refusal_rate": round(image_req_refused / image_req_total, 4) if image_req_total else 0.0,
        "mean_overall_score": round(sum(overall_scores) / n, 4),
        "avg_e2e_latency_ms": round(sum(total_latencies) / n, 2),
    }

    return {"summary": summary, "records": records}


def render_report(payload: Dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        "# ECE Lecture RAG — End-to-End Text RAG Baseline Report",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Subject Corpus:** `{s['subject_id']}` | **Mode:** `{s['mode']}` | **Top-K:** `{s['top_k']}`",
        f"**Generator:** `{s['generator_model']}` | **Evaluator Judge:** `{s['judge_model']}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :---: |",
        f"| Questions Evaluated | {s['total_questions']} |",
        f"| Retrieval Recall@{s['top_k']} (Overall) | {s['retrieval_recall_at_k']*100:.1f}% |",
        f"| Retrieval Recall@{s['top_k']} (Text-Sufficient) | {s['text_sufficient_recall_at_k']*100:.1f}% |",
        f"| Mean Groundedness / Faithfulness | {s['mean_groundedness']*100:.1f}% |",
        f"| Mean Answer Relevance | {s['mean_relevance']*100:.1f}% |",
        f"| Citation Structural Validity | {s['mean_citation_validity']*100:.1f}% |",
        f"| Citation Precision vs Ground Truth | {s['mean_citation_precision_gt']*100:.1f}% |",
        f"| Refusal Appropriateness Rate | {s['refusal_appropriateness_rate']*100:.1f}% |",
        f"| Visual-Slide Refusal Rate (`image_required`) | {s['image_required_refusal_rate']*100:.1f}% |",
        f"| Mean Overall Composite Score | {s['mean_overall_score']*100:.1f}% |",
        f"| Avg End-to-End Latency | {s['avg_e2e_latency_ms']:.1f} ms |",
        "",
        "## Sample Per-Question Verdicts",
        "",
        "| ID | Category | Text-Suff | Ret Hit | Refused | Verdict | Grounded | Citations |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in payload["records"]:
        ev = r["evaluation"]
        gen = r["generation"]
        lines.append(
            f"| {r['question_id']} | {r['category']} | {r['is_text_sufficient']} | "
            f"{r['retrieval_hit']} | {gen['refused']} | {ev['verdict']} | "
            f"{ev['groundedness_score']:.2f} | {len(gen['citations'])} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Evaluate End-to-End Text RAG Baseline")
    parser.add_argument("--subject", "-s", type=str, required=True, help="Mandatory subject_id (e.g. oop_slide_level)")
    parser.add_argument("--mode", "-m", type=str, default="dense", choices=["dense", "sparse", "hybrid", "hybrid_rerank"])
    parser.add_argument("--top-k", "-k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of questions")
    parser.add_argument("--sleep", type=float, default=0.5, help="Delay between questions in seconds")
    args = parser.parse_args()

    payload = run_benchmark(
        subject_id=args.subject,
        mode=args.mode,
        top_k=args.top_k,
        limit=args.limit,
        sleep_s=args.sleep,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write(render_report(payload))

    log.info(f"Saved JSON results to {RESULTS_JSON}")
    log.info(f"Saved Markdown report to {REPORT_MD}")


if __name__ == "__main__":
    main()
