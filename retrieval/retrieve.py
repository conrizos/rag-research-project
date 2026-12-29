"""
CLI entry point for scoped retrieval (Dense, Sparse BM25, Hybrid RRF, and Cross-Encoder Rerank).

Usage:
    # Dense vector baseline
    python -m retrieval.retrieve --query "What is polymorphism in C++?" --mode dense

    # Sparse Greek/C++ BM25
    python -m retrieval.retrieve --query "override virtual method" --mode sparse

    # Hybrid RRF (Dense + BM25)
    python -m retrieval.retrieve --query "Τι είναι το vtable;" --mode hybrid

    # Hybrid + FlashRank Multilingual Reranker
    python -m retrieval.retrieve --query "Πώς λειτουργεί ο copy constructor;" --mode hybrid_rerank -k 3
"""

import argparse
import json
import sys

from retrieval.formatter import format_retrieval_output
from retrieval.search import UnifiedRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ECE Lecture RAG — Retrieval Engine (Dense, BM25, Hybrid, Rerank)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "positional_query",
        nargs="?",
        default=None,
        help="Question or query string (alternative to --query).",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Question or query string.",
    )
    parser.add_argument(
        "--subject",
        "-s",
        type=str,
        required=True,
        help="Mandatory subject scope for retrieval (e.g. oop_slide_level).",
    )
    parser.add_argument(
        "--mode",
        "-m",
        type=str,
        choices=["dense", "sparse", "hybrid", "hybrid_rerank"],
        default="dense",
        help="Retrieval mode: dense (baseline), sparse (BM25), hybrid (RRF), or hybrid_rerank (FlashRank). Default: dense.",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=3,
        help="Number of final chunks to retrieve (default: 3, Recall@3 baseline).",
    )
    parser.add_argument(
        "--first-stage-k",
        type=int,
        default=25,
        help="Number of candidates retrieved from dense and sparse stages before fusion/reranking (default: 25).",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=0.0,
        help="Minimum similarity threshold (default: 0.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON response instead of the formatted text view.",
    )
    return parser.parse_args()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args()
    query_text = args.query or args.positional_query

    if not query_text or not query_text.strip():
        print("Error: A query must be provided via --query or positional argument.", file=sys.stderr)
        print("Example: python -m retrieval.retrieve --query \"What is polymorphism?\" --mode hybrid_rerank", file=sys.stderr)
        sys.exit(1)

    try:
        retriever = UnifiedRetriever()
        result = retriever.retrieve(
            query=query_text.strip(),
            subject_id=args.subject,
            top_k=args.top_k,
            match_threshold=args.threshold,
            mode=args.mode,
            first_stage_k=args.first_stage_k,
        )

        if args.json:
            print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
        else:
            print(format_retrieval_output(result))

    except Exception as e:
        print(f"Retrieval Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
