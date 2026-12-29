"""Compatibility imports for evaluation pipeline helpers.

The executable implementation is kept in ``evaluation/scripts``. This module
provides a stable package import for the API, tests, and other evaluation
scripts.
"""

from evaluation.scripts.evaluate_pipeline import (
    check_chunk_hit,
    load_cached_embeddings,
    load_datasets,
)

__all__ = ["check_chunk_hit", "load_cached_embeddings", "load_datasets"]
