"""Public import path for the response evaluator.

The implementation lives beside the evaluation scripts so it can also be run
from the command line. This compatibility module keeps application imports
stable and makes the package layout clear to new contributors.
"""

from evaluation.scripts.answer_evaluator import (
    DEFAULT_EVAL_MODEL,
    AnswerEvaluationResult,
    ResponseEvaluator,
)

__all__ = ["DEFAULT_EVAL_MODEL", "AnswerEvaluationResult", "ResponseEvaluator"]
