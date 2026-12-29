"""
Unit and integration tests for the ECE Lecture RAG text retrieval pipeline:
- Baseline defaults & mandatory subject_id enforcement
- GeminiAnswerGenerator (citations, sanitization, refusal behavior)
- ResponseEvaluator (deterministic citation checks + judge verdict mapping)
- FastAPI API endpoints (/api/health, /api/options, /api/query, /api/ingest/upload, /)
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError

from api import main as api_main
from api.schemas import QueryRequest
from evaluation.scripts.answer_evaluator import (
    JudgeStructuredOutput,
    ResponseEvaluator,
    compute_citation_validity,
)
from generation.generator import GeminiAnswerGenerator
from generation.models import GeneratedAnswer, GenerationConfig, LLMStructuredResponse
from ingestion.ingest import parse_args as parse_ingest_args
from retrieval.models import RetrievalResult, RetrievedChunk
from retrieval.retrieve import parse_args as parse_retrieve_args


def _sample_chunks():
    return [
        RetrievedChunk(
            rank=1,
            chunk_id=101,
            similarity=0.88,
            document="Lecture 7 - Polymorfism.pdf",
            page=12,
            text="Virtual functions enable runtime polymorphism via the vtable mechanism.",
            subject_id="oop_slide_level",
        ),
        RetrievedChunk(
            rank=2,
            chunk_id=102,
            similarity=0.79,
            document="Lecture 5 - Classes and Objects.pdf",
            page=4,
            text="In C++, struct members default to public while class members default to private.",
            subject_id="oop_slide_level",
        ),
    ]


def test_baseline_cli_defaults():
    # retrieve.py requires --subject and defaults to dense + top_k=3 + threshold=0.0
    with patch.object(sys, "argv", ["retrieve.py", "--subject", "oop_slide_level", "-q", "What is a vtable?"]):
        r_args = parse_retrieve_args()
        assert r_args.subject == "oop_slide_level"
        assert r_args.mode == "dense"
        assert r_args.top_k == 3
        assert r_args.threshold == 0.0

    # ingest.py defaults to slide_level baseline
    with patch.object(sys, "argv", ["ingest.py"]):
        i_args = parse_ingest_args()
        assert i_args.chunk_strategy == "slide_level"
        assert i_args.provider == "gemini"


def test_generator_citations_and_sanitization():
    def fake_generate(sys_p, user_p, cfg):
        return (
            LLMStructuredResponse(
                answer="Virtual functions enable runtime polymorphism [1] and invalid ref [99].",
                used_citation_indices=[1, 99],
                refused=False,
            ),
            {"prompt_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        )

    gen = GeminiAnswerGenerator(generate_fn=fake_generate)
    res = gen.generate(
        question="What is polymorphism?",
        subject_id="oop_slide_level",
        chunks=_sample_chunks(),
    )

    assert not res.refused
    assert "[1]" in res.answer
    assert "[99]" not in res.answer
    assert len(res.citations) == 1
    assert res.citations[0].citation_index == 1
    assert res.citations[0].chunk_id == 101
    assert res.token_usage["total_tokens"] == 120


def test_generator_deterministic_refusals():
    called = {"count": 0}

    def should_not_be_called(sys_p, user_p, cfg):
        called["count"] += 1
        raise AssertionError("LLM should not be called on empty chunks or below-threshold chunks")

    gen = GeminiAnswerGenerator(generate_fn=should_not_be_called)

    # 1. Empty chunks -> immediate deterministic refusal
    res_empty = gen.generate(question="Πώς φτιάχνω μουσακά;", subject_id="oop_slide_level", chunks=[])
    assert res_empty.refused is True
    assert res_empty.citations == []
    assert "Δεν μπορώ να απαντήσω" in res_empty.answer
    assert called["count"] == 0

    # 2. Below refusal threshold -> immediate deterministic refusal
    cfg = GenerationConfig(refusal_threshold=0.95)
    res_thresh = gen.generate(
        question="What is polymorphism?",
        subject_id="oop_slide_level",
        chunks=_sample_chunks(),
        config_override=cfg,
    )
    assert res_thresh.refused is True
    assert called["count"] == 0


def test_response_evaluator():
    chunks = _sample_chunks()

    # 1. Passing grounded response
    good_ans = GeneratedAnswer(
        question="What is polymorphism?",
        subject_id="oop_slide_level",
        answer="Virtual functions enable runtime polymorphism via vtable [1].",
        citations=[],
        refused=False,
        model_used="gemini-2.5-flash",
    )
    assert compute_citation_validity(good_ans, chunks) == 1.0

    ev_pass = ResponseEvaluator(
        judge_fn=lambda s, u: JudgeStructuredOutput(
            groundedness_score=1.0,
            relevance_score=0.95,
            refusal_appropriate=True,
            unsupported_claims=[],
            rationale="Fully supported by slide 12.",
        )
    )
    r_pass = ev_pass.evaluate("What is polymorphism?", chunks, good_ans)
    assert r_pass.verdict == "PASS"
    assert r_pass.overall_score >= 0.9

    # 2. Empty chunks + refused -> deterministic REFUSED_APPROPRIATELY
    refused_ans = GeneratedAnswer(
        question="How to bake bread?",
        subject_id="oop_slide_level",
        answer="I cannot reliably answer this question.",
        citations=[],
        refused=True,
        refusal_reason="No chunks retrieved.",
        model_used="gemini-2.5-flash",
    )
    r_ref = ev_pass.evaluate("How to bake bread?", [], refused_ans)
    assert r_ref.verdict == "REFUSED_APPROPRIATELY"
    assert r_ref.overall_score == 1.0

    # 3. Hallucinated claim
    ev_hal = ResponseEvaluator(
        judge_fn=lambda s, u: JudgeStructuredOutput(
            groundedness_score=0.3,
            relevance_score=0.8,
            refusal_appropriate=True,
            unsupported_claims=["Invented claim not on slides."],
            rationale="Contains unsupported claims.",
        )
    )
    r_hal = ev_hal.evaluate("What is polymorphism?", chunks, good_ans)
    assert r_hal.verdict == "HALLUCINATED"


def test_fastapi_endpoints():
    chunks = _sample_chunks()

    mock_retriever = MagicMock()
    mock_table_query = MagicMock()
    mock_table_query.select.return_value.range.return_value.execute.return_value.data = [
        {"subject_id": "oop_slide_level"},
        {"subject_id": "oop_1500_300"},  # discarded experiment subject -> filtered out
        {"subject_id": "DIGITAL_DESIGN"},
    ]
    mock_retriever.supabase.table.return_value = mock_table_query
    mock_retriever.retrieve.return_value = RetrievalResult(
        question="What is a vtable?",
        subject_id="oop_slide_level",
        top_k=3,
        mode="dense",
        chunks=chunks,
        execution_time_ms=42.5,
    )

    mock_generator = GeminiAnswerGenerator(
        generate_fn=lambda s, u, c: (
            LLMStructuredResponse(
                answer="Virtual functions use the vtable mechanism [1].",
                used_citation_indices=[1],
                refused=False,
            ),
            {"prompt_tokens": 50, "output_tokens": 12, "total_tokens": 62},
        )
    )
    mock_evaluator = ResponseEvaluator(
        judge_fn=lambda s, u: JudgeStructuredOutput(
            groundedness_score=1.0,
            relevance_score=1.0,
            refusal_appropriate=True,
            unsupported_claims=[],
            rationale="Supported by [1].",
        )
    )

    with (
        patch.object(api_main, "get_retriever", return_value=mock_retriever),
        patch.object(api_main, "get_generator", return_value=mock_generator),
        patch.object(api_main, "get_evaluator", return_value=mock_evaluator),
    ):
        # Health check
        h = api_main.health_check()
        assert h["status"] == "ok"
        assert h["baseline"]["retrieval_mode"] == "dense"
        assert h["baseline"]["top_k"] == 3

        # Options filters discarded experiment subjects and does not preset subject_id
        opt = api_main.get_options()
        sids = [s.subject_id for s in opt.subjects]
        assert "oop_slide_level" in sids
        assert "DIGITAL_DESIGN" in sids
        assert "oop_1500_300" not in sids
        assert opt.baseline_defaults["subject_id"] is None

        # QueryRequest without subject_id or with blank subject_id must fail validation
        missing_raised = False
        try:
            QueryRequest(query="What is a vtable?")
        except ValidationError:
            missing_raised = True
        assert missing_raised

        blank_raised = False
        try:
            QueryRequest(query="What is a vtable?", subject_id="   ")
        except ValidationError:
            blank_raised = True
        assert blank_raised

        # Valid query returns answer, citations, and live evaluation
        res = api_main.query_rag(QueryRequest(query="What is a vtable?", subject_id="oop_slide_level"))
        assert res.refused is False
        assert len(res.citations) == 1
        assert res.evaluation is not None
        assert res.evaluation.verdict == "PASS"

        # Frontend index.html exists and serves properly
        file_resp = api_main.serve_frontend()
        assert Path(file_resp.path).exists()
        assert "ECE Lecture RAG" in Path(file_resp.path).read_text(encoding="utf-8")
