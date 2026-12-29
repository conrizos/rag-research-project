import sys
from pathlib import Path
from unittest.mock import MagicMock

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError

from retrieval.formatter import format_retrieval_output
from retrieval.models import RetrievalQuery, RetrievalResult, RetrievedChunk
from retrieval.search import VectorRetriever, extract_document_name


def test_retrieval_query_validation():
    # Valid query with default top_k=3
    q_default = RetrievalQuery(query="What is polymorphism?", subject_id="OOP")
    assert q_default.top_k == 3
    assert q_default.match_threshold == 0.0

    # Custom top_k
    q = RetrievalQuery(query="What is polymorphism?", subject_id="OOP", top_k=5)
    assert q.query == "What is polymorphism?"
    assert q.subject_id == "OOP"
    assert q.top_k == 5

    # Blank query rejection
    blank_raised = False
    try:
        RetrievalQuery(query="   ", subject_id="OOP")
    except ValidationError:
        blank_raised = True
    assert blank_raised, "Expected ValidationError on blank query"

    # Missing / blank subject_id rejection
    missing_subject_raised = False
    try:
        RetrievalQuery(query="valid", subject_id="   ")
    except ValidationError:
        missing_subject_raised = True
    assert missing_subject_raised, "Expected ValidationError on blank subject_id"

    # Invalid top_k
    invalid_k_raised = False
    try:
        RetrievalQuery(query="valid", subject_id="OOP", top_k=0)
    except ValidationError:
        invalid_k_raised = True
    assert invalid_k_raised, "Expected ValidationError on top_k=0"


def test_extract_document_name():
    # 1. From direct document field (normal text)
    row1 = {"document": "Lecture 1.pdf", "source_url": None}
    assert extract_document_name(row1, "OOP") == "Lecture 1.pdf"

    # 2. From hex-encoded bytea string
    row_hex = {"document": r"\x4c65637475726520372e706466", "source_url": None}
    assert extract_document_name(row_hex, "OOP") == "Lecture 7.pdf"

    # 3. From URL-encoded source_url
    row2 = {
        "source_url": "https://storage.supabase.co/oop-lectures/Lecture%207%20-%20Polymorfism.pdf"
    }
    assert extract_document_name(row2, "OOP") == "Lecture 7 - Polymorfism.pdf"

    # 4. Fallback when source_url is None
    row3 = {"source_url": None}
    assert extract_document_name(row3, "OOP") == "Unknown Document (OOP)"



def test_format_retrieval_output():
    chunk1 = RetrievedChunk(
        rank=1,
        chunk_id=653,
        similarity=0.85231,
        document="Lecture 7 - Polymorfism.pdf",
        page="N/A",
        text="Polymorphism allows objects of different classes to be treated as objects of a common base class.",
        subject_id="OOP",
        source_url="https://supabase.co/oop.pdf",
    )
    chunk2 = RetrievedChunk(
        rank=2,
        chunk_id=556,
        similarity=0.74109,
        document="Lecture 1 - Intro.pdf",
        page=12,
        text="Virtual functions enable runtime method dispatch in C++.",
        subject_id="OOP",
        source_url=None,
    )

    result = RetrievalResult(
        question="What is polymorphism?",
        subject_id="OOP",
        top_k=2,
        chunks=[chunk1, chunk2],
        execution_time_ms=45.2,
    )

    formatted = format_retrieval_output(result)

    expected = (
        "Question: What is polymorphism?\n"
        "Mode: dense\n"
        "Latency: 45.2ms\n\n"
        "Rank 1\n"
        "chunk ID: 653\n"
        "similarity: 0.8523\n"
        "document: Lecture 7 - Polymorfism.pdf\n"
        "page: N/A\n"
        "text:\n"
        "Polymorphism allows objects of different classes to be treated as objects of a common base class.\n\n"
        "Rank 2\n"
        "chunk ID: 556\n"
        "similarity: 0.7411\n"
        "document: Lecture 1 - Intro.pdf\n"
        "page: 12\n"
        "text:\n"
        "Virtual functions enable runtime method dispatch in C++."
    )

    assert formatted == expected


def test_retriever_mock_execution():
    mock_supabase = MagicMock()
    mock_response = MagicMock()
    mock_response.data = [
        {
            "id": 101,
            "content": "Sample C++ class definition",
            "similarity": 0.88,
            "source_url": "https://storage.test.com/bucket/Lecture%205.pdf",
        }
    ]
    mock_supabase.rpc.return_value.execute.return_value = mock_response

    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = [0.1] * 1536

    retriever = VectorRetriever(supabase_client=mock_supabase, embedder=mock_embedder)
    res = retriever.retrieve(query="class definition", subject_id="OOP", top_k=1)

    assert res.question == "class definition"
    assert len(res.chunks) == 1
    assert res.chunks[0].chunk_id == 101
    assert res.chunks[0].document == "Lecture 5.pdf"
    assert res.chunks[0].page == "N/A"
    assert res.chunks[0].similarity == 0.88


if __name__ == "__main__":
    test_retrieval_query_validation()
    test_extract_document_name()
    test_format_retrieval_output()
    test_retriever_mock_execution()
    print("All unit tests passed successfully!")
