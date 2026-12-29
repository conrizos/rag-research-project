# Architecture Overview

Data flow, schema, and component notes for the ECE Lecture RAG research project.

## Research-to-system view

The system exists to compare retrieval choices under a shared evaluation harness. The demo is the final path through the diagram; the experiment branches reuse the same ingestion and evidence-matching concepts.

```mermaid
flowchart LR
    A[Lecture PDFs] --> B[PDF extraction]
    B --> C{Chunking strategy}
    C --> C1[Fixed windows]
    C --> C2[Markdown headers]
    C --> C3[Slide-level chunks]
    C --> C4[Rendered slide images]
    C1 --> D1[Text embedding]
    C2 --> D1
    C3 --> D1
    C4 --> D2[Multimodal embedding]
    D1 --> E[(Supabase pgvector)]
    D2 --> E
    Q[Student question] --> F[Query embedding]
    F --> E
    E --> G{Retrieval mode}
    G --> G1[Dense]
    G --> G2[BM25]
    G --> G3[Hybrid RRF]
    G --> G4[Hybrid + reranker]
    G1 --> H[Ranked evidence]
    G2 --> H
    G3 --> H
    G4 --> H
    H --> I[Grounded Gemini answer]
    I --> J[Inline citations or refusal]
    H --> K[Recall, MRR, latency, answer-quality evaluation]
```

## Experimental design

```mermaid
flowchart TD
    X[Same question set and evidence anchors]
    X --> Y[Chunking ablation]
    X --> Z[Text vs image vs hybrid retrieval]
    X --> W[End-to-end grounded answer evaluation]
    Y --> Y1[Recall@1 / @3 / @5]
    Y --> Y2[MRR and latency]
    Z --> Z1[Modality-stratified recall]
    Z --> Z2[McNemar paired comparison]
    W --> W1[Groundedness]
    W --> W2[Citation precision]
    W --> W3[Refusal correctness]
```

## System Components

1. **Ingestion (`ingestion/`)**: Document extraction, PDF text parsing, chunking, Gemini/OpenAI embedding generation, and vector database insertion with deduplication.
2. **Retrieval (`retrieval/`)**: Scoped dense, BM25, hybrid, and optional reranked search through Supabase pgvector RPC `match_documents`.
3. **Generation (`generation/`)**: Prompt formatting, Gemini integration, grounded citations, and refusal handling.
4. **Evaluation (`evaluation/`)**: System benchmarks including Recall@k, context relevance, answer groundedness, and latency tracking.
5. **API (`api/`)**: FastAPI endpoints connecting backend processing to clients.
6. **Frontend (`frontend/`)**: User interface components for interactive lecture-questioning.
7. **Tests (`tests/`)**: Unit and integration test suites.
8. **Experiments (`docs/experiments/`)**: Benchmarking chunking strategies, retrieval modes, and text/image modality.
9. **Database Migrations (`sql/`)**: SQL DDL definitions for schema evolution.

## Embedding compatibility

The final Gemini text and multimodal paths use 1536-dimensional embeddings, and `sql/match_documents.sql` declares `vector(1536)`. The OpenAI provider is retained as an explicit comparison/compatibility option and is also configured to emit 1536 dimensions. Do not mix vectors from different embedding models in the same subject corpus without re-indexing and re-running the evaluation.
