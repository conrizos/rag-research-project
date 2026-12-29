# ECE Lecture RAG: Evaluating Retrieval for Technical Courseware

This project investigates a practical question for technical lecture RAG: **how do chunking strategy and retrieval modality affect the ability to retrieve evidence from electrical and computer engineering (ECE) lecture slides?** It compares fixed-window, structure-aware, slide-level, text-only, image-only, and hybrid retrieval, then packages the strongest configuration in a small grounded RAG demonstrator.

The system is the vehicle for the experiment, not the main result. The portfolio value is in the controlled comparisons, the debugging of evaluation errors, and the explicit analysis of when visual information helps—and when it does not.

## Research question

> For technical lecture slides containing text, code, equations, tables, and diagrams, which chunking and retrieval strategy gives the best balance of evidence recall, answer grounding, and latency?

The evaluation is exploratory rather than a universal benchmark. Results are reported on the included question sets and courseware corpus, with sample sizes and limitations stated in the reports.

---

## Key Features

- **Flexible PDF Ingestion**: Supports `slide_level` (1 slide = 1 chunk), header-based, and fixed-size chunking with deduplication and `gemini-embedding-2` (1536-dim) embeddings.
- **Scoped Multimodal & Hybrid Retrieval**: Subject-scoped (`subject_id`) dense vector search, BM25 sparse search, Reciprocal Rank Fusion (RRF), and FlashRank reranking.
- **Grounded Generation & Refusal Handling**: Synthesizes answers using `gemini-3.5-flash-lite` with inline `[Document, Page X]` citations and deterministic refusal when retrieved context is insufficient.
- **Interactive Web UI & REST API**: FastAPI backend (`/api/options`, `/api/query`, `/api/ingest/upload`) paired with a zero-build HTML/CSS/JS frontend.
- **Evaluation Suite**: Scripts and metrics for chunking ablation, retrieval ablation, multimodal comparison, and end-to-end RAG evaluation.

The final retrieval and multimodal comparisons use Gemini embeddings at 1536 dimensions. A small number of older ingestion metric artifacts were produced with the optional OpenAI provider and are retained as historical run records.

## Main Findings

- Slide-level dense retrieval is the strongest text-oriented baseline in the 50-question OOP ablation: **80% Recall@3**, **60% Recall@1**, and **103.8 ms** mean retrieval latency.
- In the separate 120-question multimodal comparison, image-only retrieval improves `image_required` Recall@3 by **5.8 percentage points** over text-only retrieval (94.2% vs 88.5%).
- Hybrid retrieval gives the best overall Recall@3 in that comparison (**92.5%**), but its average latency is higher (**211.6 ms**).
- The modality differences are not statistically conclusive in this sample: the reported McNemar tests have p-values above 0.68.

See [the multimodal comparison](docs/research/MULTIMODAL_COMPARISON_REPORT.md), [the retrieval ablation](docs/experiments/retrieval_ablation_report.md), and [the post-mortem](docs/experiments/DEBUG_RETRIEVAL_POSTMORTEM.md) for methodology and caveats.

---

## Repository Structure

```text
ece-lecture-rag/
├── README.md
├── .gitignore
├── .env.example
├── requirements.txt
├── api/                 # FastAPI backend (/api/options, /api/query, /api/ingest/upload)
├── ingestion/           # PDF extraction, slide/header/fixed chunking, embedding, dedup
├── retrieval/           # Scoped dense, BM25 sparse, hybrid RRF, and rerank search
├── generation/          # Gemini grounded synthesis, inline citations, structured refusal
├── frontend/            # Zero-build HTML/CSS/JS web interface
├── sql/                 # Supabase pgvector DDL & match_documents RPC
├── tests/               # Unit and integration tests (pytest)
├── evaluation/
│   ├── benchmarks/      # User-provided benchmark datasets (excluded from public repo)
│   ├── scripts/         # Evaluation and plotting scripts
│   ├── metrics/         # Ingestion metrics
│   └── results/         # Benchmark and ablation results (JSON/CSV)
├── docs/
│   ├── architecture/    # System architecture and data-flow documentation
│   ├── research/        # Multimodal comparison research & figures
│   ├── experiments/     # Chunking & retrieval ablation reports
│   └── development/     # Design decisions and engineering notes
├── assets/
│   ├── screenshots/     # UI screenshots
│   └── diagrams/        # Architecture diagrams
└── .github/
    └── workflows/       # GitHub Actions CI for pytest
```

---

## Technology Stack

- **Backend**: Python 3.12, FastAPI, Uvicorn, Pydantic v2
- **Frontend**: Vanilla HTML, CSS, JavaScript (zero-build)
- **Vector Database**: Supabase (`pgvector` + `match_documents` RPC)
- **Embeddings & Generation**: Google Gemini API (`gemini-embedding-2` @ 1536 dims, `gemini-3.5-flash-lite`)
- **Sparse & Reranking**: `rank-bm25`, `FlashRank`
- **PDF Processing**: `pypdf`, `pymupdf`, `pymupdf4llm`
- **Testing & CI**: `pytest`, GitHub Actions

---

## Baseline Parameters & Experimental Results

- **Chunking Strategy**: `slide_level` (1 slide = 1 chunk)
- **Retrieval Mode**: `dense` (`gemini-embedding-2`, 1536 dimensions)
- **Top-K**: `3`
- **Similarity Threshold**: `0.0`
- **Subject Scope (`subject_id`)**: Mandatory (no preset default)
- **Generation & Evaluation Model**: `gemini-3.5-flash-lite`
- **Baseline Recall@3**: **80.0%** overall / **86.0%** on text-sufficient queries

For detailed ablation studies and multimodal comparisons, see:
- [Architecture Overview](docs/architecture/ARCHITECTURE.md)
- [Chunking Experiment Report](docs/experiments/chunking_experiment_report.md)
- [Retrieval Ablation Report](docs/experiments/retrieval_ablation_report.md)
- [Design Decisions](docs/development/DESIGN_DECISIONS.md)

---

## Installation & Local Setup

### 1. Prerequisites
- Python 3.12+
- A [Supabase](https://supabase.com/) project with the `pgvector` extension enabled
- A Google Gemini API key (`GEMINI_API_KEY`)

### 2. Clone & Install Dependencies
```powershell
git clone <your-repo-url>
cd ece-lecture-rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your credentials:
```powershell
Copy-Item .env.example .env
```
Required variables:
- `SUPABASE_URL`
- `SUPABASE_KEY`
- `GEMINI_API_KEY`
- `OPENAI_API_KEY` *(optional, if using OpenAI models)*

### 4. Initialize Supabase Database
Run the SQL scripts in `sql/` inside your Supabase SQL Editor to create the document/page columns and the `match_documents` RPC function:
1. `sql/add_document_page_columns.sql`
2. `sql/match_documents.sql`

---

## Usage

### Launch the Web UI & API
```powershell
uvicorn api.main:app --reload --port 8000
```
Open `http://127.0.0.1:8000` in your browser to interact with the UI, upload PDFs, select a `subject_id`, and ask questions.

### CLI Usage
- **Ingest PDFs (default `slide_level`):**
  ```powershell
  python ingestion/ingest.py --folder path/to/your_pdfs --subject your_subject_id
  ```
- **Scoped Retrieval (`--subject` required, defaults to `dense`, `k=3`):**
  ```powershell
  python -m retrieval.retrieve --subject your_subject_id --query "What is polymorphism in C++?"
  ```
- **Run End-to-End RAG Evaluation:**
  ```powershell
  python evaluation/scripts/evaluate_rag.py --subject your_subject_id
  ```
- **Run Unit Tests:**
  ```powershell
  pytest tests/ -v
  ```

---

## Limitations

- **Benchmark Inputs Excluded**: Lecture PDFs, rendered slides, benchmark question files, and precomputed embedding caches are excluded from this repository. The checked-in result artifacts document prior runs, but the full benchmark is not independently reproducible from this repository alone.
- **Live API Dependency**: End-to-end ingestion, retrieval, and generation require active Supabase and Gemini API credentials; unit tests in `tests/` mock external calls.

## Documentation

- [Architecture and diagrams](docs/architecture/ARCHITECTURE.md)
- [Security notes](SECURITY.md)
- [Multimodal comparison](docs/research/MULTIMODAL_COMPARISON_REPORT.md)
- [Retrieval ablation](docs/experiments/retrieval_ablation_report.md)
