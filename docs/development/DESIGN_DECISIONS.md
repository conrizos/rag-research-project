# Design Decisions & Engineering Trade-Offs

Documenting key architectural decisions, design rationale, and experiment outcomes.

## Key Design Choices

- **Deduplication Strategy**: Content fingerprinting using SHA-256 (`content_hash`) with pre-embedding hash lookup against Supabase `ece_documents` to avoid re-embedding duplicate chunks, backed by a database uniqueness constraint for idempotency.
- **Targeted Directory Ingestion**: Local mode supports `--folder` and `--subject` flags to selectively ingest individual course folders without traversing already embedded directories.
- **Chunking Strategy**: The implementation supports fixed windows, Markdown headers, and slide-level chunks; slide-level dense retrieval is the reported baseline.
- **Embedding Model**: Google Gemini `gemini-embedding-2` at 1536 dimensions by default, with an OpenAI option for comparison.
- **Retrieval Baseline Strategy**: Scoped Top-K vector retrieval using cosine similarity (`1 - (embedding <=> query_embedding)`) over pgvector, surfaced via Supabase RPC `match_documents`. Baseline default is $K=3$.
- **Metadata Handling Strategy**: Decodes source document names from `source_url` for existing records, defaults `page` to `N/A`, and directly populates `document` and `page` columns in `ece_documents` for future ingestions.

