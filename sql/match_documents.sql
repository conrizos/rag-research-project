-- ==============================================================================
-- ECE Vector Pipeline: Supabase RPC match_documents
-- ==============================================================================
-- Caller: retrieval/search.py (UnifiedRetriever._dense_search)
-- Description: Performs scoped cosine similarity search over chunk embeddings
--              stored in ece_documents using pgvector.
-- ==============================================================================

-- 1. Ensure the pgvector extension is enabled
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Define match_documents RPC
CREATE OR REPLACE FUNCTION match_documents (
  query_embedding vector(1536),
  match_threshold float,
  match_count int,
  filter_subject_id text
)
RETURNS TABLE (
  id bigint,
  content text,
  similarity float
)
LANGUAGE plpgsql
AS $$
BEGIN
  RETURN QUERY
  SELECT
    ece_documents.id,
    ece_documents.content,
    1 - (ece_documents.embedding <=> query_embedding) AS similarity
  FROM ece_documents
  WHERE ece_documents.subject_id = filter_subject_id
    AND 1 - (ece_documents.embedding <=> query_embedding) > match_threshold
  ORDER BY ece_documents.embedding <=> query_embedding
  LIMIT match_count;
END;
$$;

-- ==============================================================================
-- Optional Optimization: HNSW Index for fast approximate nearest neighbor search
-- ==============================================================================
-- CREATE INDEX IF NOT EXISTS ece_documents_embedding_hnsw_idx
-- ON ece_documents
-- USING hnsw (embedding vector_cosine_ops);
