-- ECE Vector Pipeline: Add document and page tracking to ece_documents
-- Run this in the Supabase SQL Editor if you wish to persist document names
-- and page numbers as dedicated columns for future ingestions.

ALTER TABLE ece_documents
ADD COLUMN IF NOT EXISTS document TEXT,
ADD COLUMN IF NOT EXISTS page INTEGER;

-- Backfill or clean document column from existing source_url for OOP records
-- (replaces URL-encoded spaces '%20' with standard spaces without bytea/hex escaping)
UPDATE ece_documents
SET document = replace(substring(source_url from '[^/]+$'), '%20', ' ')
WHERE source_url IS NOT NULL;
