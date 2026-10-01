CREATE TABLE IF NOT EXISTS ingested_filings (
    id                SERIAL PRIMARY KEY,
    cik               TEXT NOT NULL,
    accession_number  TEXT NOT NULL,
    ticker            TEXT,
    fiscal_year       INTEGER NOT NULL,
    form              TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'pending',  -- pending | ingesting | complete | partial | failed
    chunk_count       INTEGER NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (cik, accession_number)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id          TEXT PRIMARY KEY,
    filing_id         INTEGER NOT NULL REFERENCES ingested_filings(id) ON DELETE CASCADE,
    parent_chunk_id   TEXT REFERENCES chunks(chunk_id) ON DELETE SET NULL,
    chunk_type        TEXT NOT NULL,  -- 'parent' | 'child'
    item_key          TEXT,
    section_title     TEXT,
    content           TEXT NOT NULL,
    token_count       INTEGER,
    metadata          JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chunks_filing_id ON chunks(filing_id);
CREATE INDEX IF NOT EXISTS idx_chunks_parent_chunk_id ON chunks(parent_chunk_id);
CREATE INDEX IF NOT EXISTS idx_ingested_filings_status ON ingested_filings(status);

-- History of reconciliation sweeps — keeps the "did store X ever drift from
-- Postgres" question answerable later, not just the current snapshot.
CREATE TABLE IF NOT EXISTS reconciliation_log (
    id                SERIAL PRIMARY KEY,
    filing_id         INTEGER NOT NULL REFERENCES ingested_filings(id) ON DELETE CASCADE,
    checked_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    status            TEXT NOT NULL,  -- 'clean' | 'partial'
    postgres_count    INTEGER NOT NULL,
    pinecone_count    INTEGER NOT NULL,
    bm25_count        INTEGER NOT NULL,
    details           JSONB NOT NULL DEFAULT '{}'::jsonb
);

ALTER TABLE ingested_filings ADD COLUMN IF NOT EXISTS error TEXT;