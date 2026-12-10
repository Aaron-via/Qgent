-- Durable service state and the indexes the read paths assume.
--
-- Everything here is additive and idempotent: it is applied to an existing
-- qgent database by qgent.migrations on startup, and mirrored in init.sql for
-- fresh installations.

CREATE TABLE IF NOT EXISTS qgent_state (
    key        TEXT PRIMARY KEY,
    value      BIGINT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS tasks (
    id         UUID PRIMARY KEY,
    kind       TEXT NOT NULL CHECK (kind IN ('ingest', 'repair')),
    state      TEXT NOT NULL DEFAULT 'queued'
               CHECK (state IN ('queued', 'running', 'done', 'failed')),
    stage      TEXT NOT NULL DEFAULT 'queued',
    filename   TEXT NOT NULL,
    paper_id   INTEGER REFERENCES papers(id) ON DELETE SET NULL,
    title      TEXT,
    message    TEXT,
    error      TEXT,
    log_tail   TEXT[] NOT NULL DEFAULT '{}'::text[],
    payload    JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tasks_queue ON tasks(state, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_paper ON tasks(paper_id, created_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id         BIGSERIAL PRIMARY KEY,
    thread_key TEXT NOT NULL,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    citations  JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_thread ON chat_messages(thread_key, id);

ALTER TABLE papers ADD COLUMN IF NOT EXISTS pdf_sha256 TEXT;

CREATE INDEX IF NOT EXISTS idx_papers_sha ON papers(pdf_sha256);
CREATE INDEX IF NOT EXISTS idx_papers_created ON papers(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_papers_lower_title ON papers(lower(title));

-- Every per-paper query filters on paper_id; before this migration only
-- exp_group_id / metric / model had an index.
CREATE INDEX IF NOT EXISTS idx_exp_paper ON experiments(paper_id);
CREATE INDEX IF NOT EXISTS idx_claims_paper ON claims(paper_id);
CREATE INDEX IF NOT EXISTS idx_claims_paper_type ON claims(paper_id, claim_type);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON text_chunks(paper_id);

CREATE OR REPLACE FUNCTION qgent_touch_updated_at() RETURNS trigger AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_papers_touch ON papers;
CREATE TRIGGER trg_papers_touch
    BEFORE UPDATE ON papers
    FOR EACH ROW EXECUTE FUNCTION qgent_touch_updated_at();

DROP TRIGGER IF EXISTS trg_tasks_touch ON tasks;
CREATE TRIGGER trg_tasks_touch
    BEFORE UPDATE ON tasks
    FOR EACH ROW EXECUTE FUNCTION qgent_touch_updated_at();

INSERT INTO qgent_state (key, value)
VALUES ('data_version', 1)
ON CONFLICT (key) DO NOTHING;
