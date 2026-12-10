CREATE EXTENSION IF NOT EXISTS vector;

-- Bootstrap owner. The application replaces the placeholder hash on first
-- start (ADMIN_PASSWORD / APP_PASSWORD, or a generated password in the log).
CREATE TABLE IF NOT EXISTS users (
    id             BIGSERIAL PRIMARY KEY,
    email          TEXT UNIQUE NOT NULL,
    password_hash  TEXT NOT NULL,
    storage_prefix TEXT NOT NULL DEFAULT '',
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO users (email, password_hash, storage_prefix)
VALUES ('owner@local', '!bootstrap', '')
ON CONFLICT (email) DO NOTHING;

-- Scoped registration invites (see migrations/007_invites.sql).
CREATE TABLE IF NOT EXISTS invites (
    id         BIGSERIAL PRIMARY KEY,
    code       TEXT UNIQUE NOT NULL,
    email      TEXT,
    max_uses   INTEGER NOT NULL DEFAULT 1 CHECK (max_uses > 0),
    used       INTEGER NOT NULL DEFAULT 0 CHECK (used >= 0),
    expires_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_invites_open
    ON invites (code)
    WHERE used < max_uses;

-- Distributed rate limiting (see migrations/008_rate_limits.sql).
CREATE TABLE IF NOT EXISTS rate_limits (
    bucket       TEXT NOT NULL,
    key          TEXT NOT NULL,
    window_start TIMESTAMPTZ NOT NULL,
    count        INTEGER NOT NULL,
    PRIMARY KEY (bucket, key, window_start)
);

CREATE INDEX IF NOT EXISTS idx_rate_limits_window
    ON rate_limits (window_start);

CREATE TABLE papers (
    id SERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL DEFAULT 1 REFERENCES users(id),
    title TEXT NOT NULL,
    authors JSONB,
    abstract TEXT,
    domain TEXT,
    method_tags JSONB,
    content_tree JSONB,
    status TEXT DEFAULT 'pending',
    -- What the last extraction run could not get in: the units it prepared and
    -- did not store, with a reason each.  NULL for papers imported before the
    -- column existed.  `status` is 'partial' whenever this lists anything.
    extraction_report JSONB,
    -- SHA-256 of the uploaded PDF, for upload deduplication. NULL on papers
    -- imported before this column existed.
    pdf_sha256 TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE experiments (
    exp_id SERIAL PRIMARY KEY,
    paper_id INT REFERENCES papers(id) ON DELETE CASCADE,
    exp_group_id UUID,
    task TEXT,
    dataset TEXT,
    model_name TEXT,
    metric TEXT,
    value FLOAT,
    hyperparams JSONB,
    is_ours BOOLEAN,
    domain_specific JSONB,
    evidence_path JSONB
);

CREATE INDEX idx_exp_group ON experiments(exp_group_id);
CREATE INDEX idx_exp_metric ON experiments(metric);
CREATE INDEX idx_exp_model ON experiments(model_name);

CREATE TABLE claims (
    claim_id SERIAL PRIMARY KEY,
    paper_id INT REFERENCES papers(id) ON DELETE CASCADE,
    claim_type TEXT CHECK (claim_type IN ('contribution', 'limitation', 'assumption', 'position', 'plan')),
    content TEXT NOT NULL,
    embedding VECTOR(1024),
    domain_specific JSONB,
    evidence_path JSONB
);

CREATE TABLE text_chunks (
    chunk_id SERIAL PRIMARY KEY,
    paper_id INT REFERENCES papers(id) ON DELETE CASCADE,
    sec_title TEXT,
    content TEXT NOT NULL,
    embedding VECTOR(1024),
    evidence_path TEXT,
    chunk_types TEXT[]
);

CREATE INDEX idx_chunks_vec ON text_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_chunks_types ON text_chunks USING GIN (chunk_types);

-- Every per-paper query filters on paper_id; the service layer's migrations
-- add these to an existing database too.
CREATE INDEX IF NOT EXISTS idx_exp_paper ON experiments(paper_id);
CREATE INDEX IF NOT EXISTS idx_claims_paper ON claims(paper_id);
CREATE INDEX IF NOT EXISTS idx_claims_paper_type ON claims(paper_id, claim_type);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON text_chunks(paper_id);
CREATE INDEX IF NOT EXISTS idx_papers_sha ON papers(pdf_sha256);
CREATE INDEX IF NOT EXISTS idx_papers_created ON papers(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_papers_lower_title ON papers(lower(title));
CREATE INDEX IF NOT EXISTS idx_papers_user_created
    ON papers(user_id, created_at DESC, id DESC);

-- Global LLM request budget and per-user token ledger.
CREATE TABLE IF NOT EXISTS llm_budget (
    key          TEXT PRIMARY KEY,
    window_start TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    count        INT NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id                 BIGSERIAL PRIMARY KEY,
    user_id            BIGINT NOT NULL REFERENCES users(id),
    stage              TEXT NOT NULL,
    model              TEXT,
    prompt_tokens      INT NOT NULL DEFAULT 0,
    completion_tokens  INT NOT NULL DEFAULT 0,
    total_tokens       INT NOT NULL DEFAULT 0,
    cost               NUMERIC(14, 6) NOT NULL DEFAULT 0,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_llm_calls_user_day
    ON llm_calls(user_id, created_at);

INSERT INTO llm_budget (key, window_start, count)
VALUES ('global', NOW(), 0)
ON CONFLICT (key) DO NOTHING;

-- Durable service state. Applied by qgent.migrations on existing databases.
CREATE TABLE IF NOT EXISTS qgent_state (
    key        TEXT PRIMARY KEY,
    value      BIGINT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS tasks (
    id         UUID PRIMARY KEY,
    user_id    BIGINT NOT NULL DEFAULT 1 REFERENCES users(id),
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
    -- Set by the API when the user aborts a queued/parsing ingest; the worker
    -- kills the child process tree, cleans the artefacts and deletes the row.
    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tasks_queue ON tasks(state, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_paper ON tasks(paper_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_tasks_user_state
    ON tasks(user_id, state, created_at);

CREATE TABLE IF NOT EXISTS chat_messages (
    id         BIGSERIAL PRIMARY KEY,
    user_id    BIGINT NOT NULL DEFAULT 1 REFERENCES users(id),
    thread_key TEXT NOT NULL,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    citations  JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_thread ON chat_messages(thread_key, id);
CREATE INDEX IF NOT EXISTS idx_chat_user_thread
    ON chat_messages(user_id, thread_key, id);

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
