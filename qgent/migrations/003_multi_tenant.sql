-- Phase 1.0: tenant foundation.
--
-- Adds the user table and the ownership columns. Existing rows are assigned
-- to a bootstrap owner; the app fills that owner's password on startup. This
-- migration does not change how the application scopes queries yet -- it only
-- makes every row ownable, so later steps can switch on enforcement without
-- another schema rewrite.

CREATE TABLE IF NOT EXISTS users (
    id             BIGSERIAL PRIMARY KEY,
    email          TEXT UNIQUE NOT NULL,
    password_hash  TEXT NOT NULL,
    storage_prefix TEXT NOT NULL DEFAULT '',
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Placeholder hash: qgent.users.ensure_bootstrap() replaces it with a real
-- password on the next API/worker start (from ADMIN_PASSWORD/APP_PASSWORD,
-- or a generated one printed to the log).
INSERT INTO users (email, password_hash, storage_prefix)
VALUES ('owner@local', '!bootstrap', '')
ON CONFLICT (email) DO NOTHING;

ALTER TABLE papers
    ADD COLUMN IF NOT EXISTS user_id BIGINT NOT NULL DEFAULT 1
    REFERENCES users(id);

ALTER TABLE tasks
    ADD COLUMN IF NOT EXISTS user_id BIGINT NOT NULL DEFAULT 1
    REFERENCES users(id);

ALTER TABLE chat_messages
    ADD COLUMN IF NOT EXISTS user_id BIGINT NOT NULL DEFAULT 1
    REFERENCES users(id);

CREATE INDEX IF NOT EXISTS idx_papers_user_created
    ON papers(user_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_tasks_user_state
    ON tasks(user_id, state, created_at);
CREATE INDEX IF NOT EXISTS idx_chat_user_thread
    ON chat_messages(user_id, thread_key, id);
