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
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_llm_calls_user_day
    ON llm_calls(user_id, created_at);

INSERT INTO llm_budget (key, window_start, count)
VALUES ('global', NOW(), 0)
ON CONFLICT (key) DO NOTHING;
