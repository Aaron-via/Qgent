-- Cost is computed at write time from the configured per-million token
-- prices, so a later price change does not rewrite history.
ALTER TABLE llm_calls
    ADD COLUMN IF NOT EXISTS cost NUMERIC(14, 6) NOT NULL DEFAULT 0;
