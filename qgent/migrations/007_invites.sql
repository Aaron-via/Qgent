-- Scoped registration invites. A row can be single-use (max_uses = 1), bound
-- to one email, and can expire. The global REGISTRATION_INVITE_CODE from the
-- environment keeps working as a master switch for bootstrap.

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