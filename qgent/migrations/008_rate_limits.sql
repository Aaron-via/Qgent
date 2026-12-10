-- Fixed-window counters shared by every API process. The in-memory limiter is
-- enough for one process; with `uvicorn --workers N` each process would keep
-- its own window and the effective limit would be N times the configured one.
-- Enable with RATE_LIMIT_BACKEND=postgres.

CREATE TABLE IF NOT EXISTS rate_limits (
    bucket       TEXT NOT NULL,
    key          TEXT NOT NULL,
    window_start TIMESTAMPTZ NOT NULL,
    count        INTEGER NOT NULL,
    PRIMARY KEY (bucket, key, window_start)
);

CREATE INDEX IF NOT EXISTS idx_rate_limits_window
    ON rate_limits (window_start);