from __future__ import annotations

import time
from typing import Any

from . import metrics
from .db import Database
from .logging import log


class QuotaExceeded(RuntimeError):
    """The user's daily token budget is gone."""


def usage_tokens(usage: Any) -> tuple[int, int, int]:
    """(prompt, completion, total) from either OpenAI or DashScope usage."""
    if usage is None:
        return 0, 0, 0

    def value(name: str) -> int:
        raw = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        try:
            return max(0, int(raw or 0))
        except (TypeError, ValueError):
            return 0

    prompt = value("prompt_tokens") or value("input_tokens")
    completion = value("completion_tokens") or value("output_tokens")
    total = value("total_tokens") or (prompt + completion)
    return prompt, completion, total


def estimate_cost(
    prompt: int,
    completion: int,
    input_per_million: float,
    output_per_million: float,
) -> float:
    return (
        prompt / 1_000_000 * max(0.0, input_per_million)
        + completion / 1_000_000 * max(0.0, output_per_million)
    )


class UsageLedger:
    """Append one row per successful model call."""

    def __init__(
        self,
        db: Database,
        user_id: int,
        stage: str,
        input_per_million: float = 0.0,
        output_per_million: float = 0.0,
    ) -> None:
        self.db = db
        self.user_id = user_id
        self.stage = stage
        self.input_per_million = input_per_million
        self.output_per_million = output_per_million

    def record(self, model: str | None, usage: Any) -> None:
        prompt, completion, total = usage_tokens(usage)
        if total <= 0 and prompt <= 0 and completion <= 0:
            return
        cost = estimate_cost(
            prompt, completion, self.input_per_million, self.output_per_million
        )
        metrics.LLM_CALLS.labels(self.stage).inc()
        metrics.LLM_TOKENS.labels(self.stage, "prompt").inc(prompt)
        metrics.LLM_TOKENS.labels(self.stage, "completion").inc(completion)
        if cost:
            metrics.LLM_COST.labels(self.stage).inc(cost)
        try:
            with self.db.write() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO llm_calls
                        (user_id, stage, model, prompt_tokens,
                         completion_tokens, total_tokens, cost)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        self.user_id,
                        self.stage,
                        model,
                        prompt,
                        completion,
                        total,
                        cost,
                    ),
                )
        except Exception as exc:
            # A paid answer must not fail because the ledger write failed.
            log().warning("could not record llm usage: %s", exc)


class LLMLimiter:
    """Global requests-per-minute window shared by every process.

    The row lock serialises callers; a caller that finds the window full waits
    outside the transaction, so it does not pin a connection or a row lock
    while sleeping.
    """

    def __init__(
        self,
        db: Database,
        limit: int,
        window_seconds: int = 60,
        key: str = "global",
    ) -> None:
        self.db = db
        self.limit = max(0, int(limit))
        self.window = max(1, int(window_seconds))
        self.key = key

    def acquire(self) -> None:
        if self.limit <= 0:
            return

        while True:
            sleep_for = 0.0
            with self.db.write() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT window_start, count,
                           EXTRACT(EPOCH FROM (NOW() - window_start)) AS age
                      FROM llm_budget
                     WHERE key = %s
                     FOR UPDATE
                    """,
                    (self.key,),
                )
                row = cur.fetchone()
                if row is None:
                    cur.execute(
                        "INSERT INTO llm_budget (key, window_start, count)"
                        " VALUES (%s, NOW(), 1)",
                        (self.key,),
                    )
                else:
                    _start, count, age = row
                    age = float(age or 0)
                    if age >= self.window:
                        cur.execute(
                            "UPDATE llm_budget SET window_start = NOW(), count = 1"
                            " WHERE key = %s",
                            (self.key,),
                        )
                    elif int(count) >= self.limit:
                        sleep_for = max(0.1, self.window - age)
                    else:
                        cur.execute(
                            "UPDATE llm_budget SET count = count + 1"
                            " WHERE key = %s",
                            (self.key,),
                        )

            if sleep_for > 0:
                # Check again at least every few seconds so a restart/window
                # reset is visible to a waiter.
                time.sleep(min(sleep_for, 5.0))
                continue
            return


def daily_usage(db: Database, user_id: int) -> tuple[int, float, int]:
    """(tokens, estimated cost, calls) for the current natural day."""
    with db.read() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT coalesce(sum(total_tokens), 0),"
            "       coalesce(sum(cost), 0),"
            "       count(*)"
            "  FROM llm_calls"
            " WHERE user_id = %s AND created_at >= date_trunc('day', NOW())",
            (user_id,),
        )
        row = cur.fetchone()
    if not row:
        return 0, 0.0, 0
    return int(row[0] or 0), float(row[1] or 0), int(row[2] or 0)


def daily_tokens_used(db: Database, user_id: int) -> int:
    return daily_usage(db, user_id)[0]


def check_daily_quota(db: Database, user_id: int, limit: int) -> None:
    if limit <= 0:
        return
    used = daily_tokens_used(db, user_id)
    if used >= limit:
        raise QuotaExceeded(
            f"今日 token 配额已用完（{used}/{limit}）；明天再试或联系管理员"
        )
