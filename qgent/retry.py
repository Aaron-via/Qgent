from __future__ import annotations

import random


def retry_after_seconds(headers) -> float | None:
    """Parse an integer/float Retry-After header; HTTP-date is ignored."""
    if not headers:
        return None
    try:
        value = headers.get("Retry-After")
    except AttributeError:
        return None
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def delay_for(
    attempt: int,
    *,
    cap: float = 8.0,
    retry_after: float | None = None,
    jitter: float = 0.25,
) -> float:
    """Exponential backoff with jitter, optionally raised by Retry-After."""
    delay = min(2 ** max(0, int(attempt)), cap)
    if retry_after is not None:
        delay = max(delay, min(float(retry_after), 30.0))
    return delay + random.uniform(0.0, delay * max(0.0, jitter))
