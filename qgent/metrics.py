from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

HTTP_REQUESTS = Counter(
    "qgent_http_requests_total",
    "HTTP requests by method, matched route and status.",
    ["method", "path", "status"],
)
HTTP_LATENCY = Histogram(
    "qgent_http_request_duration_seconds",
    "HTTP request duration by method and matched route.",
    ["method", "path"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)
TASKS_ENQUEUED = Counter(
    "qgent_tasks_enqueued_total", "Tasks written to the durable queue.", ["kind"]
)
TASKS_FINISHED = Counter(
    "qgent_tasks_finished_total", "Tasks that reached a terminal state.", ["kind", "state"]
)
TASKS_QUEUE_DEPTH = Gauge(
    "qgent_tasks_queue_depth", "Tasks currently waiting in the queue."
)
UPLOADS = Counter("qgent_uploads_total", "Upload outcomes.", ["result"])

LLM_CALLS = Counter(
    "qgent_llm_calls_total", "Successful LLM calls by stage.", ["stage"]
)
LLM_TOKENS = Counter(
    "qgent_llm_tokens_total", "LLM tokens by stage and kind.", ["stage", "kind"]
)
LLM_COST = Counter(
    "qgent_llm_cost_total", "Estimated LLM cost by stage.", ["stage"]
)


def render() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
