#!/usr/bin/env python3
"""Concurrent /api/chat load test against a stubbed model.

Start scripts/stub_llm.py and a second API instance pointed at it, then:

    python scripts/load_chat.py \
      --url http://127.0.0.1:8013/api/chat \
      --requests 100 --concurrency 8 \
      --paper-ids 4,5,6,7,8,9,10,11,12,13,14

No real model is called as long as the API's LLM_BASE_URL points at the
stub. Use distinct paper ids so the per-paper session lock does not serialise
the whole test.

The test instance also needs a high CHAT_RATE_LIMIT (the default 20/min would
429 after twenty requests) and LLM_REQUESTS_PER_MINUTE=0 (the default global
budget would otherwise throttle the run).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def one(url: str, paper_id: int, cookie: str | None) -> tuple[float, int]:
    payload = json.dumps(
        {"paper_id": paper_id, "message": "load test question"}
    ).encode()
    headers = {"Content-Type": "application/json"}
    if cookie:
        headers["Cookie"] = cookie
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            response.read()
            return time.perf_counter() - started, response.status
    except Exception:
        return time.perf_counter() - started, 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Qgent chat load test")
    parser.add_argument("--url", default="http://127.0.0.1:8013/api/chat")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--paper-ids", default="4,5,6,7,8,9,10,11,12,13,14")
    parser.add_argument("--cookie", default=None)
    args = parser.parse_args()

    paper_ids = [int(item) for item in args.paper_ids.split(",") if item.strip()]
    if not paper_ids:
        raise SystemExit("no paper ids")
    if args.cookie:
        one(args.url, paper_ids[0], args.cookie)  # warm a session

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        results = list(
            pool.map(
                lambda index: one(
                    args.url, paper_ids[index % len(paper_ids)], args.cookie
                ),
                range(max(1, args.requests)),
            )
        )
    elapsed = time.perf_counter() - started

    latencies = sorted(seconds for seconds, _ in results)
    errors = sum(1 for _, status in results if status != 200)

    def pct(percent: float) -> float:
        index = min(len(latencies) - 1, int(len(latencies) * percent))
        return latencies[index] * 1000

    print(f"url          : {args.url}")
    print(f"requests     : {len(results)}  concurrency: {args.concurrency}")
    print(f"papers       : {len(paper_ids)}")
    print(f"errors       : {errors}")
    print(f"elapsed      : {elapsed:.2f}s  rps: {len(results) / elapsed:.1f}")
    print(f"p50 / p95/p99: {pct(0.50):.1f} / {pct(0.95):.1f} / {pct(0.99):.1f} ms")
    print(f"mean         : {statistics.mean(latencies) * 1000:.1f} ms")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
