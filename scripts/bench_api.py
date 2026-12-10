#!/usr/bin/env python3
"""A dependency-free read-path benchmark.

Examples:
    python scripts/bench_api.py
    python scripts/bench_api.py --url http://127.0.0.1:8000/api/papers \
        --requests 200 --concurrency 10
    python scripts/bench_api.py --cookie "qgent_session=..."

It measures HTTP latency only (urllib opens a connection per request). For
chat/LLM load, stub the model first -- this script must never spend API
credit. Report p50/p95/p99 and requests per second; compare before/after a
change instead of quoting a single number.
"""

from __future__ import annotations

import argparse
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def one(url: str, cookie: str | None) -> tuple[float, int]:
    headers = {"Cookie": cookie} if cookie else {}
    request = urllib.request.Request(url, headers=headers)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
            return time.perf_counter() - started, response.status
    except Exception:
        return time.perf_counter() - started, 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Qgent read-path benchmark")
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/papers")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--cookie", default=None)
    args = parser.parse_args()

    # Warm the pool / page cache without counting it.
    one(args.url, args.cookie)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        results = list(
            pool.map(
                lambda _: one(args.url, args.cookie),
                range(max(1, args.requests)),
            )
        )
    elapsed = time.perf_counter() - started

    latencies = sorted(ms for ms, _ in results)
    errors = sum(1 for _, status in results if status != 200)

    def pct(percent: float) -> float:
        index = min(len(latencies) - 1, int(len(latencies) * percent))
        return latencies[index] * 1000

    print(f"url          : {args.url}")
    print(f"requests     : {len(results)}  concurrency: {args.concurrency}")
    print(f"errors       : {errors}")
    print(f"elapsed      : {elapsed:.2f}s  rps: {len(results) / elapsed:.1f}")
    print(f"p50 / p95/p99: {pct(0.50):.1f} / {pct(0.95):.1f} / {pct(0.99):.1f} ms")
    print(f"mean         : {statistics.mean(latencies) * 1000:.1f} ms")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
