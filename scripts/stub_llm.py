#!/usr/bin/env python3
"""A fixed OpenAI-compatible chat endpoint for load tests.

    python scripts/stub_llm.py --port 8799

It returns one assistant message with a small usage block and never calls a
real model. Point the API at it with:

    LLM_BASE_URL=http://127.0.0.1:8799/v1 LLM_API_KEY=stub
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    delay = 0.0

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0") or 0)
        self.rfile.read(length)
        if self.delay:
            time.sleep(self.delay)
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "STUB ANSWER",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Stub LLM endpoint")
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--delay", type=float, default=0.0)
    args = parser.parse_args()
    Handler.delay = max(0.0, args.delay)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"stub LLM on http://127.0.0.1:{args.port}/v1 (delay={Handler.delay}s)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
