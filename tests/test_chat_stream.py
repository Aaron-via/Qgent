"""SSE plumbing for /api/chat/stream.

The real agent needs a database and a model, so these tests replace the
session manager: what is under test is the event protocol, the terminal
events, and the error mapping.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

import chat_agent as ca
from qgent.api import create_app
from qgent.config import Settings


def make_client(**overrides) -> TestClient:
    values = {
        "_env_file": None,
        "database_url": "postgresql://unused:unused@127.0.0.1:1/unused",
        "auto_migrate": False,
        "embed_worker": False,
        "multi_tenant": False,
        "secret_key": "stream-test-secret",
    }
    values.update(overrides)
    return TestClient(
        create_app(Settings(**values)), raise_server_exceptions=False
    )


class FakeSessions:
    def __init__(self, session) -> None:
        self.session = session
        self.dropped: list[tuple[int, int | None]] = []

    def get(self, user_id: int, paper_id: int | None):
        return self.session

    def drop(self, user_id: int, paper_id: int | None) -> None:
        self.dropped.append((user_id, paper_id))

    def close(self) -> None:
        pass


class StreamingSession:
    def ask(self, message, on_event=None):
        on_event("step", {"step": 1, "max_steps": 2})
        on_event("delta", {"step": 1, "text": "he"})
        on_event("tool", {"name": "execute_sql", "arguments": "{}"})
        on_event("tool_result", {"name": "execute_sql", "preview": "ok"})
        on_event("delta", {"step": 2, "text": "llo"})
        return {
            "reply": "hello",
            "citations": [{"paper_id": 1, "title": "Attention"}],
            "sources": [
                {
                    "paper_id": 1,
                    "title": "Attention",
                    "evidence_path": "Section: 4.1, Block Index: 1",
                    "snippet": "BLEU 28.4",
                    "tool": "execute_sql",
                }
            ],
        }


class FailingSession:
    def ask(self, message, on_event=None):
        raise ca.ChatError("model down")


def parse_events(body: str) -> list[dict]:
    events = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


def test_stream_emits_progress_and_a_final_event() -> None:
    with make_client() as client:
        client.app.state.sessions = FakeSessions(StreamingSession())
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"paper_id": 1, "message": "hi"},
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith(
                "text/event-stream"
            )
            body = "".join(response.iter_text())

    events = parse_events(body)
    kinds = [event["type"] for event in events]
    assert kinds == [
        "step",
        "delta",
        "tool",
        "tool_result",
        "delta",
        "final",
    ]
    assert "".join(
        event["text"] for event in events if event["type"] == "delta"
    ) == "hello"
    final = events[-1]
    assert final["reply"] == "hello"
    assert final["citations"] == [{"paper_id": 1, "title": "Attention"}]
    assert final["sources"][0]["evidence_path"] == "Section: 4.1, Block Index: 1"


def test_stream_maps_chat_errors_to_an_error_event() -> None:
    with make_client() as client:
        client.app.state.sessions = FakeSessions(FailingSession())
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"paper_id": 1, "message": "hi"},
        ) as response:
            body = "".join(response.iter_text())

    events = parse_events(body)
    assert events[-1]["type"] == "error"
    assert events[-1]["status"] == 502
    assert "模型调用失败" in events[-1]["detail"]


def test_stream_rejects_an_empty_message() -> None:
    with make_client() as client:
        response = client.post(
            "/api/chat/stream", json={"paper_id": 1, "message": "   "}
        )
    assert response.status_code == 400