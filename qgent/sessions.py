from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from psycopg2.extras import Json

import chat_agent as ca

from .config import Settings
from .db import Database
from .llm import LLMLimiter, UsageLedger, check_daily_quota
from .logging import log


class SessionUnavailable(RuntimeError):
    """The server is missing a model key and cannot build an agent."""


def thread_key(user_id: int, paper_id: int | None) -> str:
    scope = "multi" if paper_id is None else f"paper:{paper_id}"
    return f"u{user_id}:{scope}"


def _data_version(db: Database, user_id: int) -> int:
    with db.read() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT value FROM qgent_state WHERE key = %s",
            (f"data_version:{user_id}",),
        )
        row = cur.fetchone()
    return int(row[0]) if row else 0


def load_history(
    db: Database, user_id: int, key: str, rounds: int
) -> list[dict[str, str]]:
    """The last `rounds` user/assistant pairs, oldest first."""
    limit = max(0, rounds) * 2
    if not limit:
        return []
    with db.read() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT role, content FROM chat_messages"
            " WHERE user_id = %s AND thread_key = %s ORDER BY id DESC LIMIT %s",
            (user_id, key, limit),
        )
        rows = cur.fetchall()
    return [{"role": role, "content": content} for role, content in reversed(rows)]


class ChatSession:
    """One scope's agent: its own read-only connection, client and history.

    History lives in `chat_messages`, not only in this object. That is what
    lets a follow-up question land on a different worker after a restart and
    still resolve "and on the test set?".
    """

    def __init__(
        self,
        user_id: int,
        paper_id: int | None,
        settings: Settings,
        db: Database,
    ) -> None:
        if not settings.llm_key:
            raise SessionUnavailable("服务端未配置 LLM_API_KEY（见 .env）")

        self.user_id = user_id
        self.paper_id = paper_id
        self.key = thread_key(user_id, paper_id)
        self.settings = settings
        self.db = db
        self.lock = threading.Lock()
        self.conn = ca.connect_readonly(settings.database_url)
        try:
            if paper_id is None:
                library, counts, chunk_types = ca.library_context(
                    self.conn, user_id
                )
                self.title = "多篇全局（我的论文库）"
                system_prompt = ca.build_multi_system_prompt(
                    library, counts, chunk_types
                )
                max_steps = ca.DEFAULT_MULTI_MAX_STEPS
            else:
                title, counts, chunk_types = ca.paper_context(
                    self.conn, paper_id, user_id
                )
                self.title = title
                system_prompt = ca.build_system_prompt(
                    paper_id, title, counts, chunk_types
                )
                max_steps = ca.DEFAULT_MAX_STEPS

            limiter = LLMLimiter(db, settings.llm_requests_per_minute)
            ledger = UsageLedger(
                db,
                user_id,
                "chat",
                settings.llm_input_cost_per_million,
                settings.llm_output_cost_per_million,
            )

            def before_request() -> None:
                limiter.acquire()
                check_daily_quota(
                    db, user_id, settings.max_daily_tokens_per_user
                )

            def on_usage(usage: Any) -> None:
                ledger.record(settings.llm_model, usage)

            self.agent = ca.Agent(
                client=ca.ChatClient(
                    base_url=settings.llm_base_url,
                    api_key=settings.llm_key,
                    model=settings.llm_model,
                    timeout=ca.DEFAULT_TIMEOUT,
                    max_retries=ca.DEFAULT_MAX_RETRIES,
                    max_tokens=ca.DEFAULT_MAX_TOKENS,
                    temperature=ca.DEFAULT_TEMPERATURE,
                    # Hybrid-reasoning models do not serve non-streaming tool
                    # calls with thinking on.
                    enable_thinking=False,
                    before_request=before_request,
                    on_usage=on_usage,
                ),
                toolbox=ca.ToolBox(
                    conn=self.conn,
                    embedder=ca.Embedder(
                        model=settings.embedding_model,
                        api_key=settings.embedding_key,
                        max_chars=ca.DEFAULT_EMBED_MAX_CHARS,
                        dimension=ca.DEFAULT_DIMENSION,
                    ),
                    paper_id=paper_id,
                    top_k=ca.DEFAULT_TOP_K,
                    max_rows=ca.DEFAULT_SQL_ROWS,
                    max_cell_chars=ca.DEFAULT_CELL_CHARS,
                    user_id=user_id,
                ),
                system_prompt=system_prompt,
                max_steps=max_steps,
                history_rounds=settings.history_rounds,
                verify_evidence=True,
            )

            # Inside the try: a history query that fails must close the
            # connection, not leak it until GC.
            self.agent.history.extend(
                load_history(db, user_id, self.key, settings.history_rounds)
            )
        except Exception:
            self.conn.close()
            raise

    def _persist(
        self, question: str, reply: str, citations: list[dict[str, Any]]
    ) -> None:
        try:
            with self.db.write() as conn, conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO chat_messages (user_id, thread_key, role, content)"
                    " VALUES (%s, %s, 'user', %s)",
                    (self.user_id, self.key, question),
                )
                cur.execute(
                    "INSERT INTO chat_messages"
                    " (user_id, thread_key, role, content, citations)"
                    " VALUES (%s, %s, 'assistant', %s, %s)",
                    (self.user_id, self.key, reply, Json(citations)),
                )
        except Exception as exc:
            # A paid answer must not be lost because history could not be
            # written; the next question just loses this round's context.
            log().warning("could not persist chat history: %s", exc)

    def ask(
        self,
        message: str,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            # The per-process lock is not enough once there are two API
            # workers. The advisory lock serialises one thread across every
            # process. It runs on the session's own read-only, autocommit
            # connection: advisory locks are not data writes, and using it
            # here avoids taking a pool connection for the whole model call.
            lock_name = f"qgent:chat:{self.key}"
            with self.conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_lock(hashtext(%s))", (lock_name,))
            try:
                reply = self.agent.ask(message, on_event=on_event)
                citations = self.agent.last_citations
                # Persist before releasing the lock: the next question, in
                # this or another worker, must see this round's history.
                self._persist(message, reply, citations)
            finally:
                try:
                    with self.conn.cursor() as cur:
                        cur.execute(
                            "SELECT pg_advisory_unlock(hashtext(%s))", (lock_name,)
                        )
                except Exception:
                    pass

            return {
                "reply": reply,
                "citations": citations,
                "sources": self.agent.last_sources,
            }

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


class SessionManager:
    """LRU cache of ChatSession objects, invalidated across processes.

    `data_version` is bumped by the worker after every import or repair. The
    manager compares it before serving, so a session built before the import
    cannot keep answering from stale row counts.
    """

    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        self._sessions: dict[tuple[int, int | None], ChatSession] = {}
        self._lock = threading.Lock()
        self._versions: dict[int, int] = {}

    def get(self, user_id: int, paper_id: int | None) -> ChatSession:
        current = _data_version(self.db, user_id)
        with self._lock:
            if self._versions.get(user_id, -1) != current:
                stale = [
                    session
                    for (owner, _), session in self._sessions.items()
                    if owner == user_id
                ]
                for key in [
                    key for key in self._sessions if key[0] == user_id
                ]:
                    self._sessions.pop(key, None)
                self._versions[user_id] = current
                for session in stale:
                    with session.lock:
                        session.close()

            key = (user_id, paper_id)
            session = self._sessions.pop(key, None)
            if session is None:
                session = ChatSession(user_id, paper_id, self.settings, self.db)
            while len(self._sessions) >= self.settings.max_sessions:
                oldest = next(iter(self._sessions))
                self._sessions.pop(oldest).close()
            self._sessions[key] = session
            return session

    def drop(self, user_id: int, paper_id: int | None) -> None:
        with self._lock:
            session = self._sessions.pop((user_id, paper_id), None)
        if session is None:
            return
        with session.lock:
            session.close()

    def drop_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            with session.lock:
                session.close()

    def close(self) -> None:
        self.drop_all()
