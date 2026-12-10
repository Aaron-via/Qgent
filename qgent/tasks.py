from __future__ import annotations

import uuid
from typing import Any

from psycopg2.extras import Json, RealDictCursor

from . import metrics
from .db import Database

# Columns a running task may update. Everything else is either immutable or
# derived, and an allowlist is what keeps `update(**fields)` from becoming an
# injection point if a caller ever passes a key straight from JSON.
_UPDATABLE = frozenset({"state", "stage", "paper_id", "title", "message", "error", "payload"})


def _as_uuid(value: str | uuid.UUID) -> str | None:
    """Normalise an id to the canonical string form.

    psycopg2 does not adapt `uuid.UUID` unless register_uuid() has been called;
    passing the canonical string lets PostgreSQL cast it to the UUID column,
    which is one less piece of global state to remember.
    """
    try:
        return str(value if isinstance(value, uuid.UUID) else uuid.UUID(str(value)))
    except (ValueError, AttributeError, TypeError):
        return None


class TaskRepo:
    """The durable task queue used by the API and the worker.

    A task is two things at once: the row `SKIP LOCKED` hands to a worker, and
    the status object the browser polls. `to_public` is the only place the two
    shapes meet.
    """

    def __init__(self, db: Database, log_tail: int = 40) -> None:
        self.db = db
        self.log_tail = log_tail

    # -- enqueue ----------------------------------------------------------
    def enqueue(
        self,
        *,
        kind: str,
        filename: str,
        stem: str,
        sha256: str = "",
        paper_id: int | None = None,
        title: str | None = None,
        state: str = "queued",
        stage: str = "queued",
        message: str = "已保存，等待后台处理…",
        user_id: int = 1,
        storage_prefix: str = "",
    ) -> str:
        task_id = uuid.uuid4()
        payload = {
            "stem": stem,
            "sha256": sha256,
            "storage_prefix": storage_prefix,
        }
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO tasks
                    (id, user_id, kind, state, stage, filename, paper_id,
                     title, message, payload)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(task_id),
                    user_id,
                    kind,
                    state,
                    stage,
                    filename,
                    paper_id,
                    title,
                    message,
                    Json(payload),
                ),
            )
        metrics.TASKS_ENQUEUED.labels(kind).inc()
        return str(task_id)

    def enqueue_done(self, **kwargs: Any) -> str:
        """A task that needs no work -- used when an upload is a duplicate."""
        kwargs.setdefault("state", "done")
        kwargs.setdefault("stage", "done")
        return self.enqueue(**kwargs)

    # -- read -------------------------------------------------------------
    def _row(self, row: Any) -> dict[str, Any]:
        payload = row.get("payload") or {}
        if not isinstance(payload, dict):
            payload = {}
        return {
            "task_id": str(row["id"]),
            "user_id": int(row["user_id"]),
            "kind": row["kind"],
            "state": row["state"],
            "stage": row["stage"],
            "filename": row["filename"],
            "paper_id": row["paper_id"],
            "title": row["title"],
            "message": row["message"] or "",
            "error": row["error"],
            "log": list(row["log_tail"] or []),
            "payload": payload,
            "cancel_requested": bool(row.get("cancel_requested", False)),
        }

    @staticmethod
    def to_public(task: dict[str, Any]) -> dict[str, Any]:
        state = task["state"]
        return {
            "task_id": task["task_id"],
            "kind": task["kind"],
            "status": "processing" if state in ("queued", "running") else state,
            "stage": task["stage"],
            "filename": task["filename"],
            "message": task["message"],
            "log": task["log"],
            "error": task["error"],
            "paper_id": task["paper_id"],
            "title": task["title"],
        }

    def get(
        self, task_id: str, user_id: int | None = None
    ) -> dict[str, Any] | None:
        uid = _as_uuid(task_id)
        if uid is None:
            return None
        with self.db.read() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            if user_id is None:
                cur.execute("SELECT * FROM tasks WHERE id = %s", (uid,))
            else:
                cur.execute(
                    "SELECT * FROM tasks WHERE id = %s AND user_id = %s",
                    (uid, user_id),
                )
            row = cur.fetchone()
        return self.to_public(self._row(row)) if row else None

    def list_active(
        self, user_id: int | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Queued/running tasks, oldest first, for the UI to rehydrate.

        Task cards live in the browser's memory; without this, closing the
        browser hides a running ingest even though the worker is still on it.
        """
        with self.db.read() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            if user_id is None:
                cur.execute(
                    """
                    SELECT * FROM tasks
                    WHERE state IN ('queued', 'running')
                    ORDER BY created_at
                    LIMIT %s
                    """,
                    (max(1, min(limit, 200)),),
                )
            else:
                cur.execute(
                    """
                    SELECT * FROM tasks
                    WHERE state IN ('queued', 'running')
                      AND user_id = %s
                    ORDER BY created_at
                    LIMIT %s
                    """,
                    (user_id, max(1, min(limit, 200))),
                )
            rows = cur.fetchall()
        return [self.to_public(self._row(row)) for row in rows]

    def message(self, task_id: str) -> str:
        uid = _as_uuid(task_id)
        if uid is None:
            return ""
        with self.db.read() as conn, conn.cursor() as cur:
            cur.execute("SELECT message FROM tasks WHERE id = %s", (uid,))
            row = cur.fetchone()
        return str(row[0]).strip() if row and row[0] else ""

    def active_repair(
        self, paper_id: int, user_id: int | None = None
    ) -> str | None:
        with self.db.read() as conn, conn.cursor() as cur:
            if user_id is None:
                cur.execute(
                    """
                    SELECT id FROM tasks
                    WHERE kind = 'repair' AND paper_id = %s
                      AND state IN ('queued', 'running')
                    ORDER BY created_at LIMIT 1
                    """,
                    (paper_id,),
                )
            else:
                cur.execute(
                    """
                    SELECT id FROM tasks
                    WHERE kind = 'repair' AND paper_id = %s AND user_id = %s
                      AND state IN ('queued', 'running')
                    ORDER BY created_at LIMIT 1
                    """,
                    (paper_id, user_id),
                )
            row = cur.fetchone()
        return str(row[0]) if row else None

    def queue_depth(self) -> int:
        with self.db.read() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM tasks WHERE state = 'queued'")
            return int(cur.fetchone()[0])

    # -- worker -----------------------------------------------------------
    def claim_next(self) -> dict[str, Any] | None:
        with self.db.write() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                WITH next_task AS (
                    SELECT t.id FROM tasks t
                    WHERE t.state = 'queued'
                      -- Per-user serial: a user that already has a running
                      -- task must not be handed a second one. Other users'
                      -- tasks stay eligible, so one busy user cannot starve
                      -- the queue.
                      AND NOT EXISTS (
                          SELECT 1 FROM tasks r
                          WHERE r.user_id = t.user_id
                            AND r.state = 'running'
                      )
                    ORDER BY t.created_at, t.id
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE tasks t
                   SET state = 'running', updated_at = NOW()
                  FROM next_task
                 WHERE t.id = next_task.id
                RETURNING t.*
                """
            )
            row = cur.fetchone()
            if row is not None:
                # Count in the same transaction: asking `queue_depth()` would
                # take a second pool connection while this one is still held.
                cur.execute("SELECT count(*) AS n FROM tasks WHERE state = 'queued'")
                metrics.TASKS_QUEUE_DEPTH.set(int(cur.fetchone()["n"]))
        if row is None:
            return None
        return self._row(row)

    def update(self, task_id: str, **fields: Any) -> None:
        uid = _as_uuid(task_id)
        if uid is None:
            return
        clean = {key: value for key, value in fields.items() if key in _UPDATABLE}
        if not clean:
            return
        assignments = ", ".join(f"{key} = %s" for key in clean)
        values = [
            Json(value) if key == "payload" else value
            for key, value in clean.items()
        ]
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                f"UPDATE tasks SET {assignments}, updated_at = NOW() WHERE id = %s",
                (*values, uid),
            )

    def append_log(self, task_id: str, lines: list[str]) -> None:
        uid = _as_uuid(task_id)
        if uid is None or not lines:
            return
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute("SELECT log_tail FROM tasks WHERE id = %s FOR UPDATE", (uid,))
            row = cur.fetchone()
            if row is None:
                return
            tail = list(row[0] or []) + list(lines)
            tail = tail[-self.log_tail :]
            last = next(
                (line.strip() for line in reversed(lines) if line.strip()), None
            )
            if last is None:
                cur.execute(
                    "UPDATE tasks SET log_tail = %s, updated_at = NOW() WHERE id = %s",
                    (tail, uid),
                )
            else:
                cur.execute(
                    "UPDATE tasks SET log_tail = %s, message = %s, updated_at = NOW()"
                    " WHERE id = %s",
                    (tail, last, uid),
                )

    def finish(
        self,
        task_id: str,
        *,
        state: str,
        stage: str,
        paper_id: int | None = None,
        title: str | None = None,
        message: str | None = None,
    ) -> None:
        uid = _as_uuid(task_id)
        if uid is None:
            return
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE tasks
                   SET state = %s, stage = %s, paper_id = %s, title = %s,
                       message = %s, updated_at = NOW()
                 WHERE id = %s
                RETURNING kind
                """,
                (state, stage, paper_id, title, message, uid),
            )
            row = cur.fetchone()
        if row:
            metrics.TASKS_FINISHED.labels(row[0], state).inc()

    def fail(self, task_id: str, error: str) -> None:
        uid = _as_uuid(task_id)
        if uid is None:
            return
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE tasks
                   SET state = 'failed', stage = 'failed', error = %s,
                       message = %s, updated_at = NOW()
                 WHERE id = %s
                RETURNING kind
                """,
                (error, error, uid),
            )
            row = cur.fetchone()
        if row:
            metrics.TASKS_FINISHED.labels(row[0], "failed").inc()

    def requeue(self, task_id: str, message: str) -> None:
        uid = _as_uuid(task_id)
        if uid is None:
            return
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE tasks
                   SET state = 'queued', stage = 'queued', message = %s,
                       updated_at = NOW()
                 WHERE id = %s AND state = 'running'
                """,
                (message, uid),
            )

    def touch(self, task_id: str) -> None:
        """Heartbeat. A running task that stops touching its row is presumed
        dead and requeued by the next worker."""
        uid = _as_uuid(task_id)
        if uid is None:
            return
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE tasks SET updated_at = NOW() WHERE id = %s AND state = 'running'",
                (uid,),
            )

    # -- cancellation -----------------------------------------------------
    def cancel_queued(
        self, task_id: str, user_id: int | None = None
    ) -> dict[str, Any] | None:
        """Delete a still-queued ingest task and return its payload.

        Deleting the row atomically is what stops a worker from claiming it:
        `claim_next` only selects `state = 'queued'`, and this row no longer
        exists. Only ingest tasks are cancellable -- deleting the files of a
        repair would damage the paper it belongs to.
        """
        uid = _as_uuid(task_id)
        if uid is None:
            return None
        with self.db.write() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            if user_id is None:
                cur.execute(
                    """
                    DELETE FROM tasks
                     WHERE id = %s AND kind = 'ingest' AND state = 'queued'
                    RETURNING payload
                    """,
                    (uid,),
                )
            else:
                cur.execute(
                    """
                    DELETE FROM tasks
                     WHERE id = %s AND user_id = %s
                       AND kind = 'ingest' AND state = 'queued'
                    RETURNING payload
                    """,
                    (uid, user_id),
                )
            row = cur.fetchone()
        if row is None:
            return None
        payload = row["payload"] or {}
        return payload if isinstance(payload, dict) else {}

    def request_running_cancel(
        self, task_id: str, user_id: int | None = None
    ) -> dict[str, Any] | None:
        """Flag a running ingest in its parse phase for cooperative cancel."""
        uid = _as_uuid(task_id)
        if uid is None:
            return None
        with self.db.write() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            if user_id is None:
                cur.execute(
                    """
                    UPDATE tasks
                       SET cancel_requested = TRUE,
                           message = '正在终止，等待解析进程退出…',
                           updated_at = NOW()
                     WHERE id = %s AND kind = 'ingest' AND state = 'running'
                       AND stage IN ('queued', 'parsing', 'extracting')
                    RETURNING payload
                    """,
                    (uid,),
                )
            else:
                cur.execute(
                    """
                    UPDATE tasks
                       SET cancel_requested = TRUE,
                           message = '正在终止，等待解析进程退出…',
                           updated_at = NOW()
                     WHERE id = %s AND user_id = %s
                       AND kind = 'ingest' AND state = 'running'
                       AND stage IN ('queued', 'parsing', 'extracting')
                    RETURNING payload
                    """,
                    (uid, user_id),
                )
            row = cur.fetchone()
        if row is None:
            return None
        payload = row["payload"] or {}
        return payload if isinstance(payload, dict) else {}

    def is_cancel_requested(self, task_id: str) -> bool:
        """True when the worker must stop. A missing row also means stop:
        the API deletes a queued task outright, and the worker must not
        recreate its artefacts."""
        uid = _as_uuid(task_id)
        if uid is None:
            return True
        with self.db.read() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT cancel_requested FROM tasks WHERE id = %s", (uid,)
            )
            row = cur.fetchone()
        return row is None or bool(row[0])

    def delete(self, task_id: str) -> None:
        uid = _as_uuid(task_id)
        if uid is None:
            return
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM tasks WHERE id = %s", (uid,))

    def requeue_stale(self, max_age_minutes: int = 120) -> int:
        """Put tasks left `running` by a dead worker back on the queue.

        The age threshold is longer than the extraction timeout on purpose: a
        second worker starting while the first is still inside a 40-minute
        paper must not steal its task.
        """
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE tasks
                   SET state = 'queued', stage = 'queued',
                       message = '上一次运行中断，重新排队…',
                       updated_at = NOW()
                 WHERE state = 'running'
                   AND updated_at < NOW() - make_interval(mins => %s)
                """,
                (max(1, int(max_age_minutes)),),
            )
            return cur.rowcount
