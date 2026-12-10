from __future__ import annotations

import argparse
import signal
import threading
import time

from .config import Settings, get_settings
from .db import Database, DatabaseUnavailable
from .ingest import run_task
from .logging import configure, log, request_id_var
from .security import DbRateLimiter
from .tasks import TaskRepo


def run_loop(
    db: Database,
    settings: Settings,
    stop: threading.Event,
    *,
    once: bool = False,
) -> None:
    """Claim durable tasks and run them, one at a time.

    The queue itself is safe for several workers. Ingest/repair is serialised
    per user by a Postgres advisory lock: one task per user at a time, but
    different users may run on different worker processes. `parse_pdf.py
    --only <stem>` keeps each task on its own PDF.
    """
    repo = TaskRepo(db)
    log().info("ingest worker started (poll=%.1fs)", settings.worker_poll_seconds)

    last_reap = 0.0
    while not stop.is_set():
        # A running task heartbeats every 30s, so ten minutes of silence
        # means its worker is gone. This has to run periodically, not only at
        # startup: a task stranded by a crash right before the restart still
        # has a fresh timestamp when the replacement worker starts.
        now = time.monotonic()
        if now - last_reap >= 60:
            try:
                stale = repo.requeue_stale(max_age_minutes=10)
                if stale:
                    log().info("requeued %s stale task(s)", stale)
                if settings.rate_limit_backend == "postgres":
                    # Counters for keys that stopped being used would
                    # otherwise stay forever.
                    removed = DbRateLimiter(db).prune()
                    if removed:
                        log().info("pruned %s rate-limit row(s)", removed)
            except DatabaseUnavailable as exc:
                log().warning("worker could not inspect the queue: %s", exc)
            except Exception:
                # A psycopg2 error the Database wrapper did not classify must
                # not kill the only worker. Log it and try again next minute.
                log().exception("worker could not reap stale tasks")
            last_reap = now

        try:
            task = repo.claim_next()
        except DatabaseUnavailable as exc:
            log().warning("worker: %s", exc)
            if once:
                return
            stop.wait(settings.worker_poll_seconds)
            continue
        except Exception:
            log().exception("worker could not claim a task")
            if once:
                return
            stop.wait(settings.worker_poll_seconds)
            continue

        if task is None:
            if once:
                return
            stop.wait(settings.worker_poll_seconds)
            continue

        token = request_id_var.set(task["task_id"][:12])
        try:
            log().info("claimed %s task %s", task["kind"], task["task_id"])
            if not run_task(
                repo=repo,
                task=task,
                settings=settings,
                db=db,
                sessions=None,
            ):
                stop.wait(settings.worker_poll_seconds)
        except Exception:
            log().exception("task %s crashed", task["task_id"])
            try:
                repo.fail(task["task_id"], "worker 异常退出，请查看日志")
            except Exception:
                pass
        finally:
            request_id_var.reset(token)

        if once:
            return


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qgent durable ingest worker")
    parser.add_argument("--once", action="store_true", help="process one task then exit")
    parser.add_argument("--poll", type=float, default=None, help="idle poll interval (s)")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.poll is not None:
        settings.worker_poll_seconds = max(0.1, args.poll)
    configure(settings.log_level, settings.log_json)

    # The worker needs a few connections concurrently: the task row, the log
    # flush and the 30s heartbeat all touch the database while a stage runs.
    db = Database(
        settings.database_url,
        minconn=1,
        maxconn=max(4, settings.db_pool_min),
    )
    stop = threading.Event()

    def _stop(signum, frame) -> None:  # noqa: ARG001
        log().info("worker received signal %s, finishing current task", signum)
        stop.set()

    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, _stop)
            except (ValueError, OSError):
                pass

    try:
        run_loop(db, settings, stop, once=args.once)
    finally:
        db.close()
        log().info("worker stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
