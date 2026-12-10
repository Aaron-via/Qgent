from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psycopg2

from .config import Settings
from .db import Database
from .logging import log
from .tasks import TaskRepo


class PdfNotFound(LookupError):
    pass


class TaskCancelled(Exception):
    """The user aborted an ingest; the worker must clean up, not fail."""


# --------------------------------------------------------------------------- #
# Shared state
# --------------------------------------------------------------------------- #


def data_version(db: Database) -> int:
    with db.read() as conn, conn.cursor() as cur:
        cur.execute("SELECT value FROM qgent_state WHERE key = 'data_version'")
        row = cur.fetchone()
    return int(row[0]) if row else 0


def bump_data_version(db: Database, user_id: int = 1) -> None:
    """Invalidate every cached agent session, in every process.

    A session's system prompt carries the row counts it read when it was
    built. After an import or a repair those counts are stale, and the API is
    a different process from the worker, so an in-process `drop_session` is
    not enough: the version is the cross-process signal.
    """
    with db.write() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO qgent_state (key, value) VALUES (%s, 1)
            ON CONFLICT (key) DO UPDATE
               SET value = qgent_state.value + 1, updated_at = NOW()
            """,
            (f"data_version:{user_id}",),
        )


# --------------------------------------------------------------------------- #
# Library lookups
# --------------------------------------------------------------------------- #


def tree_title(
    settings: Settings, stem: str, prefix: str = ""
) -> str | None:
    path = settings.user_parsed_dir(prefix) / stem / settings.tree_name
    try:
        with path.open(encoding="utf-8") as fh:
            title = json.load(fh).get("title")
    except (OSError, json.JSONDecodeError):
        return None
    return title if isinstance(title, str) and title.strip() else None


def paper_id_for_title(db: Database, title: str, user_id: int = 1) -> int | None:
    """The paper row this content-tree title produced, if any.

    Both keys are checked: `papers.title` is the model's spelling and
    `content_tree ->> 'title'` is the tree's own, and the two can differ in
    case or normalisation.
    """
    with db.read() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id FROM papers
            WHERE (title = %s OR content_tree ->> 'title' = %s)
              AND user_id = %s
            ORDER BY id LIMIT 1
            """,
            (title, title, user_id),
        )
        row = cur.fetchone()
    return int(row[0]) if row else None


def paper_import_state(
    db: Database, paper_id: int, user_id: int | None = None
) -> tuple[str, int]:
    """The stored paper's status and how many units its last run lost."""
    with db.read() as conn, conn.cursor() as cur:
        if user_id is None:
            cur.execute(
                "SELECT status, extraction_report ->> 'lost_total'"
                " FROM papers WHERE id = %s",
                (paper_id,),
            )
        else:
            cur.execute(
                "SELECT status, extraction_report ->> 'lost_total'"
                " FROM papers WHERE id = %s AND user_id = %s",
                (paper_id, user_id),
            )
        row = cur.fetchone()
    if row is None:
        return "unknown", 0
    try:
        lost = int(row[1])
    except (TypeError, ValueError):
        lost = 0
    return str(row[0] or "unknown"), lost


def find_paper_by_sha(
    db: Database, sha256: str, user_id: int = 1
) -> tuple[int, str] | None:
    if not sha256:
        return None
    with db.read() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id, title FROM papers"
            " WHERE pdf_sha256 = %s AND user_id = %s"
            " ORDER BY id LIMIT 1",
            (sha256, user_id),
        )
        row = cur.fetchone()
    return (int(row[0]), str(row[1])) if row else None


def set_paper_sha(db: Database, paper_id: int, sha256: str) -> None:
    if not sha256:
        return
    with db.write() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE papers SET pdf_sha256 = COALESCE(pdf_sha256, %s) WHERE id = %s",
            (sha256, paper_id),
        )


# --------------------------------------------------------------------------- #
# PDF lookup: papers.id -> the PDF in ./pdfs it came from
# --------------------------------------------------------------------------- #

_INDEX_LOCK = threading.Lock()
_INDEX_CACHE: dict[str, tuple[int, dict[str, str]]] = {}
NON_WORD_RE = re.compile(r"[^0-9a-z一-鿿]+")


def normalise_title(value: str) -> str:
    return NON_WORD_RE.sub("", value.lower())


def invalidate_pdf_index(root: Path | None = None) -> None:
    with _INDEX_LOCK:
        if root is None:
            _INDEX_CACHE.clear()
        else:
            _INDEX_CACHE.pop(str(root), None)


def pdf_stem_index(
    settings: Settings, prefix: str = ""
) -> dict[str, str]:
    """normalised title (and stem) -> stem, cached until parsed/ changes.

    The cache key is the directory mtime, which changes when a new paper's
    directory is created. That makes it safe across processes: the API sees
    an import that happened in the worker without sharing memory with it.
    """
    root = settings.user_parsed_dir(prefix)
    pdf_dir = settings.user_pdf_dir(prefix)
    try:
        stamp = root.stat().st_mtime_ns
    except OSError:
        stamp = 0

    with _INDEX_LOCK:
        cached = _INDEX_CACHE.get(str(root))
        if cached is not None and cached[0] == stamp:
            return cached[1]

        index: dict[str, str] = {}
        for tree_path in sorted(root.glob(f"*/{settings.tree_name}")):
            stem = tree_path.parent.name
            if not (pdf_dir / f"{stem}.pdf").is_file():
                continue
            try:
                with tree_path.open(encoding="utf-8") as fh:
                    title = json.load(fh).get("title")
            except (OSError, json.JSONDecodeError):
                continue
            for key in (title, stem):
                if isinstance(key, str) and key.strip():
                    index.setdefault(normalise_title(key), stem)
        _INDEX_CACHE[str(root)] = (stamp, index)
        return index


def paper_owning_stem(
    settings: Settings,
    db: Database,
    stem: str,
    user_id: int = 1,
    prefix: str = "",
) -> int | None:
    """The paper row whose PDF is this exact upload, if extraction committed.

    A duplicate re-upload gets a `(2)` stem, and the existing paper still
    resolves to the original file, so this returns None for it. A paper whose
    resolved PDF is this stem is one this task created (or the only one that
    can use the file), and deleting its artefacts would break it.
    """
    if not stem:
        return None
    # The tree for this stem may have been written after the cache was built.
    invalidate_pdf_index(settings.user_parsed_dir(prefix))
    title = tree_title(settings, stem, prefix)
    paper_id = paper_id_for_title(db, title, user_id) if title else None
    if paper_id is None:
        return None
    try:
        owned = resolve_pdf(settings, db, paper_id, user_id, prefix).resolve()
    except PdfNotFound:
        return None
    target = (settings.user_pdf_dir(prefix) / f"{stem}.pdf").resolve()
    return paper_id if owned == target else None


def cleanup_ingest_artifacts(
    settings: Settings,
    stem: str,
    db: Database | None = None,
    user_id: int = 1,
    prefix: str = "",
) -> None:
    """Remove everything a cancelled ingest wrote for this stem.

    If extraction committed just before the cancel landed, the paper owns
    this PDF; deleting it would leave a broken paper, so the files stay and
    only the task row is removed.
    """
    if not stem:
        return

    if db is not None:
        owner = paper_owning_stem(settings, db, stem, user_id, prefix)
        if owner is not None:
            log().warning(
                "paper %s depends on %s.pdf; keeping data, removing task only",
                owner,
                stem,
            )
            return

    pdf = settings.user_pdf_dir(prefix) / f"{stem}.pdf"
    try:
        pdf.unlink(missing_ok=True)
    except OSError as exc:
        log().warning("could not delete %s: %s", pdf, exc)
    shutil.rmtree(settings.user_parsed_dir(prefix) / stem, ignore_errors=True)
    shutil.rmtree(settings.user_runs_dir(prefix) / stem, ignore_errors=True)
    invalidate_pdf_index(settings.user_parsed_dir(prefix))


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    """Kill the stage and its children.

    `parse_pdf.py` spawns `mineru-kit`, which on Windows is a grandchild;
    `Popen.kill()` alone would leave it running and burning CPU.
    """
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def resolve_pdf(
    settings: Settings,
    db: Database,
    paper_id: int,
    user_id: int | None = None,
    prefix: str = "",
) -> Path:
    with db.read() as conn, conn.cursor() as cur:
        if user_id is None:
            cur.execute(
                "SELECT title, content_tree->>'title' FROM papers WHERE id = %s",
                (paper_id,),
            )
        else:
            cur.execute(
                "SELECT title, content_tree->>'title' FROM papers"
                " WHERE id = %s AND user_id = %s",
                (paper_id, user_id),
            )
        row = cur.fetchone()
    if row is None:
        raise PdfNotFound(f"papers.id={paper_id} 不存在")

    index = pdf_stem_index(settings, prefix)
    for candidate in (row[1], row[0]):
        if isinstance(candidate, str) and candidate.strip():
            stem = index.get(normalise_title(candidate))
            if stem:
                return settings.user_pdf_dir(prefix) / f"{stem}.pdf"

    raise PdfNotFound(
        f"在 ./pdfs 中找不到《{row[0]}》对应的 PDF 文件"
        "（parsed/ 目录下缺少同名解析结果）"
    )


# --------------------------------------------------------------------------- #
# Subprocess stages
# --------------------------------------------------------------------------- #


def _try_slot(conn, kind: str, index: int) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT pg_try_advisory_lock(hashtext(%s))",
            (f"qgent:slot:{kind}:{index}",),
        )
        return bool(cur.fetchone()[0])


def _acquire_slot(
    db: Database,
    kind: str,
    count: int,
    timeout: int,
    cancel_check: Callable[[], bool] | None = None,
):
    """Hold one of N process-wide slots for a stage.

    Parse is memory-bound; extraction is API-bound. Both caps are global
    across worker processes, so starting more workers cannot turn into
    unbounded MinerU processes or model calls.
    """
    count = max(1, int(count))
    try:
        conn = psycopg2.connect(db.dsn, connect_timeout=5)
    except psycopg2.Error as exc:
        raise RuntimeError(f"无法连接数据库等待{kind}槽: {exc}") from None
    conn.autocommit = True
    deadline = time.monotonic() + max(1, int(timeout))
    try:
        while True:
            if cancel_check is not None and cancel_check():
                raise TaskCancelled()
            for index in range(count):
                if _try_slot(conn, kind, index):
                    return conn
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"等待{kind}并发槽超时（>{timeout}s）"
                )
            time.sleep(0.5)
    except Exception:
        conn.close()
        raise


def _release_slot(conn) -> None:
    try:
        conn.close()
    except Exception:
        pass


def run_stage(
    *,
    repo: TaskRepo,
    task_id: str,
    stage: str,
    script: str,
    argv: list[str],
    timeout: int,
    settings: Settings,
    db: Database,
    slot_kind: str | None = None,
    slot_count: int = 1,
    start_message: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[int, str]:
    """Run one pipeline stage, streaming its output into the task log.

    Log lines are buffered and flushed at most once a second (or every 20
    lines). The old implementation updated an in-memory dict per line; now
    each flush is a database round trip, and a chatty MinerU run would spend
    more time writing logs than parsing. With `slot_kind`, the stage first
    waits for one of the global concurrency slots.
    """
    slot_message = (
        f"排队中：等待{slot_kind}并发槽…"
        if slot_kind
        else (start_message or f"{script} 启动中…")
    )
    repo.update(task_id, stage=stage, message=slot_message)
    slot = None
    if slot_kind is not None:
        slot = _acquire_slot(
            db,
            slot_kind,
            slot_count,
            settings.slot_wait_timeout,
            cancel_check,
        )
        try:
            repo.update(
                task_id,
                stage=stage,
                message=start_message or f"{script} 启动中…",
            )
        except Exception:
            _release_slot(slot)
            raise
    cmd = [sys.executable, str(settings.root / script), *argv]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    popen_kwargs: dict[str, Any] = {}
    if os.name != "nt":
        # A new session gives the stage its own process group, so a cancel can
        # kill parse_pdf.py and mineru-kit together.
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(settings.root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **popen_kwargs,
        )
    except OSError as exc:
        if slot is not None:
            _release_slot(slot)
        raise RuntimeError(f"无法启动 {script}: {exc}") from None

    cancelled = threading.Event()
    watcher_stop = threading.Event()

    def watch_cancel() -> None:
        while not watcher_stop.wait(1.0):
            try:
                if cancel_check is not None and cancel_check():
                    cancelled.set()
                    _kill_tree(proc)
                    return
            except Exception:
                pass

    watcher: threading.Thread | None = None
    if cancel_check is not None:
        watcher = threading.Thread(
            target=watch_cancel, daemon=True, name="qgent-cancel-watch"
        )
        watcher.start()

    deadline = time.monotonic() + timeout
    last_line = ""
    pending: list[str] = []
    last_flush = time.monotonic()

    def flush() -> None:
        nonlocal pending, last_flush
        if not pending:
            return
        batch, pending = pending, []
        last_flush = time.monotonic()
        try:
            repo.append_log(task_id, batch)
        except Exception as exc:
            # Losing progress lines must not kill a parse that is otherwise
            # fine; the task row still carries the stage and final message.
            log().warning("could not append task log: %s", exc)

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            pending.append(line)
            if line.strip():
                last_line = line.strip()
            now = time.monotonic()
            if len(pending) >= 20 or now - last_flush >= 0.8:
                flush()
            if now > deadline:
                _kill_tree(proc)
                raise RuntimeError(f"{script} 超时（>{timeout}s）")
        proc.wait()
    finally:
        watcher_stop.set()
        if watcher is not None:
            watcher.join(timeout=2)
        if proc.poll() is None:
            _kill_tree(proc)
            proc.wait()
        flush()
        if slot is not None:
            _release_slot(slot)

    if cancelled.is_set():
        raise TaskCancelled()
    return proc.returncode, last_line


# --------------------------------------------------------------------------- #
# Ingest / repair
# --------------------------------------------------------------------------- #


def _drop_sessions(
    sessions: Any, user_id: int, paper_id: int | None
) -> None:
    if sessions is None:
        return
    try:
        if paper_id is not None:
            sessions.drop(user_id, paper_id)
        sessions.drop(user_id, None)
    except Exception:
        pass


def run_ingest(
    *,
    repo: TaskRepo,
    task: dict[str, Any],
    settings: Settings,
    db: Database,
    sessions: Any,
) -> None:
    task_id = task["task_id"]
    stem = str(task["payload"].get("stem") or "")
    sha256 = str(task["payload"].get("sha256") or "")
    user_id = int(task.get("user_id", 1))
    prefix = str(task["payload"].get("storage_prefix") or "")
    if not stem:
        repo.fail(task_id, "任务缺少 stem，无法定位上传的 PDF")
        return

    cancel_check = lambda: repo.is_cancel_requested(task_id)  # noqa: E731

    try:
        if cancel_check():
            raise TaskCancelled()
        _, last_line = run_stage(
            repo=repo,
            task_id=task_id,
            stage="parsing",
            script="parse_pdf.py",
            argv=[
                "--pdf-dir",
                str(settings.user_pdf_dir(prefix)),
                "--out-dir",
                str(settings.user_parsed_dir(prefix)),
                "--only",
                stem,
            ],
            timeout=settings.parse_timeout,
            settings=settings,
            db=db,
            slot_kind="parse",
            slot_count=settings.parse_concurrency,
            cancel_check=cancel_check,
        )
        # parse_pdf walks the whole directory and reports non-zero if any
        # *other* PDF failed, so its exit code cannot decide this upload's
        # fate. The artefact can.
        tree = settings.user_parsed_dir(prefix) / stem / settings.tree_name
        if not tree.is_file():
            detail = last_line or repo.message(task_id)
            raise RuntimeError(
                f"解析失败：未生成 content_tree.json{(' · ' + detail) if detail else ''}"
            )

        # Cancel that landed between the parse exiting and extraction starting.
        if cancel_check():
            raise TaskCancelled()

        title = tree_title(settings, stem, prefix)
        repo.update(task_id, stage="extracting", title=title)

        existing = paper_id_for_title(db, title, user_id) if title else None
        if existing is not None:
            set_paper_sha(db, existing, sha256)
            invalidate_pdf_index()
            state, lost = paper_import_state(db, existing)
            if state == "partial" or lost:
                repo.finish(
                    task_id,
                    state="done",
                    stage="partial",
                    paper_id=existing,
                    title=title,
                    message=(
                        f"论文已存在，跳过入库；但它标记为 partial，有 {lost} 个单元未成功抽取"
                        "（重跑 --resume 可修复，重新上传不会重抽）"
                    ),
                )
            else:
                repo.finish(
                    task_id,
                    state="done",
                    stage="done",
                    paper_id=existing,
                    title=title,
                    message="论文已存在，跳过入库",
                )
            return

        journal = settings.journal_file(stem, prefix)
        resuming = journal.is_file()
        argv = [
            str(settings.user_parsed_dir(prefix) / stem / settings.tree_name),
            "--write-db",
            "--print-rows",
            "0",
            "--max-tokens",
            str(settings.extract_max_tokens),
            "--concurrency",
            str(settings.extract_call_concurrency),
            # Per-user on-disk response cache: repeat runs of the same paper
            # cost nothing, while another user's cached answers are never in
            # reach (the directory prefix is the same boundary as pdfs/).
            "--cache-dir",
            str(settings.user_runs_dir(prefix) / "llm_cache"),
            "--user-id",
            str(user_id),
        ]
        if resuming:
            argv.append("--resume")

        code, last_line = run_stage(
            repo=repo,
            task_id=task_id,
            stage="extracting",
            script="extract_pipeline.py",
            argv=argv,
            timeout=settings.extract_timeout,
            settings=settings,
            db=db,
            slot_kind="extract",
            slot_count=settings.extract_concurrency,
            start_message="检测到 journal，从已完成单元续跑…" if resuming else None,
            cancel_check=cancel_check,
        )
        if code != 0:
            detail = last_line or repo.message(task_id)
            raise RuntimeError(
                f"入库失败（exit {code}）：{detail}" if detail else f"入库失败（exit {code}），请查看日志"
            )

        paper_id = paper_id_for_title(db, title, user_id) if title else None
        if paper_id is None:
            raise RuntimeError(
                f"入库失败：数据库中找不到《{title}》，请查看日志"
                if title
                else "入库失败：content tree 中没有标题，无法确认入库结果"
            )

        set_paper_sha(db, paper_id, sha256)
        invalidate_pdf_index()
        bump_data_version(db, user_id)
        _drop_sessions(sessions, user_id, paper_id)

        status, lost = paper_import_state(db, paper_id)
        if status == "partial" or lost:
            repo.finish(
                task_id,
                state="done",
                stage="partial",
                paper_id=paper_id,
                title=title,
                message=(
                    f"已入库，但有 {lost} 个单元未成功抽取（论文《{title}》已标记为 partial，"
                    "重跑 --resume 可修复）"
                ),
            )
        else:
            repo.finish(
                task_id,
                state="done",
                stage="done",
                paper_id=paper_id,
                title=title,
                message="已完成解析与入库",
            )
    except TaskCancelled:
        log().info("ingest task %s cancelled by user", task_id)
        owner = paper_owning_stem(settings, db, stem, user_id, prefix)
        if owner is not None:
            # The final transaction committed just before the kill. The data
            # is valid and a paper now points at this PDF; deleting it would
            # leave a broken row. Treat the run as finished instead.
            title = tree_title(settings, stem, prefix)
            log().warning(
                "cancel for task %s arrived after extraction committed; "
                "keeping paper %s",
                task_id,
                owner,
            )
            # The normal success path was interrupted between commit and the
            # bookkeeping below; finish it so the paper is fully registered.
            set_paper_sha(db, owner, sha256)
            bump_data_version(db, user_id)
            invalidate_pdf_index()
            _drop_sessions(sessions, user_id, owner)
            repo.finish(
                task_id,
                state="done",
                stage="done",
                paper_id=owner,
                title=title,
                message="取消来迟：抽取已完成，数据已保留",
            )
            return
        cleanup_ingest_artifacts(settings, stem, db, user_id, prefix)
        try:
            repo.delete(task_id)
        except Exception:
            log().exception("could not delete cancelled task %s", task_id)
    except Exception as exc:
        log().exception("ingest task %s failed", task_id)
        repo.fail(task_id, str(exc))


def run_repair(
    *,
    repo: TaskRepo,
    task: dict[str, Any],
    settings: Settings,
    db: Database,
    sessions: Any,
) -> None:
    task_id = task["task_id"]
    stem = str(task["payload"].get("stem") or "")
    user_id = int(task.get("user_id", 1))
    prefix = str(task["payload"].get("storage_prefix") or "")
    try:
        if not stem:
            raise RuntimeError("任务缺少 stem，无法定位论文")
        tree = settings.user_parsed_dir(prefix) / stem / settings.tree_name
        if not tree.is_file():
            raise RuntimeError(f"找不到 {tree}，无法补全（parsed/ 被清理过？）")

        code, last_line = run_stage(
            repo=repo,
            task_id=task_id,
            stage="repairing",
            script="extract_pipeline.py",
            argv=[
                str(tree),
                "--write-db",
                "--resume",
                "--stages",
                "experiments",
                "text",
                "--print-rows",
                "0",
                "--max-tokens",
                str(settings.extract_max_tokens),
                "--concurrency",
                str(settings.extract_call_concurrency),
                "--cache-dir",
                str(settings.user_runs_dir(prefix) / "llm_cache"),
                "--user-id",
                str(user_id),
            ],
            timeout=settings.extract_timeout,
            settings=settings,
            db=db,
            slot_kind="extract",
            slot_count=settings.extract_concurrency,
        )
        if code not in (0, 3):
            detail = last_line or repo.message(task_id)
            raise RuntimeError(f"补全失败（exit {code}）：{detail}")

        title = tree_title(settings, stem, prefix)
        paper_id = paper_id_for_title(db, title, user_id) if title else None
        if paper_id is None:
            raise RuntimeError(f"补全失败：数据库中找不到《{title}》")

        lost = paper_import_state(db, paper_id)[1]
        invalidate_pdf_index()
        bump_data_version(db, user_id)
        _drop_sessions(sessions, user_id, paper_id)

        if lost:
            repo.finish(
                task_id,
                state="done",
                stage="partial",
                paper_id=paper_id,
                title=title,
                message=(
                    f"补全结束，仍有 {lost} 个单元读不出来（已读满两次，不再自动重试；"
                    "如需重来请整篇重抽 --replace）"
                ),
            )
        else:
            repo.finish(
                task_id,
                state="done",
                stage="done",
                paper_id=paper_id,
                title=title,
                message="补全完成，缺口已补齐",
            )
    except Exception as exc:
        log().exception("repair task %s failed", task_id)
        repo.fail(task_id, str(exc))


# --------------------------------------------------------------------------- #
# Per-user ingest lock
# --------------------------------------------------------------------------- #


def _try_user_lock(
    db: Database, user_id: int
) -> psycopg2.extensions.connection | None:
    """One ingest/repair per user, across every worker process.

    Different users may run at the same time. The lock is session-scoped, so
    the connection is held for the whole task and deliberately not taken from
    the pool -- putting it back would hand the lock's connection to an
    unrelated request.
    """
    key = f"qgent:user:{user_id}"
    try:
        conn = psycopg2.connect(db.dsn, connect_timeout=5)
    except psycopg2.Error:
        return None
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (key,))
            if cur.fetchone()[0]:
                return conn
    except psycopg2.Error:
        pass
    conn.close()
    return None


def _release_user_lock(conn: psycopg2.extensions.connection) -> None:
    # Closing the session releases every advisory lock it holds.
    try:
        conn.close()
    except Exception:
        pass


def run_task(
    *,
    repo: TaskRepo,
    task: dict[str, Any],
    settings: Settings,
    db: Database,
    sessions: Any,
) -> bool:
    """Run one claimed task. False means this user already has a task running."""
    # The cancel flag may have been set between claim_next() and here.
    if task.get("kind") == "ingest" and repo.is_cancel_requested(task["task_id"]):
        payload = task.get("payload") or {}
        stem = str(payload.get("stem") or "")
        cleanup_ingest_artifacts(
            settings,
            stem,
            db,
            int(task.get("user_id", 1)),
            str(payload.get("storage_prefix") or ""),
        )
        try:
            repo.delete(task["task_id"])
        except Exception:
            log().exception("could not delete cancelled task %s", task["task_id"])
        return True

    user_id = int(task.get("user_id", 1))
    lock = _try_user_lock(db, user_id)
    if lock is None:
        repo.requeue(task["task_id"], "排队中：该用户已有入库任务在跑…")
        return False

    # A long parse can be silent for minutes. The heartbeat is what lets a
    # second worker tell "still working" from "the process died", so it can
    # requeue a dead task in ten minutes instead of two hours.
    stop_beat = threading.Event()

    def _beat() -> None:
        while not stop_beat.wait(30):
            try:
                repo.touch(task["task_id"])
            except Exception:
                pass

    beat = threading.Thread(target=_beat, daemon=True, name="qgent-heartbeat")
    beat.start()
    try:
        if task["kind"] == "repair":
            run_repair(
                repo=repo, task=task, settings=settings, db=db, sessions=sessions
            )
        else:
            run_ingest(
                repo=repo, task=task, settings=settings, db=db, sessions=sessions
            )
        return True
    finally:
        stop_beat.set()
        beat.join(timeout=2)
        _release_user_lock(lock)
