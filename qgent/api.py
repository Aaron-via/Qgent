from __future__ import annotations

import asyncio
import hashlib
import json
import queue
import re
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from psycopg2 import errors as pg_errors
from pydantic import BaseModel

import chat_agent as ca

from . import metrics
from .config import Settings, get_settings
from .db import Database, DatabaseUnavailable
from .ingest import (
    PdfNotFound,
    cleanup_ingest_artifacts,
    find_paper_by_sha,
    paper_id_for_title,
    paper_import_state,
    resolve_pdf,
    set_paper_sha,
    tree_title,
)
from .llm import QuotaExceeded, daily_usage
from .logging import configure, log, request_id_var
from .migrations import apply_migrations
from .security import (
    COOKIE_NAME,
    Auth,
    DbRateLimiter,
    RateLimiter,
    UserAuth,
    client_key,
    cookie_is_secure,
)
from .sessions import SessionManager, SessionUnavailable
from .tasks import TaskRepo
from .users import (
    InviteRejected,
    InviteRepo,
    User,
    UserRepo,
    ensure_bootstrap,
)

_PUBLIC_PATHS = frozenset(
    {
        "/",
        "/api/session",
        "/api/login",
        "/api/register",
        "/api/logout",
        "/healthz",
        "/readyz",
        "/metrics",
        "/docs",
        "/openapi.json",
        "/favicon.ico",
    }
)
_PUBLIC_PREFIXES = ("/assets/", "/pdfjs/")


def _is_public(path: str) -> bool:
    return path in _PUBLIC_PATHS or path.startswith(_PUBLIC_PREFIXES)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ChatRequest(BaseModel):
    paper_id: int | None = None
    message: str


class LoginRequest(BaseModel):
    password: str
    email: str | None = None


class RegisterRequest(BaseModel):
    email: str
    password: str
    invite_code: str


# Deliberately permissive: the address is only used as a login identifier, so
# the regex rejects obvious typos without pretending to implement RFC 5322.
_EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure(settings.log_level, settings.log_json)
        if (
            settings.multi_tenant
            and not settings.secret_key.strip()
            and not settings.app_password
            and not settings.admin_password
        ):
            log().warning(
                "MULTI_TENANT=1 without SECRET_KEY or a password: session"
                " cookies are signed with a public fallback key"
            )
        if settings.auto_migrate:
            # The Postgres image starts a temporary server to run
            # docker-entrypoint-initdb.d (with TCP disabled), then restarts it.
            # A fresh container can therefore refuse TCP connections for as
            # long as the init script runs -- `pg_isready` passes on the
            # temporary server. Wait up to a minute instead of starting with
            # an unmigrated schema.
            applied: list[str] = []
            for attempt in range(1, 31):
                try:
                    applied = apply_migrations(settings.database_url)
                    break
                except Exception as exc:
                    if attempt == 30:
                        # The service can still start and report itself
                        # unready; a database that is briefly down must not
                        # prevent the shell from loading.
                        log().warning("migrations failed: %s", exc)
                    elif attempt == 1 or attempt % 5 == 0:
                        log().info(
                            "database not ready for migrations (attempt %s): %s",
                            attempt,
                            exc,
                        )
                    await asyncio.sleep(2)
            if applied:
                log().info("migrations applied: %s", ", ".join(applied))

        db = Database(
            settings.database_url,
            minconn=settings.db_pool_min,
            maxconn=settings.db_pool_max,
        )
        try:
            ensure_bootstrap(db, settings)
        except Exception as exc:
            # A missing users table or an unreachable DB is reported by
            # /readyz; the shell can still start.
            log().warning("bootstrap user setup failed: %s", exc)
        app.state.settings = settings
        app.state.db = db
        app.state.repo = TaskRepo(db)
        app.state.sessions = SessionManager(settings, db)
        app.state.user_repo = UserRepo(db)
        app.state.invite_repo = InviteRepo(db)
        app.state.user_auth = UserAuth(settings, app.state.user_repo)
        app.state.auth = Auth(settings)
        app.state.limiter = (
            DbRateLimiter(db)
            if settings.rate_limit_backend == "postgres"
            else RateLimiter()
        )
        app.state.stop = threading.Event()

        worker: threading.Thread | None = None
        if settings.embed_worker:
            # One command (`python main.py`) still runs the pipeline. A
            # production deployment sets EMBED_WORKER=0 and runs
            # `python -m qgent.worker` separately.
            from .worker import run_loop

            worker = threading.Thread(
                target=run_loop,
                args=(db, settings, app.state.stop),
                daemon=True,
                name="qgent-worker",
            )
            worker.start()

        try:
            yield
        finally:
            app.state.stop.set()
            if worker is not None:
                worker.join(timeout=10)
            app.state.sessions.close()
            db.close()

    app = FastAPI(title="Qgent", docs_url="/docs", lifespan=lifespan)

    # check_dir=False so a build that happens after the API started is picked
    # up without a restart; requests simply 404 until the files exist.
    app.mount(
        "/assets",
        StaticFiles(directory=settings.web_dist / "assets", check_dir=False),
        name="assets",
    )
    app.mount(
        "/pdfjs",
        StaticFiles(directory=settings.web_dist / "pdfjs", check_dir=False),
        name="pdfjs",
    )

    # -- request lifecycle ------------------------------------------------
    @app.middleware("http")
    async def observe(request: Request, call_next):
        rid = uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        started = time.perf_counter()
        try:
            user = None
            public = _is_public(request.url.path)
            if settings.multi_tenant:
                user_auth: UserAuth | None = getattr(
                    request.app.state, "user_auth", None
                )
                if user_auth is not None:
                    user = user_auth.verify(
                        request.cookies.get(COOKIE_NAME)
                    )
                    if user_auth.enabled and not public and user is None:
                        response: Response = JSONResponse(
                            {"detail": "未登录", "request_id": rid},
                            status_code=401,
                        )
                    else:
                        request.state.user = user
                        response = await call_next(request)
                else:
                    response = await call_next(request)
            else:
                auth: Auth | None = getattr(request.app.state, "auth", None)
                if (
                    auth is not None
                    and auth.enabled
                    and not public
                    and not auth.verify(
                        request.cookies.get(COOKIE_NAME)
                    )
                ):
                    response = JSONResponse(
                        {"detail": "未登录", "request_id": rid},
                        status_code=401,
                    )
                else:
                    repo = getattr(request.app.state, "user_repo", None)
                    if repo is not None:
                        try:
                            user = repo.get(1)
                        except Exception:
                            user = None
                    if user is None:
                        # Legacy/single-user mode must still serve validation
                        # paths while the DB is down; DB-backed routes will
                        # raise DatabaseUnavailable and answer 503.
                        user = User(
                            id=1,
                            email="owner@local",
                            storage_prefix="",
                            is_active=True,
                        )
                    request.state.user = user
                    response = await call_next(request)
        except Exception:
            log().exception("unhandled request error")
            response = JSONResponse(
                {"detail": "服务器内部错误", "request_id": rid}, status_code=500
            )

        elapsed = time.perf_counter() - started
        route = request.scope.get("route")
        path_label = getattr(route, "path", "unmatched") if route else "unmatched"
        metrics.HTTP_REQUESTS.labels(
            request.method, path_label, str(response.status_code)
        ).inc()
        metrics.HTTP_LATENCY.labels(request.method, path_label).observe(elapsed)
        response.headers["X-Request-ID"] = rid
        log().info(
            "%s %s %s %.1fms",
            request.method,
            request.url.path,
            response.status_code,
            elapsed * 1000,
        )
        request_id_var.reset(token)
        return response

    # -- exception mapping ------------------------------------------------
    @app.exception_handler(DatabaseUnavailable)
    async def _db_unavailable(request: Request, exc: DatabaseUnavailable):
        return JSONResponse({"detail": "数据库不可用，请稍后重试"}, status_code=503)

    @app.exception_handler(SessionUnavailable)
    async def _session_unavailable(request: Request, exc: SessionUnavailable):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(PdfNotFound)
    async def _pdf_not_found(request: Request, exc: PdfNotFound):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    # -- helpers ----------------------------------------------------------
    def state(request: Request):
        return request.app.state

    def rate_limit(request: Request, bucket: str, spec: str) -> None:
        allowed, retry_after = state(request).limiter.allow(
            f"{bucket}:{client_key(request, settings)}", spec
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="请求过于频繁，请稍后重试",
                headers={"Retry-After": str(max(1, int(retry_after)))},
            )

    def serialize_user(user: User) -> dict[str, Any]:
        return {"id": user.id, "email": user.email}

    def attach_session(
        request: Request, response: Response, token: str
    ) -> None:
        response.set_cookie(
            COOKIE_NAME,
            token,
            max_age=settings.session_max_age,
            httponly=True,
            samesite="lax",
            secure=cookie_is_secure(request, settings),
            path="/",
        )

    def current_user(request: Request) -> User:
        user = getattr(request.state, "user", None)
        if user is None:
            raise HTTPException(
                status_code=401 if settings.multi_tenant else 503,
                detail="未登录" if settings.multi_tenant else "用户信息不可用",
            )
        return user

    def _registration_open(request: Request) -> bool:
        repo: InviteRepo | None = getattr(
            request.app.state, "invite_repo", None
        )
        return bool(repo is not None and repo.any_available())

    # -- shell / health ---------------------------------------------------
    @app.get("/")
    def index() -> FileResponse:
        headers = {"Cache-Control": "no-store"}
        built = settings.web_dist / "index.html"
        if built.is_file():
            return FileResponse(built, media_type="text/html", headers=headers)
        if not settings.index_html.is_file():
            raise HTTPException(status_code=404, detail="index.html 不存在")
        return FileResponse(
            settings.index_html, media_type="text/html", headers=headers
        )

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request) -> dict[str, str]:
        db: Database = state(request).db
        if not db.ping():
            raise HTTPException(status_code=503, detail="database unavailable")
        with db.read() as conn, conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.tasks')")
            if cur.fetchone()[0] is None:
                raise HTTPException(status_code=503, detail="schema not migrated")
        return {"status": "ready", "database": "ok"}

    @app.get("/metrics")
    def prometheus() -> Response:
        body, content_type = metrics.render()
        return Response(content=body, media_type=content_type)

    # -- auth -------------------------------------------------------------
    @app.get("/api/session")
    def session_info(request: Request) -> dict[str, Any]:
        if settings.multi_tenant:
            user = getattr(request.state, "user", None)
            return {
                "mode": "user",
                "required": True,
                "authenticated": user is not None,
                "user": serialize_user(user) if user is not None else None,
                "registration": bool(
                    settings.registration_invite_code.strip()
                )
                or _registration_open(request),
            }
        auth: Auth = state(request).auth
        authenticated = (
            auth.verify(request.cookies.get(COOKIE_NAME))
            if auth.enabled
            else True
        )
        user = getattr(request.state, "user", None) if authenticated else None
        return {
            "mode": "password",
            "required": auth.enabled,
            "authenticated": authenticated,
            "user": serialize_user(user) if user is not None else None,
        }

    @app.post("/api/login")
    def login(request: Request, body: LoginRequest) -> Response:
        rate_limit(request, "login", settings.login_rate_limit)
        if settings.multi_tenant:
            email = (body.email or "").strip()
            if not email:
                raise HTTPException(status_code=400, detail="请输入邮箱")
            user_auth: UserAuth = state(request).user_auth
            user = user_auth.authenticate(email, body.password)
            if user is None:
                raise HTTPException(status_code=401, detail="邮箱或密码错误")
            response = JSONResponse(
                {
                    "ok": True,
                    "required": True,
                    "user": serialize_user(user),
                }
            )
            attach_session(request, response, user_auth.issue(user.id))
            return response

        auth: Auth = state(request).auth
        if not auth.enabled:
            return JSONResponse({"ok": True, "required": False})
        if not auth.check_password(body.password):
            raise HTTPException(status_code=401, detail="密码错误")
        response = JSONResponse({"ok": True, "required": True})
        attach_session(request, response, auth.issue())
        return response

    @app.post("/api/register")
    def register(request: Request, body: RegisterRequest) -> Response:
        if not settings.multi_tenant:
            raise HTTPException(
                status_code=400, detail="当前部署未开启多用户模式"
            )
        invite = settings.registration_invite_code.strip()
        if not invite and not _registration_open(request):
            raise HTTPException(status_code=403, detail="管理员未开放注册")
        rate_limit(request, "register", settings.register_rate_limit)

        email = body.email.strip().lower()
        if (
            len(email) > 255
            or _EMAIL_RE.fullmatch(email) is None
        ):
            raise HTTPException(status_code=400, detail="邮箱格式不正确")
        password = body.password
        minimum = settings.password_min_length
        if len(password) < minimum:
            raise HTTPException(
                status_code=400, detail=f"密码至少 {minimum} 位"
            )
        if len(password) > 256:
            raise HTTPException(status_code=400, detail="密码过长")

        repo: UserRepo = state(request).user_repo
        if repo.get_by_email(email) is not None:
            raise HTTPException(status_code=409, detail="该邮箱已注册")

        code = body.invite_code.strip()
        try:
            if invite and secrets.compare_digest(code, invite):
                # The environment code is a bootstrap master switch; it is
                # not single-use and is not recorded in `invites`.
                user = repo.create(email, password)
            else:
                user = repo.create_from_invite(email, password, code)
        except InviteRejected:
            raise HTTPException(
                status_code=403, detail="邀请码无效、已用完或已过期"
            ) from None
        except pg_errors.UniqueViolation:
            # Two requests raced past the check above; the unique index won
            # and the invite use was rolled back with the transaction.
            raise HTTPException(
                status_code=409, detail="该邮箱已注册"
            ) from None

        user_auth: UserAuth = state(request).user_auth
        response = JSONResponse(
            {
                "ok": True,
                "required": True,
                "user": serialize_user(user),
            }
        )
        attach_session(request, response, user_auth.issue(user.id))
        return response

    @app.post("/api/logout")
    def logout() -> Response:
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE_NAME, path="/")
        return response

    # -- library ----------------------------------------------------------
    @app.get("/api/papers")
    def list_papers(
        request: Request,
        limit: int = Query(500, ge=1, le=2000),
        offset: int = Query(0, ge=0),
    ) -> list[dict[str, Any]]:
        user = current_user(request)
        db: Database = state(request).db
        with db.read() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id, title, domain, created_at, status,"
                "       extraction_report ->> 'lost_total'"
                " FROM papers WHERE user_id = %s"
                " ORDER BY created_at DESC, id DESC"
                " LIMIT %s OFFSET %s",
                (user.id, limit, offset),
            )
            rows = cur.fetchall()

        papers = []
        for row in rows:
            try:
                missing = int(row[5])
            except (TypeError, ValueError):
                missing = 0
            papers.append(
                {
                    "id": row[0],
                    "title": row[1],
                    "domain": row[2] or "",
                    "created_at": row[3].isoformat() if row[3] else None,
                    "status": row[4] or "",
                    "missing": missing,
                }
            )
        return papers

    @app.get("/api/pdf/{paper_id}")
    def get_pdf(paper_id: int, request: Request) -> FileResponse:
        user = current_user(request)
        path = resolve_pdf(
            settings, state(request).db, paper_id, user.id, user.storage_prefix
        )
        return FileResponse(
            path,
            media_type="application/pdf",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    # -- upload -----------------------------------------------------------
    @app.post("/api/upload")
    async def upload(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        rate_limit(request, "upload", settings.upload_rate_limit)
        user = current_user(request)
        db: Database = state(request).db
        repo: TaskRepo = state(request).repo

        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_upload_bytes:
            metrics.UPLOADS.labels("rejected").inc()
            raise HTTPException(
                status_code=413,
                detail=f"文件超过 {settings.max_upload_bytes // (1024 * 1024)} MB 上限",
            )

        name = Path(file.filename or "").name
        if not name.lower().endswith(".pdf"):
            metrics.UPLOADS.labels("rejected").inc()
            raise HTTPException(status_code=400, detail="只接受 .pdf 文件")
        stem = Path(name).stem.strip()
        if not stem:
            metrics.UPLOADS.labels("rejected").inc()
            raise HTTPException(status_code=400, detail="文件名不合法")

        pdf_dir = settings.user_pdf_dir(user.storage_prefix)
        pdf_dir.mkdir(parents=True, exist_ok=True)
        tmp = pdf_dir / f".upload-{uuid.uuid4().hex}.part"
        digest = hashlib.sha256()
        size = 0

        try:
            with tmp.open("wb") as fh:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        metrics.UPLOADS.labels("rejected").inc()
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                "文件超过 "
                                f"{settings.max_upload_bytes // (1024 * 1024)} MB 上限"
                            ),
                        )
                    digest.update(chunk)
                    fh.write(chunk)

            if size == 0:
                metrics.UPLOADS.labels("rejected").inc()
                raise HTTPException(status_code=400, detail="文件为空")
            with tmp.open("rb") as fh:
                if fh.read(5) != b"%PDF-":
                    metrics.UPLOADS.labels("rejected").inc()
                    raise HTTPException(status_code=400, detail="文件内容不是 PDF")

            sha256 = digest.hexdigest()
            existing = find_paper_by_sha(db, sha256, user.id)
            if existing is not None:
                paper_id, title = existing
                metrics.UPLOADS.labels("duplicate").inc()
                task_id = repo.enqueue_done(
                    kind="ingest",
                    filename=name,
                    stem=stem,
                    sha256=sha256,
                    paper_id=paper_id,
                    title=title,
                    message="该 PDF 已入库，未重复解析",
                    user_id=user.id,
                    storage_prefix=user.storage_prefix,
                )
                return {"task_id": task_id, "filename": name}

            dest = pdf_dir / f"{stem}.pdf"
            # Legacy papers imported before pdf_sha256 existed have no hash,
            # so the query above cannot see them. If the same-named file is
            # still on disk, comparing its bytes is cheaper than storing a
            # "(2)" copy, parsing it, and only then discovering the title is
            # already in the library.
            if dest.is_file() and dest.stat().st_size == size:
                if _file_sha256(dest) == sha256:
                    title = tree_title(settings, stem, user.storage_prefix)
                    paper_id = (
                        paper_id_for_title(db, title, user.id) if title else None
                    )
                    if paper_id is not None:
                        set_paper_sha(db, paper_id, sha256)
                        metrics.UPLOADS.labels("duplicate").inc()
                        task_id = repo.enqueue_done(
                            kind="ingest",
                            filename=dest.name,
                            stem=dest.stem,
                            sha256=sha256,
                            paper_id=paper_id,
                            title=title,
                            message="该 PDF 已入库，未重复解析",
                            user_id=user.id,
                            storage_prefix=user.storage_prefix,
                        )
                        return {"task_id": task_id, "filename": dest.name}

            if settings.max_papers_per_user:
                with db.read() as conn, conn.cursor() as cur:
                    cur.execute(
                        "SELECT count(*) FROM papers WHERE user_id = %s",
                        (user.id,),
                    )
                    paper_count = int(cur.fetchone()[0])
                if paper_count >= settings.max_papers_per_user:
                    metrics.UPLOADS.labels("rejected").inc()
                    raise HTTPException(
                        status_code=403,
                        detail=(
                            f"论文数量已达上限（{settings.max_papers_per_user} 篇）"
                        ),
                    )

            if settings.max_storage_bytes_per_user:
                used = sum(
                    item.stat().st_size
                    for item in pdf_dir.glob("*.pdf")
                    if item.is_file()
                )
                if used + size > settings.max_storage_bytes_per_user:
                    metrics.UPLOADS.labels("rejected").inc()
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "用户存储空间不足（上限 "
                            f"{settings.max_storage_bytes_per_user // (1024 * 1024)} MB）"
                        ),
                    )

            suffix = 2
            while dest.exists():
                dest = pdf_dir / f"{stem} ({suffix}).pdf"
                suffix += 1
            tmp.replace(dest)

            task_id = repo.enqueue(
                kind="ingest",
                filename=dest.name,
                stem=dest.stem,
                sha256=sha256,
                user_id=user.id,
                storage_prefix=user.storage_prefix,
            )
            metrics.UPLOADS.labels("accepted").inc()
            return {"task_id": task_id, "filename": dest.name}
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    # -- chat -------------------------------------------------------------
    @app.post("/api/chat")
    def chat(request: Request, body: ChatRequest) -> dict[str, Any]:
        rate_limit(request, "chat", settings.chat_rate_limit)
        user = current_user(request)
        message = body.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="消息不能为空")

        sessions: SessionManager = state(request).sessions
        try:
            session = sessions.get(user.id, body.paper_id)
            return session.ask(message)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except SessionUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        except DatabaseUnavailable as exc:
            raise HTTPException(
                status_code=503, detail=f"数据库不可用：{exc}"
            ) from None
        except QuotaExceeded as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from None
        except ca.ChatError as exc:
            raise HTTPException(
                status_code=502, detail=f"模型调用失败：{exc}"
            ) from None
        except Exception as exc:
            sessions.drop(user.id, body.paper_id)
            raise HTTPException(status_code=500, detail=f"问答失败：{exc}") from None

    @app.post("/api/chat/stream")
    def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
        """Same answer as /api/chat, delivered as server-sent events.

        Events: start, step, delta, tool, tool_result, final, error. The
        synchronous agent runs in a worker thread so the response can flush
        deltas as they arrive; `final` carries the authoritative reply and
        citations (the streamed text is a preview).
        """
        rate_limit(request, "chat", settings.chat_rate_limit)
        user = current_user(request)
        message = body.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="消息不能为空")

        sessions: SessionManager = state(request).sessions
        events: queue.Queue[dict[str, Any]] = queue.Queue()

        def emit(kind: str, payload: dict[str, Any]) -> None:
            events.put({"type": kind, **payload})

        def run() -> None:
            try:
                session = sessions.get(user.id, body.paper_id)
                result = session.ask(message, on_event=emit)
                events.put({"type": "final", **result})
            except LookupError as exc:
                events.put(
                    {"type": "error", "detail": str(exc), "status": 404}
                )
            except SessionUnavailable as exc:
                events.put(
                    {"type": "error", "detail": str(exc), "status": 503}
                )
            except DatabaseUnavailable as exc:
                events.put(
                    {
                        "type": "error",
                        "detail": f"数据库不可用：{exc}",
                        "status": 503,
                    }
                )
            except QuotaExceeded as exc:
                events.put(
                    {"type": "error", "detail": str(exc), "status": 429}
                )
            except ca.ChatError as exc:
                events.put(
                    {
                        "type": "error",
                        "detail": f"模型调用失败：{exc}",
                        "status": 502,
                    }
                )
            except Exception as exc:
                sessions.drop(user.id, body.paper_id)
                events.put(
                    {
                        "type": "error",
                        "detail": f"问答失败：{exc}",
                        "status": 500,
                    }
                )

        threading.Thread(target=run, daemon=True).start()

        def generate():
            # Comment frames are ignored by EventSource/fetch parsers; they
            # keep proxies from closing a stream while a model call runs.
            yield ": connected\n\n"
            while True:
                try:
                    item = events.get(timeout=15)
                except queue.Empty:
                    yield ": ping\n\n"
                    continue
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                if item.get("type") in ("final", "error"):
                    break

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @app.get("/api/usage")
    def usage(request: Request) -> dict[str, Any]:
        user = current_user(request)
        tokens, cost, calls = daily_usage(state(request).db, user.id)
        return {
            "tokens": tokens,
            "cost": cost,
            "calls": calls,
            "limit": settings.max_daily_tokens_per_user,
        }

    @app.get("/api/tasks/active")
    def active_tasks(
        request: Request,
        limit: int = Query(50, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        """Task rows still queued or running, so a reloaded page can restore
        the cards the browser lost."""
        user = current_user(request)
        return state(request).repo.list_active(user.id, limit)

    @app.get("/api/status/{task_id}")
    def task_status(task_id: str, request: Request) -> dict[str, Any]:
        user = current_user(request)
        task = state(request).repo.get(task_id, user.id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"未知任务 {task_id}")
        return task

    @app.post("/api/tasks/{task_id}/cancel")
    def cancel_task(task_id: str, request: Request) -> Response:
        """Abort a queued/parsing ingest and delete what it wrote.

        A queued task is deleted atomically here, so no worker can claim it;
        a running one is flagged for the worker's stage watcher, which kills
        the parse child tree and performs the same cleanup.
        """
        rate_limit(request, "cancel", settings.cancel_rate_limit)
        user = current_user(request)
        repo: TaskRepo = state(request).repo
        db: Database = state(request).db

        payload = repo.cancel_queued(task_id, user.id)
        if payload is not None:
            cleanup_ingest_artifacts(
                settings,
                str(payload.get("stem") or ""),
                db,
                user.id,
                str(payload.get("storage_prefix") or user.storage_prefix),
            )
            return JSONResponse({"cancelled": True})

        payload = repo.request_running_cancel(task_id, user.id)
        if payload is not None:
            return JSONResponse({"cancelling": True}, status_code=202)

        raise HTTPException(
            status_code=409, detail="任务已开始抽取或已结束，无法终止"
        )

    @app.post("/api/repair/{paper_id}")
    def repair(paper_id: int, request: Request) -> dict[str, Any]:
        rate_limit(request, "repair", settings.upload_rate_limit)
        user = current_user(request)
        db: Database = state(request).db
        repo: TaskRepo = state(request).repo

        state_name, lost = paper_import_state(db, paper_id, user.id)
        if state_name == "unknown":
            raise HTTPException(status_code=404, detail=f"papers.id={paper_id} 不存在")
        if not lost:
            raise HTTPException(status_code=400, detail="这篇论文没有待补的单元")

        active = repo.active_repair(paper_id, user.id)
        if active is not None:
            active_task = repo.get(active, user.id)
            return {
                "task_id": active,
                "filename": (active_task or {}).get("filename") or "补全",
                "deduplicated": True,
            }

        path = resolve_pdf(
            settings, db, paper_id, user.id, user.storage_prefix
        )
        title = tree_title(settings, path.stem, user.storage_prefix) or path.stem
        filename = f"{title}（补全）"
        task_id = repo.enqueue(
            kind="repair",
            filename=filename,
            stem=path.stem,
            paper_id=paper_id,
            title=title,
            message=f"待补 {lost} 个单元，等待后台处理…",
            user_id=user.id,
            storage_prefix=user.storage_prefix,
        )
        return {"task_id": task_id, "filename": filename}

    return app
