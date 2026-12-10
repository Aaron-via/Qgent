"""Real-Postgres multi-tenant isolation test.

Skipped unless a DSN is available. CI supplies DATABASE_URL with the
pgvector service; locally:

    DATABASE_URL=postgresql://qgent:...@localhost:5432/qgent_db \
        .venv/Scripts/python.exe -m pytest tests/test_tenant_api.py -q

Everything runs in a scratch schema that is dropped afterwards; the public
schema is never touched.
"""

from __future__ import annotations

import os
import uuid
from urllib.parse import quote

import psycopg2
import pytest
from fastapi.testclient import TestClient

from qgent.api import create_app
from qgent.config import Settings
from qgent.users import hash_password

DSN = os.getenv("QGENt_TEST_DSN") or os.getenv("DATABASE_URL")
SCHEMA = "tenant_api_check"

pytestmark = pytest.mark.skipif(
    not DSN, reason="needs DATABASE_URL / QGENt_TEST_DSN"
)


def _schema_dsn(base: str) -> str:
    options = quote(f"-csearch_path={SCHEMA},public")
    separator = "&" if "?" in base else "?"
    return f"{base}{separator}options={options}"


@pytest.fixture(scope="module")
def tenant_db():
    assert DSN
    admin = psycopg2.connect(DSN)
    admin.autocommit = True
    paper_id = None
    task_id = None
    try:
        with admin.cursor() as cur:
            cur.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
            cur.execute(f"CREATE SCHEMA {SCHEMA}")
            cur.execute(f"SET search_path TO {SCHEMA}, public")
            cur.execute(open("init.sql", encoding="utf-8").read())
            cur.execute(
                "INSERT INTO users (email, password_hash, storage_prefix)"
                " VALUES ('tenant-b@local', %s, 'u2') RETURNING id",
                (hash_password("pw-b"),),
            )
            b_id = int(cur.fetchone()[0])
            cur.execute(
                "INSERT INTO papers (user_id, title, status)"
                " VALUES (%s, 'B private paper', 'done') RETURNING id",
                (b_id,),
            )
            paper_id = int(cur.fetchone()[0])
            task_id = str(uuid.uuid4())
            cur.execute(
                "INSERT INTO tasks"
                " (id, user_id, kind, state, stage, filename, message)"
                " VALUES (%s, %s, 'ingest', 'done', 'done', 'b.pdf', 'B done')",
                (task_id, b_id),
            )
        yield _schema_dsn(DSN), b_id, paper_id, task_id
    finally:
        with admin.cursor() as cur:
            cur.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        admin.close()


def test_tenant_isolation(tenant_db) -> None:
    dsn, b_id, paper_id, task_id = tenant_db
    settings = Settings(
        _env_file=None,
        database_url=dsn,
        multi_tenant=True,
        admin_password="owner-pw",
        secret_key="tenant-test-secret",
        llm_api_key="stub",
        embedding_api_key="stub",
        auto_migrate=False,
        embed_worker=False,
    )
    app = create_app(settings)

    with TestClient(app) as owner, TestClient(app) as other:
        assert owner.get("/api/papers").status_code == 401
        assert owner.get("/api/session").json()["mode"] == "user"

        login = owner.post(
            "/api/login",
            json={"email": "owner@local", "password": "owner-pw"},
        )
        assert login.status_code == 200
        owner_titles = [p["title"] for p in owner.get("/api/papers").json()]
        assert "B private paper" not in owner_titles
        assert owner.get(f"/api/status/{task_id}").status_code == 404
        assert owner.post(f"/api/repair/{paper_id}").status_code == 404
        assert owner.get(f"/api/pdf/{paper_id}").status_code == 404
        owner_chat = owner.post(
            "/api/chat", json={"paper_id": paper_id, "message": "hi"}
        )
        assert owner_chat.status_code == 404

        login = other.post(
            "/api/login",
            json={"email": "tenant-b@local", "password": "pw-b"},
        )
        assert login.status_code == 200
        other_titles = [p["title"] for p in other.get("/api/papers").json()]
        assert other_titles == ["B private paper"]
        assert other.get(f"/api/status/{task_id}").status_code == 200
        # Ownership passes; there is simply nothing to repair.
        assert other.post(f"/api/repair/{paper_id}").status_code == 400
        usage = other.get("/api/usage").json()
        assert usage["limit"] == settings.max_daily_tokens_per_user


def test_registration_with_invite_creates_an_isolated_account(tenant_db) -> None:
    dsn, *_ = tenant_db
    settings = Settings(
        _env_file=None,
        database_url=dsn,
        multi_tenant=True,
        admin_password="owner-pw",
        secret_key="tenant-test-secret",
        registration_invite_code="open-sesame",
        register_rate_limit="100/hour",
        auto_migrate=False,
        embed_worker=False,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        session = client.get("/api/session").json()
        assert session["registration"] is True
        assert session["authenticated"] is False

        wrong = client.post(
            "/api/register",
            json={
                "email": "new@example.com",
                "password": "long-enough",
                "invite_code": "wrong",
            },
        )
        assert wrong.status_code == 403

        created = client.post(
            "/api/register",
            json={
                "email": "new@example.com",
                "password": "long-enough",
                "invite_code": "open-sesame",
            },
        )
        assert created.status_code == 200, created.text
        assert created.json()["user"]["email"] == "new@example.com"

        # Registration logs the browser in and starts from an empty library.
        assert client.get("/api/session").json()["authenticated"] is True
        assert client.get("/api/papers").json() == []
        assert client.get("/api/usage").json()["calls"] == 0

        duplicate = client.post(
            "/api/register",
            json={
                "email": "new@example.com",
                "password": "long-enough",
                "invite_code": "open-sesame",
            },
        )
        assert duplicate.status_code == 409

        client.post("/api/logout")
        login = client.post(
            "/api/login",
            json={"email": "new@example.com", "password": "long-enough"},
        )
        assert login.status_code == 200


def test_scoped_invites_are_single_use_and_email_bound(tenant_db) -> None:
    from qgent.db import Database
    from qgent.users import InviteRepo

    dsn, *_ = tenant_db
    settings = Settings(
        _env_file=None,
        database_url=dsn,
        multi_tenant=True,
        admin_password="owner-pw",
        secret_key="tenant-test-secret",
        registration_invite_code="",  # no master code: invites only
        register_rate_limit="100/hour",
        password_min_length=8,
        auto_migrate=False,
        embed_worker=False,
    )
    db = Database(dsn, minconn=1, maxconn=2)
    invites = InviteRepo(db)
    try:
        bound = invites.create(email="bound@example.com", max_uses=1)
        open_code = invites.create(max_uses=1)
        expired = invites.create(days=-1)

        app = create_app(settings)
        with TestClient(app) as client:
            # The login screen offers registration because invites exist.
            assert client.get("/api/session").json()["registration"] is True

            # Wrong email for an email-bound invite.
            wrong = client.post(
                "/api/register",
                json={
                    "email": "someone@example.com",
                    "password": "long-enough",
                    "invite_code": bound.code,
                },
            )
            assert wrong.status_code == 403

            # Expired invite.
            dead = client.post(
                "/api/register",
                json={
                    "email": "late@example.com",
                    "password": "long-enough",
                    "invite_code": expired.code,
                },
            )
            assert dead.status_code == 403

            ok = client.post(
                "/api/register",
                json={
                    "email": "bound@example.com",
                    "password": "long-enough",
                    "invite_code": bound.code,
                },
            )
            assert ok.status_code == 200, ok.text

        # The bound invite is spent.
        with TestClient(app) as again:
            reuse = again.post(
                "/api/register",
                json={
                    "email": "bound@example.com",
                    "password": "long-enough",
                    "invite_code": bound.code,
                },
            )
            assert reuse.status_code in (403, 409)

            second = again.post(
                "/api/register",
                json={
                    "email": "second@example.com",
                    "password": "long-enough",
                    "invite_code": open_code.code,
                },
            )
            assert second.status_code == 200, second.text
    finally:
        db.close()


def test_db_rate_limiter_is_shared_across_clients(tenant_db) -> None:
    from qgent.db import Database
    from qgent.security import DbRateLimiter

    dsn, *_ = tenant_db
    db = Database(dsn, minconn=1, maxconn=2)
    try:
        limiter = DbRateLimiter(db)
        assert limiter.allow("login:1.2.3.4", "2/min") == (True, 0.0)
        assert limiter.allow("login:1.2.3.4", "2/min") == (True, 0.0)
        allowed, retry_after = limiter.allow("login:1.2.3.4", "2/min")
        assert allowed is False
        assert retry_after > 0
        # Another key has its own window.
        assert limiter.allow("login:5.6.7.8", "2/min")[0] is True
        # Unlimited specs never touch the table.
        assert limiter.allow("chat:x", "0/min") == (True, 0.0)
        assert limiter.prune(window_seconds=3600) >= 0
    finally:
        db.close()
