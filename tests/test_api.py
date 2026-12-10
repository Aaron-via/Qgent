from fastapi.testclient import TestClient

from qgent.api import create_app
from qgent.config import Settings


def make_client(**overrides) -> TestClient:
    settings = Settings(
        _env_file=None,
        database_url="postgresql://unused:unused@127.0.0.1:1/unused",
        auto_migrate=False,
        embed_worker=False,
        # chat_agent loads the real .env into os.environ on import; pin this
        # so a developer's MULTI_TENANT=1 does not turn unit tests into auth
        # tests with no database. Multi-tenant behaviour is covered by the
        # integration script, not these DB-less tests.
        multi_tenant=False,
        **overrides,
    )
    return TestClient(create_app(settings), raise_server_exceptions=False)


def test_healthz() -> None:
    with make_client() as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-request-id"]


def test_auth_gate_when_password_is_configured() -> None:
    with make_client(app_password="pw", secret_key="test-secret") as client:
        assert client.get("/api/session").json() == {
            "mode": "password",
            "required": True,
            "authenticated": False,
            "user": None,
        }
        assert client.get("/api/papers").status_code == 401
        assert client.post("/api/login", json={"password": "bad"}).status_code == 401

        response = client.post("/api/login", json={"password": "pw"})
        assert response.status_code == 200
        assert client.get("/api/session").json()["authenticated"] is True

        client.post("/api/logout")
        assert client.get("/api/session").json()["authenticated"] is False


def test_auth_is_off_by_default() -> None:
    with make_client() as client:
        body = client.get("/api/session").json()
    assert body == {
        "mode": "password",
        "required": False,
        "authenticated": True,
        "user": {"id": 1, "email": "owner@local"},
    }


def test_upload_rejects_non_pdf() -> None:
    with make_client() as client:
        response = client.post(
            "/api/upload", files={"file": ("notes.txt", b"hello", "text/plain")}
        )
    assert response.status_code == 400
    assert "pdf" in response.json()["detail"]


def test_upload_rejects_a_file_that_is_not_really_pdf() -> None:
    with make_client() as client:
        response = client.post(
            "/api/upload", files={"file": ("fake.pdf", b"hello", "application/pdf")}
        )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


def test_upload_rejects_oversized_file_before_writing() -> None:
    with make_client(max_upload_bytes=4) as client:
        response = client.post(
            "/api/upload", files={"file": ("big.pdf", b"%PDF-1", "application/pdf")}
        )
    assert response.status_code == 413


def test_unknown_task_is_404() -> None:
    with make_client() as client:
        assert client.get("/api/status/not-a-uuid").status_code == 404


def test_database_outage_is_503_not_500() -> None:
    with make_client() as client:
        assert client.get("/api/papers").status_code == 503
