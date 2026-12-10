from fastapi.testclient import TestClient

from qgent.api import create_app
from qgent.config import Settings


def make_client(**overrides) -> TestClient:
    values = {
        "_env_file": None,
        "database_url": "postgresql://unused:unused@127.0.0.1:1/unused",
        "auto_migrate": False,
        "embed_worker": False,
        "multi_tenant": True,
        "admin_password": "owner-pw",
        "secret_key": "register-test-secret",
        "registration_invite_code": "invite-123",
        "register_rate_limit": "100/hour",
    }
    values.update(overrides)
    return TestClient(
        create_app(Settings(**values)), raise_server_exceptions=False
    )


def register(client: TestClient, **body):
    payload = {
        "email": "new@example.com",
        "password": "long-enough",
        "invite_code": "invite-123",
    }
    payload.update(body)
    return client.post("/api/register", json=payload)


def test_registration_is_closed_in_single_user_mode() -> None:
    with make_client(multi_tenant=False) as client:
        response = register(client)
    assert response.status_code == 400
    assert "多用户" in response.json()["detail"]


def test_registration_is_closed_without_an_invite_code() -> None:
    with make_client(registration_invite_code="") as client:
        response = register(client)
    assert response.status_code == 403
    assert "未开放" in response.json()["detail"]


def test_registration_validates_input_before_touching_the_database() -> None:
    # Email and password checks run before any query; the invite itself is
    # redeemed against the `invites` table (covered by the Postgres suite).
    with make_client() as client:
        assert register(client, email="not-an-email").status_code == 400
        assert register(client, password="short").status_code == 400
        assert register(client, password="x" * 300).status_code == 400


def test_session_advertises_registration() -> None:
    with make_client() as client:
        body = client.get("/api/session").json()
    assert body["mode"] == "user"
    assert body["registration"] is True

    with make_client(registration_invite_code="") as closed:
        assert closed.get("/api/session").json()["registration"] is False
