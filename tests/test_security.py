from qgent.config import Settings
from qgent.security import Auth, RateLimiter, parse_rule


def make_settings(**overrides) -> Settings:
    base = {
        "_env_file": None,
        "database_url": "postgresql://unused:unused@127.0.0.1:1/unused",
        "auto_migrate": False,
        "embed_worker": False,
    }
    base.update(overrides)
    return Settings(**base)


def test_auth_is_disabled_by_default() -> None:
    auth = Auth(make_settings())
    assert auth.enabled is False
    assert auth.verify(None) is True


def test_session_cookie_round_trip_and_tampering() -> None:
    auth = Auth(make_settings(app_password="pw", secret_key="test-secret"))
    token = auth.issue()
    assert auth.verify(token) is True
    assert auth.verify(token + "x") is False
    assert auth.verify(None) is False
    assert auth.check_password("pw") is True
    assert auth.check_password("nope") is False


def test_secret_is_stable_without_explicit_secret_key() -> None:
    first = make_settings(app_password="pw").effective_secret
    second = make_settings(app_password="pw").effective_secret
    assert first == second
    assert len(first) == 64


def test_multi_tenant_secret_falls_back_to_admin_password() -> None:
    # Multi-tenant deployments usually leave APP_PASSWORD empty; deriving
    # from ADMIN_PASSWORD keeps the signing key out of the source tree.
    derived = make_settings(
        multi_tenant=True, admin_password="owner-pw"
    ).effective_secret
    assert derived != "qgent-session-disabled"
    assert derived == make_settings(
        multi_tenant=True, admin_password="owner-pw"
    ).effective_secret
    # With no password at all, multi-tenant mode is still misconfigured.
    # Pass the empties explicitly: another test module loads .env into
    # os.environ, and Settings would otherwise pick ADMIN_PASSWORD up there.
    assert (
        make_settings(
            multi_tenant=True,
            secret_key="",
            app_password="",
            admin_password="",
        ).effective_secret
        == "qgent-session-disabled"
    )


def test_parse_rule_units() -> None:
    assert (parse_rule("20/min").limit, parse_rule("20/min").window) == (20, 60)
    assert (parse_rule("2/hour").limit, parse_rule("2/hour").window) == (2, 3600)
    assert (parse_rule("5/30").limit, parse_rule("5/30").window) == (5, 30)


def test_rate_limiter_denies_after_the_limit() -> None:
    limiter = RateLimiter()
    assert limiter.allow("k", "2/min")[0] is True
    assert limiter.allow("k", "2/min")[0] is True
    allowed, retry_after = limiter.allow("k", "2/min")
    assert allowed is False
    assert retry_after > 0
    # A different key has its own window.
    assert limiter.allow("other", "2/min")[0] is True
