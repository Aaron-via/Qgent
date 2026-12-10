from __future__ import annotations

import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass

from fastapi import Request
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from .config import Settings
from .users import User, UserRepo, verify_password

COOKIE_NAME = "qgent_session"


class UserAuth:
    """Multi-tenant session auth: email + password -> signed uid cookie."""
    def __init__(self, settings: Settings, repo: UserRepo) -> None:
        self.settings = settings
        self.repo = repo
        self.serializer = URLSafeTimedSerializer(
            settings.effective_secret, salt="qgent-session"
        )

    @property
    def enabled(self) -> bool:
        return self.settings.multi_tenant

    def issue(self, user_id: int) -> str:
        return self.serializer.dumps({"uid": int(user_id)})

    def verify(self, token: str | None) -> User | None:
        if not self.enabled or not token:
            return None
        try:
            payload = self.serializer.loads(
                token, max_age=self.settings.session_max_age
            )
        except (BadSignature, SignatureExpired):
            return None
        if not isinstance(payload, dict):
            return None
        try:
            user_id = int(payload.get("uid"))
        except (TypeError, ValueError):
            return None
        user = self.repo.get(user_id)
        if user is None or not user.is_active:
            return None
        return user

    def authenticate(self, email: str, password: str) -> User | None:
        user = self.repo.get_by_email(email)
        if user is None or not user.is_active:
            return None
        with self.repo.db.read() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT password_hash FROM users WHERE id = %s", (user.id,)
            )
            row = cur.fetchone()
        stored = str(row[0]) if row else ""
        if not stored or stored == "!bootstrap":
            return None
        return user if verify_password(password, stored) else None

    def owner(self) -> User | None:
        return self.repo.get(1)


class Auth:
    """A single-password gate with a signed, HttpOnly session cookie.

    This is deliberately not a user system: Qgent is a personal workbench. If
    it ever needs multiple users, the password check is the only piece that
    has to change; every route already asks `Auth` rather than trusting a
    local flag.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.serializer = URLSafeTimedSerializer(
            settings.effective_secret, salt="qgent-session"
        )

    @property
    def enabled(self) -> bool:
        return self.settings.auth_required

    def check_password(self, password: str) -> bool:
        if not self.enabled:
            return False
        return secrets.compare_digest(password, self.settings.app_password)

    def issue(self) -> str:
        return self.serializer.dumps({"sub": "owner"})

    def verify(self, token: str | None) -> bool:
        if not self.enabled:
            return True
        if not token:
            return False
        try:
            payload = self.serializer.loads(
                token, max_age=self.settings.session_max_age
            )
        except (BadSignature, SignatureExpired):
            return False
        return isinstance(payload, dict) and payload.get("sub") == "owner"


def client_key(request: Request, settings: Settings) -> str:
    """The address a rate limit is keyed on.

    X-Forwarded-For is only trusted when the deployment says a proxy sets it;
    otherwise any client could mint a new identity per request by sending the
    header itself.
    """
    if settings.trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def cookie_is_secure(request: Request, settings: Settings) -> bool:
    if settings.trust_proxy:
        proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
        if proto:
            return proto == "https"
    return request.url.scheme == "https"


@dataclass(frozen=True)
class RateRule:
    limit: int
    window: float


def parse_rule(spec: str) -> RateRule:
    """Parse `20/min`, `2/hour`, `5/60s`, or a bare `10` (per minute)."""
    text = spec.strip().lower()
    if not text:
        return RateRule(0, 0)
    if "/" in text:
        amount, unit = text.split("/", 1)
    else:
        amount, unit = text, "min"
    unit = unit.strip()
    if unit.isdigit():
        window = float(unit)
    elif unit.startswith("s"):
        window = 1.0
    elif unit.startswith("m"):
        window = 60.0
    elif unit.startswith("h"):
        window = 3600.0
    elif unit.startswith("d"):
        window = 86400.0
    else:
        window = 60.0
    try:
        limit = int(amount)
    except ValueError:
        limit = 0
    return RateRule(max(0, limit), window)


class RateLimiter:
    """Sliding-window limiter, in memory.

    One process is the deployment target; with several API workers each keeps
    its own window, which makes the effective limit N times the configured
    one. The docs say so rather than pretending it is global.
    """

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, spec: str) -> tuple[bool, float]:
        rule = parse_rule(spec)
        if rule.limit <= 0 or rule.window <= 0:
            return True, 0.0

        now = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            cutoff = now - rule.window
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= rule.limit:
                retry_after = max(1.0, rule.window - (now - hits[0]))
                return False, retry_after
            hits.append(now)
            return True, 0.0


class DbRateLimiter:
    """Fixed-window limiter backed by Postgres.

    Every API process shares `rate_limits`, so `uvicorn --workers N` no longer
    multiplies the configured limit. A fixed window allows a burst at a
    boundary; that is acceptable for login/upload quotas and keeps each check
    to a single upsert. Enable with RATE_LIMIT_BACKEND=postgres.
    """

    def __init__(self, db) -> None:
        self.db = db

    def allow(self, key: str, spec: str) -> tuple[bool, float]:
        rule = parse_rule(spec)
        if rule.limit <= 0 or rule.window <= 0:
            return True, 0.0
        bucket, _, ident = key.partition(":")

        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rate_limits (bucket, key, window_start, count)
                VALUES (
                    %s, %s,
                    to_timestamp(
                        floor(extract(epoch FROM now()) / %s::float8)
                        * %s::float8
                    ),
                    1
                )
                ON CONFLICT (bucket, key, window_start)
                DO UPDATE SET count = rate_limits.count + 1
                RETURNING count,
                          EXTRACT(EPOCH FROM (
                              window_start
                              + make_interval(secs => %s::float8)
                          )) AS window_end
                """,
                (bucket, ident, rule.window, rule.window, rule.window),
            )
            count, window_end = cur.fetchone()

        if int(count) > rule.limit:
            return False, max(1.0, float(window_end) - time.time())
        return True, 0.0

    def prune(self, window_seconds: float = 3600.0) -> int:
        """Drop counters older than one window; called by the worker."""
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM rate_limits"
                " WHERE window_start < NOW() - make_interval(secs => %s::float8)",
                (window_seconds,),
            )
            return int(cur.rowcount or 0)
