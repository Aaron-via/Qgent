from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from psycopg2 import errors as pg_errors

from .config import Settings, get_settings
from .db import Database
from .logging import configure, log

_ALGORITHM = "pbkdf2_sha256"
_ITERATIONS = 210_000
_OWNER_EMAIL = "owner@local"
_INVITE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


class InviteRejected(Exception):
    """The invite is unknown, exhausted, expired, or bound to another email."""


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _ITERATIONS
    )
    return "$".join(
        (
            _ALGORITHM,
            str(_ITERATIONS),
            base64.b64encode(salt).decode("ascii"),
            base64.b64encode(digest).decode("ascii"),
        )
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt_b64, hash_b64 = stored.split("$", 3)
        if algorithm != _ALGORITHM:
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(hash_b64)
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, expected)


@dataclass(frozen=True)
class User:
    id: int
    email: str
    storage_prefix: str
    is_active: bool


def _row_to_user(row) -> User:
    return User(
        id=int(row[0]),
        email=str(row[1]),
        storage_prefix=str(row[2] or ""),
        is_active=bool(row[3]),
    )


@dataclass(frozen=True)
class Invite:
    id: int
    code: str
    email: str | None
    max_uses: int
    used: int
    expires_at: datetime | None
    created_at: datetime


def _row_to_invite(row) -> Invite:
    return Invite(
        id=int(row[0]),
        code=str(row[1]),
        email=row[2],
        max_uses=int(row[3]),
        used=int(row[4]),
        expires_at=row[5],
        created_at=row[6],
    )


class UserRepo:
    def __init__(self, db: Database) -> None:
        self.db = db

    def get(self, user_id: int) -> User | None:
        with self.db.read() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id, email, storage_prefix, is_active FROM users WHERE id = %s",
                (user_id,),
            )
            row = cur.fetchone()
        return _row_to_user(row) if row else None

    def get_by_email(self, email: str) -> User | None:
        with self.db.read() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id, email, storage_prefix, is_active FROM users"
                " WHERE lower(email) = lower(%s)",
                (email.strip(),),
            )
            row = cur.fetchone()
        return _row_to_user(row) if row else None

    def list(self) -> list[User]:
        with self.db.read() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id, email, storage_prefix, is_active FROM users ORDER BY id"
            )
            rows = cur.fetchall()
        return [_row_to_user(row) for row in rows]

    def create(self, email: str, password: str) -> User:
        with self.db.write() as conn, conn.cursor() as cur:
            return self._insert(cur, email, hash_password(password))

    def create_from_invite(
        self, email: str, password: str, code: str
    ) -> User:
        """Create a user and spend one invite use in the same transaction.

        The `UPDATE ... RETURNING` both checks the invite and consumes it;
        because the user insert lives in the same transaction, a unique
        violation on the email rolls the use back instead of burning it.
        """
        digest = hash_password(password)
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE invites SET used = used + 1"
                " WHERE code = %s AND used < max_uses"
                "   AND (expires_at IS NULL OR expires_at > NOW())"
                "   AND (email IS NULL OR lower(email) = lower(%s))"
                " RETURNING id",
                (code.strip(), email.strip()),
            )
            if cur.fetchone() is None:
                raise InviteRejected(code)
            return self._insert(cur, email, digest)

    def _insert(self, cur, email: str, digest: str) -> User:
        cur.execute(
            "INSERT INTO users (email, password_hash) VALUES (%s, %s)"
            " RETURNING id, email, storage_prefix, is_active",
            (email.strip(), digest),
        )
        row = cur.fetchone()
        user_id = int(row[0])
        if user_id != 1:
            # The bootstrap owner keeps the legacy repo paths; every other
            # user gets an isolated prefix under pdfs/parsed/runs.
            cur.execute(
                "UPDATE users SET storage_prefix = %s WHERE id = %s",
                (f"u{user_id}", user_id),
            )
            row = (row[0], row[1], f"u{user_id}", row[3])
        return _row_to_user(row)

    def set_password(self, user_id: int, password: str) -> None:
        with self.db.write() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE users SET password_hash = %s WHERE id = %s",
                (hash_password(password), user_id),
            )


class InviteRepo:
    """Registration invites: single-use by default, optionally email-bound."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create(
        self,
        email: str | None = None,
        max_uses: int = 1,
        days: int | None = None,
    ) -> Invite:
        expires_at = (
            datetime.now(timezone.utc) + timedelta(days=days)
            if days
            else None
        )
        bound_email = (email or "").strip().lower() or None
        for _ in range(5):
            code = "QGENT-" + "".join(
                secrets.choice(_INVITE_ALPHABET) for _ in range(10)
            )
            try:
                with self.db.write() as conn, conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO invites (code, email, max_uses, expires_at)"
                        " VALUES (%s, %s, %s, %s)"
                        " RETURNING id, code, email, max_uses, used,"
                        "           expires_at, created_at",
                        (code, bound_email, max(1, max_uses), expires_at),
                    )
                    return _row_to_invite(cur.fetchone())
            except pg_errors.UniqueViolation:
                continue
        raise RuntimeError("could not allocate a unique invite code")

    def list(self) -> list[Invite]:
        with self.db.read() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id, code, email, max_uses, used, expires_at,"
                "       created_at FROM invites ORDER BY id DESC"
            )
            rows = cur.fetchall()
        return [_row_to_invite(row) for row in rows]

    def any_available(self) -> bool:
        """True when at least one invite can still be redeemed.

        Used only to decide whether the login screen offers registration; a
        database hiccup must not take the login screen down with it.
        """
        try:
            with self.db.read() as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT EXISTS(SELECT 1 FROM invites"
                    " WHERE used < max_uses"
                    "   AND (expires_at IS NULL OR expires_at > NOW()))"
                )
                return bool(cur.fetchone()[0])
        except Exception:
            return False


def ensure_bootstrap(db: Database, settings: Settings) -> str | None:
    """Give the placeholder owner a real password once.

    Returns the generated password when one had to be invented, so the caller
    can print it. With ADMIN_PASSWORD or APP_PASSWORD set, no secret is
    printed.
    """
    repo = UserRepo(db)
    owner = repo.get_by_email(_OWNER_EMAIL)
    if owner is None:
        # Migration 003 should have inserted it; recover if it did not.
        configured = (
            settings.admin_password.strip() or settings.app_password.strip()
        )
        password = configured or secrets.token_urlsafe(12)
        owner = repo.create(_OWNER_EMAIL, password)
        if not configured:
            log().warning(
                "bootstrap owner %s password: %s  (change with: "
                "python -m qgent.users set-password %s)",
                _OWNER_EMAIL,
                password,
                _OWNER_EMAIL,
            )
            return password
        return None

    with db.read() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT password_hash FROM users WHERE id = %s", (owner.id,)
        )
        row = cur.fetchone()
    stored = str(row[0]) if row else ""
    if stored and stored != "!bootstrap":
        return None

    password = (
        settings.admin_password.strip()
        or settings.app_password.strip()
        or secrets.token_urlsafe(12)
    )
    repo.set_password(owner.id, password)
    generated = None if (settings.admin_password.strip() or settings.app_password.strip()) else password
    if generated:
        log().warning(
            "bootstrap owner %s password: %s  (change with: "
            "python -m qgent.users set-password %s)",
            _OWNER_EMAIL,
            generated,
            _OWNER_EMAIL,
        )
    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qgent user management")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list users")

    add = sub.add_parser("add", help="create a user")
    add.add_argument("email")
    add.add_argument("--password", default=None)

    setp = sub.add_parser("set-password", help="change a user's password")
    setp.add_argument("email")
    setp.add_argument("--password", default=None)

    invite = sub.add_parser("invite", help="manage registration invites")
    invite_sub = invite.add_subparsers(dest="invite_command", required=True)
    invite_add = invite_sub.add_parser("add", help="mint an invite code")
    invite_add.add_argument(
        "--email", default=None, help="bind the invite to one email"
    )
    invite_add.add_argument("--uses", type=int, default=1)
    invite_add.add_argument(
        "--days", type=int, default=None, help="expire after N days"
    )
    invite_sub.add_parser("list", help="list invites")

    args = parser.parse_args(argv)
    settings = get_settings()
    configure(settings.log_level, settings.log_json)
    db = Database(settings.database_url, 1, 2)
    try:
        repo = UserRepo(db)
        if args.command == "invite":
            invites = InviteRepo(db)
            if args.invite_command == "list":
                for inv in invites.list():
                    expires = (
                        inv.expires_at.isoformat()
                        if inv.expires_at
                        else "-"
                    )
                    print(
                        f"{inv.code}\tused={inv.used}/{inv.max_uses}"
                        f"\temail={inv.email or '-'}\texpires={expires}"
                    )
                return 0
            inv = invites.create(
                email=args.email, max_uses=args.uses, days=args.days
            )
            print(
                f"created invite {inv.code}"
                f" (uses={inv.max_uses}, email={inv.email or 'any'})"
            )
            return 0
        if args.command == "list":
            for user in repo.list():
                print(f"{user.id}\t{user.email}\tprefix={user.storage_prefix or '-'}")
            return 0
        if args.command == "add":
            password = args.password
            if password is None:
                password = getpass.getpass("password: ")
                confirm = getpass.getpass("confirm: ")
                if password != confirm:
                    print("passwords do not match")
                    return 2
            user = repo.create(args.email, password)
            print(f"created user {user.id} <{user.email}>")
            return 0
        if args.command == "set-password":
            user = repo.get_by_email(args.email)
            if user is None:
                print("no such user")
                return 1
            password = args.password
            if password is None:
                password = getpass.getpass("new password: ")
                confirm = getpass.getpass("confirm: ")
                if password != confirm:
                    print("passwords do not match")
                    return 2
            repo.set_password(user.id, password)
            print(f"password updated for <{user.email}>")
            return 0
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
