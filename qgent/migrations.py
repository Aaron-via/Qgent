from __future__ import annotations

import hashlib
from pathlib import Path

import psycopg2

from .logging import log

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_LOCK_NAME = "qgent:migrations"


def _lock_id(name: str) -> int:
    digest = hashlib.sha256(name.encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def apply_migrations(dsn: str) -> list[str]:
    """Apply every unapplied `qgent/migrations/*.sql` file, in name order.

    Each file runs in the transaction that records its version, so a failed
    migration leaves neither half its schema nor a row claiming it succeeded.
    An advisory lock keeps two API/worker processes starting together from
    applying the same file twice.
    """
    files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not files:
        return []

    conn = psycopg2.connect(dsn, connect_timeout=5)
    applied_now: list[str] = []
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_lock(%s)", (_lock_id(_LOCK_NAME),))
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cur.execute("SELECT version FROM schema_migrations")
            applied = {row[0] for row in cur.fetchall()}

            for path in files:
                version = path.stem
                if version in applied:
                    continue
                cur.execute(path.read_text(encoding="utf-8"))
                cur.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)", (version,)
                )
                applied_now.append(version)
                log().info("applied migration %s", version)

            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_unlock(%s)", (_lock_id(_LOCK_NAME),))
            conn.commit()
        except Exception:
            pass
        conn.close()

    return applied_now


def main() -> int:
    from .config import get_settings
    from .logging import configure

    settings = get_settings()
    configure(settings.log_level, settings.log_json)
    applied = apply_migrations(settings.database_url)
    print("applied:", ", ".join(applied) if applied else "nothing to do")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
