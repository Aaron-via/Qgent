from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg2
from psycopg2 import pool as pg_pool

from .logging import log


class DatabaseUnavailable(RuntimeError):
    """The pool could not reach PostgreSQL, or every connection is checked out."""


class Database:
    """psycopg2 connection pool with explicit read/write sessions.

    Every caller gets a connection whose read-only flag and autocommit mode
    are set for the duration of the block and reset before it goes back to the
    pool. Without that reset, a pooled connection that once served a read-only
    query would silently refuse the next INSERT.
    """

    def __init__(self, dsn: str, minconn: int = 1, maxconn: int = 10) -> None:
        self.dsn = dsn
        self.minconn = max(1, minconn)
        self.maxconn = max(self.minconn, maxconn)
        self._pool: pg_pool.ThreadedConnectionPool | None = None
        self._lock = threading.Lock()

    # -- lifecycle --------------------------------------------------------
    def _ensure_pool(self) -> pg_pool.ThreadedConnectionPool:
        if self._pool is not None:
            return self._pool
        with self._lock:
            if self._pool is None:
                try:
                    self._pool = pg_pool.ThreadedConnectionPool(
                        self.minconn,
                        self.maxconn,
                        self.dsn,
                        connect_timeout=5,
                    )
                except (psycopg2.Error, OSError) as exc:
                    raise DatabaseUnavailable(f"无法连接 PostgreSQL：{exc}") from None
                log().info(
                    "database pool ready (min=%s max=%s)", self.minconn, self.maxconn
                )
            return self._pool

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.closeall()
                self._pool = None

    # -- acquisition ------------------------------------------------------
    def _acquire(self) -> psycopg2.extensions.connection:
        try:
            return self._ensure_pool().getconn()
        except pg_pool.PoolError as exc:
            raise DatabaseUnavailable(f"连接池已耗尽：{exc}") from None
        except psycopg2.Error as exc:
            raise DatabaseUnavailable(f"数据库不可用：{exc}") from None

    def _release(self, conn: psycopg2.extensions.connection) -> None:
        try:
            if self._pool is not None:
                self._pool.putconn(conn)
        except Exception:
            try:
                conn.close()
            except Exception:
                pass

    @staticmethod
    def _prepare(
        conn: psycopg2.extensions.connection,
        *,
        readonly: bool,
        autocommit: bool,
        timeout_ms: int,
        application_name: str,
    ) -> None:
        conn.set_session(readonly=readonly, autocommit=autocommit)
        with conn.cursor() as cur:
            # ints are interpolated deliberately: SET does not take bind
            # parameters for these values.
            cur.execute(f"SET statement_timeout = {int(timeout_ms)}")
            cur.execute(f"SET application_name = '{application_name}'")

    def _reset(self, conn: psycopg2.extensions.connection) -> None:
        try:
            conn.rollback()
        except Exception:
            pass
        try:
            conn.set_session(readonly=False, autocommit=False)
        except Exception:
            pass

    @contextmanager
    def read(self, timeout_ms: int = 15_000) -> Iterator[psycopg2.extensions.connection]:
        conn = self._acquire()
        try:
            self._prepare(
                conn,
                readonly=True,
                autocommit=True,
                timeout_ms=timeout_ms,
                application_name="qgent-read",
            )
            yield conn
        finally:
            self._reset(conn)
            self._release(conn)

    @contextmanager
    def write(self, timeout_ms: int = 60_000) -> Iterator[psycopg2.extensions.connection]:
        conn = self._acquire()
        try:
            self._prepare(
                conn,
                readonly=False,
                autocommit=False,
                timeout_ms=timeout_ms,
                application_name="qgent-write",
            )
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            self._release(conn)

    def ping(self) -> bool:
        try:
            with self.read(timeout_ms=2_000) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    return cur.fetchone()[0] == 1
        except Exception:
            return False
