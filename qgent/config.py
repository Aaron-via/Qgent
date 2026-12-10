from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """One typed source for every environment value the service reads.

    Values come from the process environment first and `.env` second, which is
    the same precedence the pipeline scripts already use. Unknown keys in
    `.env` (POSTGRES_*, PGPASSWORD, ...) are ignored on purpose.
    """

    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # -- database ---------------------------------------------------------
    database_url: str = "postgresql://qgent:qgent@localhost:5432/qgent_db"
    db_pool_min: int = 1
    db_pool_max: int = 10
    auto_migrate: bool = True

    # -- models -----------------------------------------------------------
    llm_base_url: str = "https://cp.compshare.cn/v1"
    llm_api_key: str = ""
    dashscope_api_key: str = ""
    embedding_api_key: str = ""
    llm_model: str = "glm-5.2"
    embedding_model: str = "qwen3.7-text-embedding-flash"
    # 0 = disabled. Shared by chat and extraction across every worker.
    llm_requests_per_minute: int = 30
    max_daily_tokens_per_user: int = 10_000_000
    # Price per million tokens; 0 means "record tokens but not money".
    llm_input_cost_per_million: float = 0.0
    llm_output_cost_per_million: float = 0.0

    # -- http -------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8000
    trust_proxy: bool = False

    # -- auth -------------------------------------------------------------
    app_password: str = ""
    admin_password: str = ""
    multi_tenant: bool = False
    secret_key: str = ""
    session_max_age: int = 7 * 24 * 3600
    # Self-service registration opens only when a non-empty invite code is
    # configured; otherwise users are provisioned by an admin (qgent.users).
    registration_invite_code: str = ""
    register_rate_limit: str = "3/hour"
    password_min_length: int = 8

    # -- limits -----------------------------------------------------------
    max_upload_bytes: int = 50 * 1024 * 1024
    # Per-user caps checked at upload time. 0 = unlimited, but the defaults
    # are finite so one account cannot fill the disk or the queue.
    max_papers_per_user: int = 200
    max_storage_bytes_per_user: int = 2 * 1024 * 1024 * 1024
    chat_rate_limit: str = "20/min"
    upload_rate_limit: str = "2/hour"
    login_rate_limit: str = "5/min"
    cancel_rate_limit: str = "10/min"
    # memory | postgres. Use postgres when running several API workers, so the
    # limit is shared instead of multiplied by the worker count.
    rate_limit_backend: str = "memory"

    # -- ingest -----------------------------------------------------------
    parse_timeout: int = 3600
    extract_timeout: int = 5400
    extract_max_tokens: int = 16384
    parse_concurrency: int = 2
    extract_concurrency: int = 2
    # LLM calls kept in flight inside one paper's extraction. The global
    # requests-per-minute budget still caps the actual rate.
    extract_call_concurrency: int = 4
    slot_wait_timeout: int = 3600
    embed_worker: bool = True
    worker_poll_seconds: float = 1.0
    # Tasks one worker process may run at once. 1 keeps the old strictly
    # serial behaviour; 2+ lets a parse (CPU) overlap an extraction (network
    # waits) across different users. Per-user advisory locks and the parse/
    # extract slot caps still apply, so this only fills otherwise idle time.
    worker_task_concurrency: int = 1

    # -- agent ------------------------------------------------------------
    max_sessions: int = 8
    history_rounds: int = 5

    # -- logging ----------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = False

    # -- paths ------------------------------------------------------------
    @property
    def root(self) -> Path:
        return ROOT

    @property
    def pdf_dir(self) -> Path:
        return ROOT / "pdfs"

    @property
    def parsed_dir(self) -> Path:
        return ROOT / "parsed"

    @property
    def runs_dir(self) -> Path:
        return ROOT / "runs"

    @property
    def web_dist(self) -> Path:
        return ROOT / "web" / "dist"

    @property
    def index_html(self) -> Path:
        return ROOT / "index.html"

    @property
    def tree_name(self) -> str:
        return "content_tree.json"

    def user_pdf_dir(self, prefix: str = "") -> Path:
        return self.pdf_dir / prefix if prefix else self.pdf_dir

    def user_parsed_dir(self, prefix: str = "") -> Path:
        return self.parsed_dir / prefix if prefix else self.parsed_dir

    def user_runs_dir(self, prefix: str = "") -> Path:
        return self.runs_dir / prefix if prefix else self.runs_dir

    def journal_file(self, stem: str, prefix: str = "") -> Path:
        return self.user_runs_dir(prefix) / stem / "journal.jsonl"

    # -- credentials ------------------------------------------------------
    @property
    def llm_key(self) -> str:
        return self.llm_api_key.strip() or self.dashscope_api_key.strip()

    @property
    def embedding_key(self) -> str:
        return (
            self.embedding_api_key.strip()
            or self.dashscope_api_key.strip()
            or self.llm_key
        )

    @property
    def auth_required(self) -> bool:
        return bool(self.app_password.strip())

    @property
    def effective_secret(self) -> str:
        """Signing key for the session cookie.

        An explicit SECRET_KEY wins. Without one, the key is derived from the
        configured password: it is stable across restarts (sessions survive a
        deploy) without asking a single-user deployment to invent another
        secret. ADMIN_PASSWORD is part of the chain because multi-tenant
        deployments often leave APP_PASSWORD empty, and the constant fallback
        is public in the source tree — acceptable for local single-user use,
        never for a multi-user deployment.
        """
        if self.secret_key.strip():
            return self.secret_key
        for password in (self.app_password, self.admin_password):
            if password:
                return hashlib.sha256(
                    f"qgent-session:{password}".encode()
                ).hexdigest()
        return "qgent-session-disabled"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
