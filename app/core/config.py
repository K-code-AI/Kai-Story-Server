"""Server configuration.

Everything is env-overridable with the KAI_ prefix (KAI_HOME, KAI_HOST, ...).

KAI_HOME is the fixed bootstrap directory: it holds the server identity key,
the database and `storage.json` (the user-chosen storage roots). It must be
stable across restarts. Large assets live in the *storage roots* (data /
models / comfyui), which the user picks during setup and can relocate later.

ARCHITECTURE RULE: database records store paths *relative to a named root*
only — never absolute paths. See app/storage/roots.py.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_NAME = "Kai-Story Server"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KAI_", env_file=".env", extra="ignore")

    home: Path = Field(
        default_factory=lambda: Path(os.environ.get("KAI_HOME", str(Path.home() / ".kai-story")))
    )
    host: str = "0.0.0.0"
    port: int = 8300
    # Set to False in tests to skip Alembic migration on startup.
    run_migrations: bool = True
    # Development convenience: allow plain HTTP cookies without Secure flag.
    cookie_secure: bool = False

    session_cookie_name: str = "kaisession"
    session_ttl_days: int = 14
    token_prefix: str = "kas_"
    token_ttl_days: int = 365
    # CORS for LAN PWA clients. Echo any origin with credentials on private
    # networks; M6 security pass narrows this to an explicit allow-list.
    cors_allow_origin_regex: str = r".*"

    @property
    def db_path(self) -> Path:
        return self.home / "kai.db"

    @property
    def storage_config_path(self) -> Path:
        return self.home / "storage.json"

    @property
    def secret_key_path(self) -> Path:
        return self.home / "server.key"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    def ensure_home(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_home()
    return s
