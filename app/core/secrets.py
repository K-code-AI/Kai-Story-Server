"""Encrypted-at-rest secret store for provider API keys.

Master key: <KAI_HOME>/server.key (Fernet key, chmod 600, created on first
run). Values live in <KAI_HOME>/secrets.json encrypted individually, so the
DB can reference secrets by name and clients never see them. Secrets are
never logged.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class SecretStore:
    def __init__(self, key_path: Path, store_path: Path) -> None:
        self._key_path = key_path
        self._store_path = store_path
        self._lock = threading.Lock()
        key_path.parent.mkdir(parents=True, exist_ok=True)
        if not key_path.exists():
            key = Fernet.generate_key()
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(key)
        self._fernet = Fernet(key_path.read_bytes())

    def _load(self) -> dict[str, str]:
        if not self._store_path.exists():
            return {}
        return json.loads(self._store_path.read_text())

    def _save(self, data: dict[str, str]) -> None:
        tmp = self._store_path.with_suffix(".json.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self._store_path)

    def put(self, name: str, value: str) -> None:
        with self._lock:
            data = self._load()
            data[name] = self._fernet.encrypt(value.encode()).decode()
            self._save(data)

    def get(self, name: str) -> str | None:
        with self._lock:
            token = self._load().get(name)
        if token is None:
            return None
        try:
            return self._fernet.decrypt(token.encode()).decode()
        except InvalidToken:
            return None

    def delete(self, name: str) -> bool:
        with self._lock:
            data = self._load()
            if name not in data:
                return False
            del data[name]
            self._save(data)
            return True

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._load().keys())

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._load()
