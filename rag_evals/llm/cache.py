"""SQLite cache for LLM completions keyed by (provider, model, messages, params)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


class LLMCache:
    """Thread-safe SQLite cache for LLM responses under .cache/."""

    def __init__(self, db_path: Path = Path(".cache/llm_cache.sqlite")) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS completions (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(
        provider: str,
        model: str,
        messages: list[dict[str, str]],
        params: dict[str, Any],
    ) -> str:
        payload = json.dumps(
            {
                "provider": provider,
                "model": model,
                "messages": messages,
                "params": params,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT response_json FROM completions WHERE cache_key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(self, key: str, provider: str, model: str, data: dict[str, Any]) -> None:
        encoded = json.dumps(data)
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO completions (cache_key, provider, model, response_json)
                VALUES (?, ?, ?, ?)
                """,
                (key, provider, model, encoded),
            )
            conn.commit()
