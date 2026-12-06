"""SQLite disk response cache to prevent redundant VLM API calls."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ResponseCache:
    """Thread-safe persistent SQLite cache keyed by (image_sha256, prompt_sha256, model_id, temperature)."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        with self._lock, sqlite3.connect(self.db_path, timeout=30.0) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vlm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL,
                    prompt_sha256 TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    raw_response TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(image_sha256: str, prompt: str, model_id: str, temperature: float) -> str:
        prompt_hash = sha256_text(prompt)
        raw = f"{image_sha256}:{prompt_hash}:{model_id}:{temperature:.3f}"
        return sha256_text(raw)

    def get(self, image_sha256: str, prompt: str, model_id: str, temperature: float) -> str | None:
        key = self.make_key(image_sha256, prompt, model_id, temperature)
        with self._lock, sqlite3.connect(self.db_path, timeout=30.0) as conn:
            row = conn.execute(
                "SELECT raw_response FROM vlm_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        return row[0] if row else None

    def set(
        self,
        image_sha256: str,
        prompt: str,
        model_id: str,
        temperature: float,
        raw_response: str,
    ) -> None:
        key = self.make_key(image_sha256, prompt, model_id, temperature)
        prompt_hash = sha256_text(prompt)
        with self._lock, sqlite3.connect(self.db_path, timeout=30.0) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO vlm_cache
                (cache_key, model_id, image_sha256, prompt_sha256, temperature, raw_response, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (key, model_id, image_sha256, prompt_hash, temperature, raw_response, time.time()),
            )
            conn.commit()
