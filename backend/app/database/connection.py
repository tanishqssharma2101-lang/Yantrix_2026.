from __future__ import annotations

import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional


class DatabaseUnavailableError(RuntimeError):
    """Raised when the configured SQLite database file is missing or unreadable."""


class ReadOnlyViolationError(PermissionError):
    """Raised when a query attempts a non-read-only SQLite operation."""


class QueryTimeoutError(TimeoutError):
    """Raised when a SQLite query exceeds the configured execution timeout."""


_ALLOWED_QUERY_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED_QUERY_ACTIONS.add(getattr(sqlite3, "SQLITE_RECURSIVE"))

_ALLOWED_INTROSPECTION_PRAGMAS = {
    "table_info",
    "foreign_key_list",
    "index_list",
    "integrity_check",
    "table_list",
}


def _query_authorizer(
    action: int,
    arg1: Optional[str],
    arg2: Optional[str],
    db_name: Optional[str],
    trigger_name: Optional[str],
) -> int:
    if action in _ALLOWED_QUERY_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _introspection_authorizer(
    action: int,
    arg1: Optional[str],
    arg2: Optional[str],
    db_name: Optional[str],
    trigger_name: Optional[str],
) -> int:
    if action in _ALLOWED_QUERY_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and arg1 and arg1.lower() in _ALLOWED_INTROSPECTION_PRAGMAS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class ReadOnlyDatabaseConnection:
    """Manages strictly read-only SQLite connections with authorizer and timeout enforcement."""

    def __init__(self, db_path: str, timeout_seconds: float = 5.0) -> None:
        self.db_path = str(Path(db_path).resolve())
        self.timeout_seconds = timeout_seconds

    def file_exists(self) -> bool:
        p = Path(self.db_path)
        return p.exists() and p.is_file()

    def file_size_bytes(self) -> Optional[int]:
        p = Path(self.db_path)
        if p.exists() and p.is_file():
            return p.stat().st_size
        return None

    @contextmanager
    def connect(self, *, allow_introspection_pragmas: bool = False) -> Iterator[sqlite3.Connection]:
        if not self.file_exists():
            raise DatabaseUnavailableError(
                f"Supplied SQLite database file not found at: {self.db_path}"
            )

        immutable_suffix = "&immutable=1" if (os.getenv("VERCEL") or "").strip() else ""
        uri = f"file:{self.db_path}?mode=ro{immutable_suffix}"
        conn = sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        start_time = time.monotonic()

        def _progress_handler() -> int:
            if time.monotonic() - start_time > self.timeout_seconds:
                return 1
            return 0

        try:
            conn.set_progress_handler(_progress_handler, 10000)
            conn.set_authorizer(
                _introspection_authorizer if allow_introspection_pragmas else _query_authorizer
            )
            yield conn
        finally:
            try:
                conn.set_progress_handler(None, 0)
            except Exception:
                pass
            try:
                conn.set_authorizer(None)
            except Exception:
                pass
            conn.close()
