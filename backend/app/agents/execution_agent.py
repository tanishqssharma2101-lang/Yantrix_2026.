from __future__ import annotations

import sqlite3
import time
from typing import Any, Dict, List

from app.database.connection import ReadOnlyDatabaseConnection
from app.models.schemas import QueryResultData, SQLValidationResult


class DatabaseExecutionAgent:
    """Agent 6: Executes ONLY validated read-only SQL against SQLite with timeout, row limits, and RBAC enforcement."""

    agent_id = "database_execution"

    def __init__(self, connection: ReadOnlyDatabaseConnection, max_rows: int = 500) -> None:
        self.connection = connection
        self.max_rows = max_rows

    def run(
        self,
        *,
        validation: SQLValidationResult,
        user_role: str = "admin",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        if not validation or not validation.is_valid or not validation.normalized_sql:
            return {
                "result": None,
                "execution_error": "Refused execution: SQL failed validation gate.",
                "duration_ms": (time.perf_counter() - t0) * 1000,
            }

        role_lower = (user_role or "admin").lower()
        ref_lower = {t.lower() for t in (validation.referenced_tables or [])}
        if role_lower == "faculty" and "fee_payments" in ref_lower:
            return {
                "result": None,
                "execution_error": "Access denied: financial records require Admin or Staff permissions.",
                "duration_ms": (time.perf_counter() - t0) * 1000,
            }

        sql = validation.normalized_sql

        try:
            with self.connection.connect(allow_introspection_pragmas=False) as conn:
                cur = conn.cursor()
                q_start = time.perf_counter()
                cur.execute(sql)
                fetched = cur.fetchmany(self.max_rows + 1)
                exec_ms = (time.perf_counter() - q_start) * 1000

                columns = [desc[0] for desc in cur.description] if cur.description else []
                truncated = len(fetched) > self.max_rows
                rows_slice = fetched[: self.max_rows]
                rows: List[Dict[str, Any]] = [
                    {col: row[idx] for idx, col in enumerate(columns)} for row in rows_slice
                ]

            result = QueryResultData(
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
                execution_duration_ms=round(exec_ms, 2),
            )
            return {
                "result": result,
                "execution_error": None,
                "duration_ms": (time.perf_counter() - t0) * 1000,
            }
        except sqlite3.OperationalError as exc:
            msg = str(exc)
            if "interrupted" in msg.lower():
                msg = f"Query exceeded execution timeout ({self.connection.timeout_seconds}s)."
            elif "not authorized" in msg.lower():
                msg = f"SQLite authorizer blocked unauthorized operation: {msg}"
            return {
                "result": None,
                "execution_error": msg,
                "duration_ms": (time.perf_counter() - t0) * 1000,
            }
        except sqlite3.Error as exc:
            return {
                "result": None,
                "execution_error": f"SQLite error: {exc}",
                "duration_ms": (time.perf_counter() - t0) * 1000,
            }
