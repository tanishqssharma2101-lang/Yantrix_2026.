from __future__ import annotations

import time
from typing import Any, Dict, Optional

from app.models.schemas import DatabaseSchemaResponse
from app.security.sql_validator import SQLValidator


class SQLValidationAgent:
    """Agent 5: Validates SQL AST, read-only compliance, schema references, and RBAC rules via SQLGlot."""

    agent_id = "sql_validation"

    def __init__(self, validator: SQLValidator) -> None:
        self.validator = validator

    def run(
        self,
        *,
        sql: str,
        schema: DatabaseSchemaResponse,
        user_role: str = "admin",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        result = self.validator.validate(
            sql,
            schema,
            user_role=user_role,
        )
        duration = (time.perf_counter() - t0) * 1000
        return {
            "validation": result,
            "duration_ms": duration,
        }
