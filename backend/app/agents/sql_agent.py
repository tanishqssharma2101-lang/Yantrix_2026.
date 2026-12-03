from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.agents.base import call_structured_with_telemetry
from app.models.schemas import QueryPlan
from app.services.llm_service import LLMClientProtocol


class GeneratedSQLOutput(BaseModel):
    sql: str = Field(description="Valid single SQLite SELECT or WITH...SELECT query.")
    sql_explanation: str = Field(description="Plain-English explanation of what the SQL query computes.")
    tables_used: List[str] = Field(default_factory=list)
    columns_used: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)


class SQLGenerationAgent:
    """Agent 4: Dynamically converts QueryPlan + live schema into safe SQLite SQL."""

    agent_id = "sql_generation"

    def __init__(self, llm: LLMClientProtocol) -> None:
        self.llm = llm

    def run(
        self,
        *,
        question: str,
        resolved_question: Optional[str] = None,
        query_plan: QueryPlan,
        schema_context: str,
        session_context: Optional[List[Dict[str, Any]]] = None,
        previous_sql: Optional[str] = None,
        error_feedback: Optional[List[str]] = None,
        user_role: str = "admin",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        history_lines = []
        for idx, item in enumerate((session_context or [])[-3:], 1):
            rows_json = json.dumps((item.get("sample_rows") or [])[:5], default=str)
            history_lines.append(
                f"[Turn {idx}] Q: {item.get('question')} | SQL: {item.get('sql')} | Sample Rows: {rows_json}"
            )
        history_block = "\n".join(history_lines) if history_lines else "(none)"

        retry_block = ""
        if error_feedback:
            retry_block = (
                "\n\nCORRECTION REQUIRED — PREVIOUS ATTEMPT FAILED:\n"
                f"Previous SQL:\n{previous_sql or '(none)'}\n"
                "Errors/Issues:\n- "
                + "\n- ".join(error_feedback)
                + "\nFix ALL issues above while preserving the user's intent."
            )

        effective_question = (resolved_question or question).strip() or question

        rbac_note = ""
        if user_role == "faculty":
            rbac_note = "\nROLE-BASED RULE: Never query `fee_payments` for Faculty users."

        system_prompt = (
            "You are the SQL Generation Agent for UNIVEX AI.\n"
            "Generate a single, accurate, read-only SQLite SELECT (or WITH ... SELECT, or UNION ALL) query based strictly on the live schema and QueryPlan.\n\n"
            "Strict SQLite Guidelines:\n"
            "1. Output ONLY a single SELECT, WITH...SELECT, or UNION ALL statement (never INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/PRAGMA/ATTACH).\n"
            "2. NEVER query `sqlite_master` or `sqlite_schema` (the SQL validator only allows discovered user tables). For 'show all tables and record counts', write `SELECT '<tbl>' AS table_name, COUNT(*) AS record_count FROM <tbl> UNION ALL ... ORDER BY record_count DESC` across all discovered tables.\n"
            "3. Do NOT include a trailing semicolon or multiple statements.\n"
            "4. Use exact table and column names from the live schema, qualified cleanly with aliases when joining tables.\n"
            "5. JOIN FAN-OUT PREVENTION (CRITICAL): Never join multiple 1:N child tables (such as assessments + attendance, assessments + fee_payments, or enrollments + fee_payments) directly in a flat SELECT before aggregating! Pre-aggregate each child table in a separate CTE (e.g., `WITH att AS (SELECT student_id, ... FROM attendance GROUP BY student_id), fees AS (...)`) and join the CTEs to `students`. Use `COUNT(DISTINCT s.student_id)` when counting students.\n"
            "6. MATH & NULL SAFETY: Wrap denominators in `NULLIF(..., 0)`, multiply integer numerators by `100.0` or `CAST(... AS REAL)` before division, and `ROUND(..., 2)` averages/rates/totals.\n"
            "7. Use SQLite window functions (`RANK() OVER (...)`, `DENSE_RANK() OVER (...)`, `ROW_NUMBER() OVER (...)`) or CTEs when ranking students/courses/departments.\n"
            "8. Handle spelling/case tolerances gracefully using `LOWER(...)` or exact values listed in the schema metadata.\n"
            "9. Populate tables_used, columns_used, and assumptions."
        )

        q_section = (
            f"USER QUESTION:\n{question}\n\nRESOLVED INTERPRETATION:\n{effective_question}"
            if effective_question != question
            else f"USER QUESTION:\n{question}"
        )

        user_prompt = (
            f"LIVE DATABASE SCHEMA:\n{schema_context}\n\n"
            f"RECENT SESSION CONTEXT:\n{history_block}\n\n"
            f"{q_section}\n\n"
            f"QUERY PLAN:\n{query_plan.model_dump_json(indent=2)}"
            f"{rbac_note}"
            f"{retry_block}"
        )

        out_dict, llm_meta = call_structured_with_telemetry(
            self.llm,
            agent_id=self.agent_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_model=GeneratedSQLOutput,
            temperature=0.0,
        )
        out = GeneratedSQLOutput.model_validate(out_dict)
        duration = (time.perf_counter() - t0) * 1000
        return {
            "sql": out.sql.strip(),
            "sql_explanation": out.sql_explanation.strip(),
            "tables_used": out.tables_used,
            "columns_used": out.columns_used,
            "assumptions": out.assumptions,
            "llm_meta": llm_meta,
            "duration_ms": duration,
        }
