from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Set

import sqlglot
from sqlglot import exp
from pydantic import BaseModel, Field

from app.agents.base import call_structured_with_telemetry
from app.models.schemas import (
    AnalyticsSummary,
    DatabaseSchemaResponse,
    QueryPlan,
    QueryResultData,
    SQLValidationResult,
    VerificationReport,
)
from app.services.llm_service import LLMClientProtocol


class LLMVerificationCheck(BaseModel):
    passed: bool
    confidence: float = Field(ge=0.0, le=1.0)
    issues: List[str] = Field(default_factory=list)
    recommendation: str = Field(default="approve", description="approve or revise")


def _detect_join_fanout(sql: str, schema: Optional[DatabaseSchemaResponse]) -> Optional[str]:
    """Detects flat multi-child-table joins in a single SELECT block without CTE pre-aggregation."""
    if not sql or not schema:
        return None
    try:
        root = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return None

    row_counts = {t.name.lower(): t.row_count for t in schema.tables}
    # A 1:N child table has noticeably more rows than at least one parent table it references
    child_1_to_n: Set[str] = set()
    parent_tables: Set[str] = set()
    for rel in schema.relationships:
        fc = row_counts.get(rel.from_table.lower(), 0)
        tc = row_counts.get(rel.to_table.lower(), 0)
        if tc > 0 and fc > tc * 1.2:
            child_1_to_n.add(rel.from_table.lower())
        parent_tables.add(rel.to_table.lower())

    for sel in root.find_all(exp.Select):
        direct_tables: List[str] = []
        # Walk direct From / Join items of THIS select only (not nested subqueries/CTEs)
        from_clause = sel.args.get("from_") or sel.args.get("from")
        if from_clause and isinstance(from_clause.this, exp.Table):
            direct_tables.append((from_clause.this.name or "").lower())
        for j in sel.args.get("joins") or []:
            if isinstance(j.this, exp.Table):
                direct_tables.append((j.this.name or "").lower())

        has_agg = any(
            expr_node.find(exp.Sum, exp.Avg, exp.Count) is not None
            for expr_node in sel.expressions
        )
        if not has_agg or len(direct_tables) < 2:
            continue

        direct_1_to_n = [t for t in direct_tables if t in child_1_to_n]
        if len(set(direct_1_to_n)) >= 2:
            has_unsafe_agg = False
            for expr_node in sel.expressions:
                for agg_node in expr_node.find_all(exp.Sum, exp.Avg, exp.Count):
                    if isinstance(agg_node, (exp.Sum, exp.Avg)) or not isinstance(
                        agg_node.this, exp.Distinct
                    ):
                        has_unsafe_agg = True
            if has_unsafe_agg:
                return (
                    f"Potential join fan-out duplication: tables {', '.join(sorted(set(direct_1_to_n)))} "
                    "are 1:N child tables joined directly in the same SELECT. Pre-aggregate each child table in separate CTEs before joining."
                )

        # Also flag joining a 1:N child table directly with another table that is NOT its direct FK target (e.g., fee_payments + assessments)
        if len(set(direct_1_to_n)) == 1:
            child_tbl = direct_1_to_n[0]
            child_parents = {
                rel.to_table.lower()
                for rel in schema.relationships
                if rel.from_table.lower() == child_tbl
            }
            sibling_tables = [
                t for t in set(direct_tables) if t != child_tbl and t not in child_parents and t in row_counts
            ]
            if sibling_tables:
                for expr_node in sel.expressions:
                    if any(expr_node.find_all(exp.Sum, exp.Avg)):
                        return (
                            f"Potential join fan-out duplication: 1:N table '{child_tbl}' joined directly with sibling table(s) "
                            f"{', '.join(sibling_tables)}. Pre-aggregate in separate CTEs so sibling metrics are not multiplied."
                        )

    return None


class VerificationAgent:
    """Agent 8: Deterministic Python checks (safety, join fan-out, NULLs, bounds) + independent LLM semantic audit."""

    agent_id = "verification"

    def __init__(self, llm: LLMClientProtocol) -> None:
        self.llm = llm

    def run(
        self,
        *,
        question: str,
        resolved_question: Optional[str] = None,
        query_plan: QueryPlan,
        sql: str,
        validation: SQLValidationResult,
        result: QueryResultData,
        analytics: AnalyticsSummary,
        schema: Optional[DatabaseSchemaResponse] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        # 1. Deterministic Python Verification Checks
        checks: List[Dict[str, Any]] = [
            {
                "name": "SQL Safety Validation",
                "passed": validation.is_valid,
                "detail": "AST validated as read-only SELECT" if validation.is_valid else "; ".join(validation.errors),
            },
            {
                "name": "Database Execution",
                "passed": result is not None,
                "detail": f"Executed in {result.execution_duration_ms}ms returning {result.row_count} row(s)",
            },
            {
                "name": "Schema Traceability",
                "passed": len(validation.referenced_tables) > 0,
                "detail": f"Tables queried: {', '.join(validation.referenced_tables)}",
            },
        ]

        issues: List[str] = []
        hard_fail = False
        if not validation.is_valid:
            issues.extend(validation.errors)
            hard_fail = True

        # Check join fan-out duplication
        fanout_issue = _detect_join_fanout(sql, schema)
        if fanout_issue:
            checks.append(
                {
                    "name": "Join Fan-Out & Duplication Audit",
                    "passed": False,
                    "detail": fanout_issue,
                }
            )
            issues.append(fanout_issue)
            hard_fail = True
        else:
            checks.append(
                {
                    "name": "Join Fan-Out & Duplication Audit",
                    "passed": True,
                    "detail": "No multi-child join duplication pattern detected.",
                }
            )

        # Check NULL values & duplicate rows across result rows
        total_cells = max(1, result.row_count * max(1, len(result.columns)))
        null_cells = sum(
            1
            for r in result.rows
            for col in result.columns
            if r.get(col) is None
        )
        checks.append(
            {
                "name": "NULL & Completeness Check",
                "passed": result.row_count == 0 or null_cells < total_cells,
                "detail": (
                    f"{null_cells} NULL cell(s) across {result.row_count} row(s)."
                    if null_cells > 0
                    else "No NULL values in returned result cells."
                ),
            }
        )

        # Boundary sanity check on explicit percentage/rate columns
        pct_out_of_bounds: List[str] = []
        for col in result.columns:
            cl = col.lower()
            if any(tok in cl for tok in ("pct", "percent", "percentage", "rate")) and "growth" not in cl:
                for r in result.rows:
                    val = r.get(col)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        if val < 0 or val > 100.01:
                            pct_out_of_bounds.append(f"{col}={val}")
                            break
        if pct_out_of_bounds:
            msg = f"Percentage column out of [0..100] bounds: {', '.join(pct_out_of_bounds)}"
            checks.append({"name": "Calculation Sanity Check", "passed": False, "detail": msg})
            issues.append(msg)
            hard_fail = True

        if result.row_count == 0:
            checks.append(
                {
                    "name": "Non-Empty Result Set",
                    "passed": False,
                    "detail": "Query returned 0 rows; verify filter conditions or acknowledge empty result.",
                }
            )

        effective_q = (resolved_question or question).strip() or question

        # 2. Independent LLM Semantic & Question Alignment Review (limited sample <= 25 rows)
        sample_rows = result.rows[:25]
        system_prompt = (
            "You are the independent Verification Agent of UNIVEX AI.\n"
            "Audit whether the executed SQL and retrieved rows accurately, safely, and completely answer the user's question.\n"
            "Check:\n"
            "1. Did the SQL apply the right filters, joins, groupings, and aggregations matching the user's intent?\n"
            "2. Are there duplicate entities or inflated sums/counts from improper joins?\n"
            "3. If 0 rows returned, is it due to a flawed filter/column guess (recommendation='revise') or genuine absence of matching rows (recommendation='approve')?\n"
            "4. Are requested comparison columns present?\n"
            "Return JSON with: passed (bool), confidence (0..1), issues (list of strings), recommendation ('approve' or 'revise')."
        )
        user_prompt = (
            f"USER QUESTION: {question}\n"
            f"RESOLVED QUESTION: {effective_q}\n\n"
            f"QUERY PLAN: {query_plan.model_dump_json()}\n\n"
            f"EXECUTED SQL:\n{sql}\n\n"
            f"RETURNED COLUMNS: {result.columns}\n"
            f"ROW COUNT: {result.row_count} (truncated={result.truncated})\n"
            f"DETERMINISTIC CHECKS: {json.dumps(checks, default=str)}\n\n"
            f"SAMPLE ROWS (up to 25):\n{json.dumps(sample_rows, default=str)}\n\n"
            f"ANALYTICS SUMMARY:\n{analytics.model_dump_json()}"
        )

        llm_check_dict, llm_meta = call_structured_with_telemetry(
            self.llm,
            agent_id=self.agent_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_model=LLMVerificationCheck,
            temperature=0.0,
        )
        llm_check = LLMVerificationCheck.model_validate(llm_check_dict)

        checks.append(
            {
                "name": "Semantic & Question Alignment Audit",
                "passed": llm_check.passed,
                "detail": (
                    "Result aligns with user intent and retrieved data."
                    if llm_check.passed
                    else "; ".join(llm_check.issues)
                ),
            }
        )
        issues.extend(llm_check.issues)

        overall_passed = validation.is_valid and (not hard_fail) and llm_check.passed
        confidence = round(min(llm_check.confidence, 0.55) if hard_fail else llm_check.confidence, 3)
        report = VerificationReport(
            passed=overall_passed,
            confidence=confidence,
            checks=checks,
            issues=issues,
            recommendation="approve" if overall_passed else ("revise" if hard_fail else llm_check.recommendation),
        )
        duration = (time.perf_counter() - t0) * 1000
        return {
            "verification": report,
            "llm_meta": llm_meta,
            "duration_ms": duration,
        }
