from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from app.agents.base import call_structured_with_telemetry
from app.models.schemas import QueryPlan
from app.services.llm_service import LLMClientProtocol


class QueryPlanningAgent:
    """Agent 3: Translates natural language questions into structured relational query plans."""

    agent_id = "query_planning"

    def __init__(self, llm: LLMClientProtocol) -> None:
        self.llm = llm

    def run(
        self,
        *,
        question: str,
        resolved_question: Optional[str] = None,
        schema_context: str,
        session_context: Optional[List[Dict[str, Any]]] = None,
        verification_feedback: Optional[List[str]] = None,
        user_role: str = "admin",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        history_lines = []
        for idx, item in enumerate((session_context or [])[-4:], 1):
            rows_json = json.dumps((item.get("sample_rows") or [])[:5], default=str)
            history_lines.append(
                f"[Turn {idx}] Q: {item.get('question')}\n"
                f"SQL: {item.get('sql')}\n"
                f"Columns: {item.get('columns')} | Rows ({item.get('row_count')}): {rows_json}\n"
                f"Answer Summary: {(item.get('answer') or '')[:350]}"
            )
        history_block = "\n---\n".join(history_lines) if history_lines else "(none)"

        feedback_block = ""
        if verification_feedback:
            feedback_block = (
                "\n\nPREVIOUS VERIFICATION ISSUES TO FIX:\n- "
                + "\n- ".join(verification_feedback)
            )

        effective_question = (resolved_question or question).strip() or question

        rbac_block = ""
        if user_role == "faculty":
            rbac_block = (
                "\n\nROLE-BASED PERMISSION SCOPE (FACULTY):\n"
                "- The user is FACULTY. They can analyze academic tables (`students`, `courses`, `enrollments`, `assessments`, `attendance`), but CANNOT access financial fee records (`fee_payments`).\n"
                "- If they ask for fee payment / financial records, set is_answerable=false and explain in unanswerable_reason that financial fee records require Admin or Staff permissions."
            )

        system_prompt = (
            "You are the Query Planning Agent for UNIVEX AI.\n"
            "Given the LIVE SQLite database schema (with row counts, NULLs, dates, ranges, FK cardinalities) and the user's question (plus session history),\n"
            "produce a structured QueryPlan.\n\n"
            "Planning Rules:\n"
            "1. Only reference tables and columns that genuinely exist in the live schema. Never hallucinate columns.\n"
            "2. Populate target_tables, required_columns, joins, filters, aggregations, group_by, order_by, limit, and execution_steps.\n"
            "3. For database-wide table/record count overviews, list ALL discovered tables in target_tables and plan a UNION ALL count query.\n"
            "4. MULTI-TABLE CARDINALITY SAFETY: If the question combines metrics from two or more 1:N child tables (e.g., fee_payments + assessments, or attendance + assessments), explicitly instruct in execution_steps/joins to pre-aggregate each child table in a separate CTE keyed by student_id or course_id before joining!\n"
            "5. If the user asks for entities/attributes NOT available anywhere in the live schema (e.g., faculty salaries, hostel rooms, library books, GPA, scholarships, guardian phone numbers), set is_answerable=false and explain clearly in unanswerable_reason which requested concepts do not exist in the current university database.\n"
            "6. If the question references prior turns ('highest', 'its attendance', 'compare them'), resolve exact entity names and filters from RECENT SESSION CONTEXT.\n"
            "7. If genuinely ambiguous after checking session context (for example, a singular follow-up when two entities are tied), set needs_clarification=true and provide a clear clarification_question.\n"
            "8. Intelligently choose preferred_chart:\n"
            "   - 'bar': department/course/fee/marks comparisons, rankings, counts\n"
            "   - 'donut' or 'pie': share/percentage breakdowns with <= 8 categories (payment_status, attendance bands, course shares)\n"
            "   - 'line' or 'area': trends over years/semesters/dates\n"
            "   - 'scatter': relationship/correlation between two numerical metrics across entities (e.g. internal_marks vs exam_marks, attendance vs marks)\n"
            "   - 'table' or 'none': scalar values, detailed rosters, or table inventories."
        )

        q_block = (
            f"ORIGINAL QUESTION:\n{question}\n\nRESOLVED INTERPRETATION:\n{effective_question}"
            if effective_question != question
            else f"CURRENT QUESTION:\n{question}"
        )

        user_prompt = (
            f"LIVE DATABASE SCHEMA:\n{schema_context}\n\n"
            f"RECENT SESSION CONTEXT:\n{history_block}\n\n"
            f"{q_block}"
            f"{rbac_block}"
            f"{feedback_block}"
        )

        plan_dict, llm_meta = call_structured_with_telemetry(
            self.llm,
            agent_id=self.agent_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_model=QueryPlan,
            temperature=0.05,
        )
        plan = QueryPlan.model_validate(plan_dict)
        duration = (time.perf_counter() - t0) * 1000
        return {
            "query_plan": plan,
            "llm_meta": llm_meta,
            "duration_ms": duration,
        }
