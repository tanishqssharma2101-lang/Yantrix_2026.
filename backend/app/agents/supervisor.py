from __future__ import annotations

import json
import time
from typing import Any, Dict

from pydantic import BaseModel, Field

from app.agents.base import call_structured_with_telemetry
from app.services.llm_service import LLMClientProtocol
from app.services.provider_factory import LLMNotConfiguredError


class SupervisorDecision(BaseModel):
    action: str = Field(description="One of: proceed, clarify")
    resolved_question: str = Field(
        default="",
        description="Standalone rewritten question resolving pronouns/typos/follow-ups from session context.",
    )
    complexity: str = Field(
        default="simple",
        description="One of: simple, comparative, analytical",
    )
    clarification_question: str = ""
    reasoning: str = ""


class SupervisorAgent:
    """Agent 1: Central orchestrator that evaluates intent, conversational references, and workflow gates."""

    agent_id = "supervisor"

    def __init__(self, llm: LLMClientProtocol) -> None:
        self.llm = llm

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        question = (state.get("question") or "").strip()
        history = state.get("session_context") or []

        if not question:
            return {
                "status": "clarification_needed",
                "final_answer": "Please enter a question about the university database.",
                "supervisor_decision": "clarify",
                "resolved_question": "",
                "question_complexity": "simple",
                "duration_ms": (time.perf_counter() - t0) * 1000,
            }

        if not self.llm.is_configured():
            raise LLMNotConfiguredError(
                "No AI provider API key is configured. Please configure GEMINI_API_KEY or GROQ_API_KEY in backend/.env or via Settings."
            )

        user_role = (state.get("user_role") or "admin").lower()
        entities_hint = (
            "students, courses, assessments, or attendance"
            if user_role == "faculty"
            else "students, courses, assessments, attendance, or fee payments"
        )
        words = question.lower().split()
        ambiguous_tokens = {"it", "its", "that", "those", "them", "this", "compare", "same", "they", "their"}
        if not history and len(words) <= 4 and any(w.strip("?.!,") in ambiguous_tokens for w in words):
            return {
                "status": "clarification_needed",
                "final_answer": (
                    "Your question seems to reference earlier context, but there are no prior queries in this session. "
                    f"Could you specify which university entities (for example: {entities_hint}) you would like to analyze?"
                ),
                "supervisor_decision": "clarify",
                "resolved_question": question,
                "question_complexity": "simple",
                "duration_ms": (time.perf_counter() - t0) * 1000,
            }

        history_text = ""
        if history:
            recent = history[-4:]
            history_blocks = []
            for idx, h in enumerate(recent, 1):
                rows_preview = json.dumps(h.get("sample_rows") or [], default=str)
                history_blocks.append(
                    f"[Turn {idx}] Q: {h.get('question')}\n"
                    f"  SQL: {h.get('sql')}\n"
                    f"  Tables: {h.get('tables_used')} | Columns: {h.get('columns')} | Rows: {h.get('row_count')}\n"
                    f"  Top Rows: {rows_preview}\n"
                    f"  Answer Excerpt: {(h.get('answer') or '')[:350]}"
                )
            history_text = "\n".join(history_blocks)

        system_prompt = (
            "You are the Supervisor Agent of UNIVEX AI (Autonomous University Intelligence System).\n"
            "Analyze the user's current question along with Recent Session Context (previous questions, SQL, rows, and answers).\n\n"
            "Responsibilities:\n"
            "1. Decide 'action':\n"
            "   - 'proceed': route to Schema Intelligence & Query Planning (use for all valid university questions, follow-ups, database overviews, comparisons, and even out-of-scope domain checks so Schema Intelligence can verify data availability).\n"
            "   - IMPORTANT FOLLOW-UP RULE: When Recent Session Context has a previous query with a clear metric (e.g., 'Show student counts across departments' followed by 'Which department has the highest number?' or 'Which one is lowest?'), ALWAYS choose 'proceed' and resolve 'highest/lowest number' to that previous metric (e.g., 'Which department(s) have the highest student count?'), even if two entities are tied for first! Do NOT ask which metric they want when the previous turn already established it!\n"
            "   - 'clarify': ONLY when a question has NO clear metric in history OR uses a singular pronoun ('compare its attendance', 'show that department') when the previous turn's Top Rows show multiple tied winners for that rank.\n"
            "2. Produce 'resolved_question': a self-contained natural-language question.\n"
            "   - Resolve pronouns/references ('it', 'its', 'that department', 'them', 'highest one', 'the top course') using explicit entities/values from Recent Session Context.\n"
            "   - Silently normalize obvious spelling typos or abbreviations ('studnts'->'students', 'dept'->'department', 'attendence'->'attendance', 'avg'->'average').\n"
            "   - Keep the original scope if it is already standalone.\n"
            "3. Classify 'complexity': 'simple' (direct count/lookup), 'comparative' (comparing categories/departments/courses), or 'analytical' (multi-table analysis, rankings, correlations, trends).\n"
            "Return JSON with: action, resolved_question, complexity, clarification_question, reasoning."
        )
        user_prompt = (
            f"User Question: {question}\n\n"
            f"Recent Session Context:\n{history_text or '(none)'}"
        )

        decision_data, llm_meta = call_structured_with_telemetry(
            self.llm,
            agent_id=self.agent_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_model=SupervisorDecision,
            temperature=0.0,
        )
        decision = SupervisorDecision.model_validate(decision_data)
        resolved_q = (decision.resolved_question or question).strip() or question
        complexity = decision.complexity if decision.complexity in ("simple", "comparative", "analytical") else "simple"
        duration = (time.perf_counter() - t0) * 1000

        if decision.action == "clarify" and decision.clarification_question:
            return {
                "status": "clarification_needed",
                "final_answer": decision.clarification_question,
                "supervisor_decision": "clarify",
                "supervisor_reasoning": decision.reasoning,
                "resolved_question": resolved_q,
                "question_complexity": complexity,
                "llm_meta": llm_meta,
                "duration_ms": duration,
            }

        return {
            "status": "running",
            "supervisor_decision": "proceed",
            "supervisor_reasoning": decision.reasoning or "Routing to Schema Intelligence Agent.",
            "resolved_question": resolved_q,
            "question_complexity": complexity,
            "llm_meta": llm_meta,
            "duration_ms": duration,
        }
