from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel

from app.core.config import AppConfig
from app.database.connection import ReadOnlyDatabaseConnection
from app.database.schema_manager import SchemaManager
from app.orchestration.workflow import UnivexWorkflowRunner
from app.services.event_bus import TelemetryAndHistoryStore


class ScriptedTestLLM:
    """Deterministic LLM adapter for testing real LangGraph + real SQLite execution + recovery loops."""

    def __init__(self, *, inject_validation_error: bool = False, inject_exec_error: bool = False, inject_verification_revise: bool = False) -> None:
        self.inject_validation_error = inject_validation_error
        self.inject_exec_error = inject_exec_error
        self.inject_verification_revise = inject_verification_revise
        self.sql_attempts = 0
        self.verify_attempts = 0

    def is_configured(self) -> bool:
        return True

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        return "Grounded response"

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Optional[Type[BaseModel]] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        name = schema_model.__name__ if schema_model else ""

        if name == "SupervisorDecision":
            return {"action": "proceed", "clarification_question": "", "reasoning": "Clear university query."}

        if name == "QueryPlan":
            q_section = user_prompt.split("CURRENT QUESTION:")[-1]
            q_lower = q_section.lower()
            if "salar" in q_lower or "hostel" in q_lower:
                return {
                    "intent": "Lookup unsupported entity",
                    "is_answerable": False,
                    "needs_clarification": False,
                    "unanswerable_reason": "The database does not contain faculty salary or hostel tables/columns.",
                    "target_tables": [],
                    "preferred_chart": "none",
                }
            if "fee" in q_lower:
                return {
                    "intent": "Compare fee payments by status",
                    "is_answerable": True,
                    "needs_clarification": False,
                    "target_tables": ["fee_payments"],
                    "aggregations": ["COUNT(*)", "SUM(amount_paid)"],
                    "group_by": ["payment_status"],
                    "preferred_chart": "pie",
                }
            if "two largest" in q_lower or "that comparison as a chart" in q_lower:
                return {
                    "intent": "Follow-up comparison of top two departments",
                    "is_answerable": True,
                    "needs_clarification": False,
                    "target_tables": ["students"],
                    "aggregations": ["COUNT(*)"],
                    "group_by": ["department"],
                    "order_by": ["student_count DESC"],
                    "limit": 2,
                    "preferred_chart": "bar",
                }
            return {
                "intent": "Compare student counts and exam marks by department",
                "is_answerable": True,
                "needs_clarification": False,
                "target_tables": ["students", "assessments"],
                "joins": ["assessments.student_id = students.student_id"],
                "aggregations": ["COUNT(DISTINCT students.student_id)", "ROUND(AVG(assessments.exam_marks), 2)"],
                "group_by": ["students.department"],
                "preferred_chart": "bar",
            }

        if name == "GeneratedSQLOutput":
            self.sql_attempts += 1
            if self.inject_validation_error and self.sql_attempts == 1:
                return {
                    "sql": "SELECT department, AVG(nonexistent_col) FROM students GROUP BY department",
                    "sql_explanation": "Intentionally invalid column to test validation recovery.",
                }
            if self.inject_exec_error and self.sql_attempts == 1:
                return {
                    "sql": "SELECT s.department, UNKNOWN_FUNC(s.student_id) FROM students s GROUP BY s.department",
                    "sql_explanation": "Intentionally invalid SQLite function to test execution recovery.",
                }

            q_section = user_prompt.split("USER QUESTION:")[-1].split("QUERY PLAN:")[0]
            q_lower = q_section.lower()
            if "fee" in q_lower:
                return {
                    "sql": (
                        "SELECT payment_status, COUNT(*) AS student_count, "
                        "ROUND(SUM(amount_paid), 2) AS total_paid "
                        "FROM fee_payments GROUP BY payment_status ORDER BY student_count DESC"
                    ),
                    "sql_explanation": "Aggregates fee payments by payment status.",
                }
            if "two largest" in q_lower or "top two" in q_lower or "that comparison" in q_lower:
                return {
                    "sql": (
                        "SELECT department, COUNT(*) AS student_count "
                        "FROM students GROUP BY department ORDER BY student_count DESC LIMIT 2"
                    ),
                    "sql_explanation": "Selects the two largest departments by student count.",
                }
            return {
                "sql": (
                    "SELECT s.department, COUNT(DISTINCT s.student_id) AS student_count, "
                    "ROUND(AVG(a.exam_marks), 2) AS avg_exam_marks "
                    "FROM students s JOIN assessments a ON s.student_id = a.student_id "
                    "GROUP BY s.department ORDER BY avg_exam_marks DESC"
                ),
                "sql_explanation": "Joins students and assessments to compare student counts and average exam marks per department.",
            }

        if name == "LLMVerificationCheck":
            self.verify_attempts += 1
            if self.inject_verification_revise and self.verify_attempts == 1:
                return {
                    "passed": False,
                    "confidence": 0.4,
                    "issues": ["Please ensure department counts and averages are both included."],
                    "recommendation": "revise",
                }
            return {
                "passed": True,
                "confidence": 0.96,
                "issues": [],
                "recommendation": "approve",
            }

        if name == "ResponseNarrativeOutput":
            return {
                "answer": "Analysis completed using live SQLite execution.",
                "chart_type": "bar",
                "chart_title": "Department Performance",
                "chart_subtitle": "Live database result",
                "x_key": None,
                "y_keys": [],
                "follow_up_suggestions": ["Compare the two largest categories"],
            }

        return {}


def test_multitable_join_aggregation_and_chart_generation(
    test_config: AppConfig,
    db_connection: ReadOnlyDatabaseConnection,
    schema_manager: SchemaManager,
) -> None:
    store = TelemetryAndHistoryStore()
    runner = UnivexWorkflowRunner(
        config=test_config,
        llm=ScriptedTestLLM(),
        connection=db_connection,
        schema_manager=schema_manager,
        store=store,
    )

    resp = runner.execute("Compare average exam marks and student counts across departments", session_id="s1")
    assert resp.status == "completed"
    assert resp.validation is not None and resp.validation.is_valid is True
    assert resp.verification is not None and resp.verification.passed is True
    assert resp.result is not None and resp.result.row_count == 3
    assert resp.analytics is not None and len(resp.analytics.comparisons) == 2
    assert resp.chart is not None and resp.chart.chart_type == "bar"
    assert len(resp.chart.data) == 3

    # Verify exact DB values match real database (BCA=84, BSc Data Science=84, MCA=82)
    by_dept = {r["department"]: r for r in resp.result.rows}
    assert by_dept["BCA"]["student_count"] == 84
    assert by_dept["BSc Data Science"]["student_count"] == 84
    assert by_dept["MCA"]["student_count"] == 82
    assert by_dept["BSc Data Science"]["avg_exam_marks"] == 41.84

    # Verify real agent telemetry was recorded across all 9 stages
    agent_ids = {ev.agent_id for ev in resp.agent_events}
    assert {
        "supervisor",
        "schema_intelligence",
        "query_planning",
        "sql_generation",
        "sql_validation",
        "database_execution",
        "analytics_insight",
        "verification",
        "response_visualization",
    }.issubset(agent_ids)


def test_validation_execution_and_verification_recovery_loops(
    test_config: AppConfig,
    db_connection: ReadOnlyDatabaseConnection,
    schema_manager: SchemaManager,
) -> None:
    # 1. Validation recovery
    llm_val = ScriptedTestLLM(inject_validation_error=True)
    runner_val = UnivexWorkflowRunner(
        config=test_config,
        llm=llm_val,
        connection=db_connection,
        schema_manager=schema_manager,
        store=TelemetryAndHistoryStore(),
    )
    r1 = runner_val.execute("Compare exam marks by department")
    assert r1.status == "completed"
    assert llm_val.sql_attempts == 2

    # 2. Execution recovery
    llm_exec = ScriptedTestLLM(inject_exec_error=True)
    runner_exec = UnivexWorkflowRunner(
        config=test_config,
        llm=llm_exec,
        connection=db_connection,
        schema_manager=schema_manager,
        store=TelemetryAndHistoryStore(),
    )
    r2 = runner_exec.execute("Compare exam marks by department")
    assert r2.status == "completed"
    assert llm_exec.sql_attempts == 2

    # 3. Verification revision loop
    llm_ver = ScriptedTestLLM(inject_verification_revise=True)
    runner_ver = UnivexWorkflowRunner(
        config=test_config,
        llm=llm_ver,
        connection=db_connection,
        schema_manager=schema_manager,
        store=TelemetryAndHistoryStore(),
    )
    r3 = runner_ver.execute("Compare exam marks by department")
    assert r3.status == "completed"
    assert llm_ver.verify_attempts == 2


def test_insufficient_data_ambiguous_and_followup_context(
    test_config: AppConfig,
    db_connection: ReadOnlyDatabaseConnection,
    schema_manager: SchemaManager,
) -> None:
    store = TelemetryAndHistoryStore()
    runner = UnivexWorkflowRunner(
        config=test_config,
        llm=ScriptedTestLLM(),
        connection=db_connection,
        schema_manager=schema_manager,
        store=store,
    )

    # Insufficient data
    r_missing = runner.execute("What are the average faculty salaries?")
    assert r_missing.status == "insufficient_data"
    assert "does not contain" in r_missing.answer.lower() or "insufficient data" in r_missing.answer.lower()

    # Ambiguous with empty session
    r_ambig = runner.execute("Compare them", session_id="fresh_session")
    assert r_ambig.status == "clarification_needed"

    # Follow-up chain preserving session context
    r_turn1 = runner.execute("Show fee payment status breakdown", session_id="followup_sess")
    assert r_turn1.status == "completed"
    assert r_turn1.result is not None and r_turn1.result.row_count == 2

    r_turn2 = runner.execute("Compare the two largest categories", session_id="followup_sess")
    assert r_turn2.status == "completed"
    assert r_turn2.result is not None and r_turn2.result.row_count == 2
    assert len(store.get_session_context("followup_sess")) == 2


def test_verification_fanout_detection_and_chart_types(
    schema_manager: SchemaManager,
) -> None:
    from app.agents.verification_agent import _detect_join_fanout
    from app.agents.response_agent import build_chart_from_result
    from app.models.schemas import QueryResultData

    schema = schema_manager.get_schema()

    # Flat 2-child join with SUM/AVG must trigger fan-out warning
    unsafe_sql = (
        "SELECT s.department, SUM(fp.amount_paid) AS fees, AVG(a.exam_marks) AS avg_exam "
        "FROM students s JOIN fee_payments fp ON s.student_id = fp.student_id "
        "JOIN assessments a ON s.student_id = a.student_id GROUP BY s.department"
    )
    assert _detect_join_fanout(unsafe_sql, schema) is not None

    # Safe CTE pre-aggregated join passes cleanly
    safe_sql = (
        "WITH fee_cte AS (SELECT student_id, SUM(amount_paid) AS paid FROM fee_payments GROUP BY student_id), "
        "ass_cte AS (SELECT student_id, AVG(exam_marks) AS avg_exam FROM assessments GROUP BY student_id) "
        "SELECT s.department, SUM(f.paid), AVG(a.avg_exam) FROM students s "
        "JOIN fee_cte f ON s.student_id = f.student_id JOIN ass_cte a ON s.student_id = a.student_id GROUP BY s.department"
    )
    assert _detect_join_fanout(safe_sql, schema) is None

    # Scatter and donut chart generation
    res_scatter = QueryResultData(
        columns=["student_id", "internal_marks", "exam_marks"],
        rows=[
            {"student_id": "U0001", "internal_marks": 20.0, "exam_marks": 45.0},
            {"student_id": "U0002", "internal_marks": 25.0, "exam_marks": 60.0},
        ],
        row_count=2,
    )
    scatter_spec = build_chart_from_result(
        result=res_scatter,
        chart_type="scatter",
        title="Internal vs Exam Marks",
        subtitle="Sample",
        requested_x="internal_marks",
        requested_y=["exam_marks"],
    )
    assert scatter_spec.chart_type == "scatter"
    assert scatter_spec.x_key == "internal_marks"

    res_donut = QueryResultData(
        columns=["payment_status", "cnt"],
        rows=[{"payment_status": "Paid", "cnt": 64}, {"payment_status": "Partial", "cnt": 186}],
        row_count=2,
    )
    donut_spec = build_chart_from_result(
        result=res_donut,
        chart_type="donut",
        title="Fee Status",
        subtitle="Sample",
        requested_x="payment_status",
        requested_y=["cnt"],
    )
    assert donut_spec.chart_type == "donut"
