from __future__ import annotations

import hmac
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from app.api.auth_helpers import require_auth
from app.core.config import persist_secret_settings
from app.database.connection import DatabaseUnavailableError
from app.models.schemas import (
    AIConfigurationResponse,
    AIProviderHealthItem,
    AITestConnectionRequest,
    AITestConnectionResponse,
    AIUsageSummary,
    AgentActivityEvent,
    AgentStatusResponse,
    DashboardOverviewResponse,
    DatabaseSchemaResponse,
    DatabaseStatusResponse,
    QueryExecuteRequest,
    QueryExecuteResponse,
    QueryHistoryItem,
    SettingsResponse,
    SettingsUpdateRequest,
    TokenUsageSummary,
    utc_now_iso,
)
from app.services.api_health import mask_secret
from app.services.container import AppContainer
from app.services.llm_service import ConfigurableLLMService
from app.services.provider_factory import LLMError


def _container(request: Request) -> AppContainer:
    return request.app.state.container


def _authorize_config_change(request: Request, c: AppContainer) -> None:
    expected = c.config.admin_config_token
    if not expected:
        return
    header_tok = (request.headers.get("x-admin-token") or "").strip()
    auth_header = (request.headers.get("authorization") or "").strip()
    if not header_tok and auth_header.lower().startswith("bearer "):
        header_tok = auth_header[7:].strip()
    if not header_tok:
        raise HTTPException(
            status_code=401,
            detail="Admin configuration token is required to modify AI provider settings.",
        )
    if not hmac.compare_digest(header_tok, expected):
        raise HTTPException(
            status_code=403,
            detail="Invalid admin configuration token.",
        )


def _validate_api_key_format(raw_key: str, provider: str) -> str:
    cleaned = raw_key.strip()
    if len(cleaned) < 12 or re.search(r"\s", cleaned):
        raise HTTPException(
            status_code=422,
            detail=f"Invalid {provider} API key format (must be at least 12 non-whitespace characters).",
        )
    return cleaned


router = APIRouter(prefix="/api")


@router.get("/health")
def get_health(request: Request) -> Dict[str, Any]:
    c = _container(request)
    c.sync_env_keys_if_needed()
    db_status = c.schema_manager.get_status()
    auth_ok = c.auth_db.ping()
    return {
        "status": "healthy" if (db_status.connected and auth_ok) else "degraded",
        "app_name": c.config.app_name,
        "version": c.config.app_version,
        "database_connected": db_status.connected,
        "auth_database_connected": auth_ok,
        "auth_database_backend": "postgresql" if c.auth_db._is_postgres else "sqlite",
        "read_only": True,
        "llm_provider": c.config.ai_provider,
        "ai_provider": c.config.ai_provider,
        "enable_fallback": c.config.enable_fallback,
        "llm_configured": c.llm.is_configured(),
        "auth_required": c.config.auth_required,
        "timestamp": utc_now_iso(),
    }


@router.get("/database/status", response_model=DatabaseStatusResponse)
def get_database_status(request: Request) -> DatabaseStatusResponse:
    require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    status = _container(request).schema_manager.get_status()
    return status.model_copy(update={"database_path": Path(status.database_path).name})


@router.get("/database/schema", response_model=DatabaseSchemaResponse)
def get_database_schema(
    request: Request,
    refresh: bool = Query(default=False, description="Force live schema re-introspection"),
) -> DatabaseSchemaResponse:
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    c = _container(request)
    try:
        schema = c.schema_manager.get_schema(force_refresh=refresh)
        safe_path = Path(schema.database_path).name
        if user.role == "faculty":
            filtered_tables = [t for t in schema.tables if t.name.lower() != "fee_payments"]
            filtered_rels = [
                r
                for r in schema.relationships
                if r.from_table.lower() != "fee_payments" and r.to_table.lower() != "fee_payments"
            ]
            return schema.model_copy(
                update={
                    "database_path": safe_path,
                    "tables": filtered_tables,
                    "relationships": filtered_rels,
                    "total_tables": len(filtered_tables),
                    "total_records": sum(t.row_count for t in filtered_tables),
                }
            )
        return schema.model_copy(update={"database_path": safe_path})
    except DatabaseUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/database/tables")
def get_database_tables(
    request: Request,
    refresh: bool = Query(default=False),
) -> Dict[str, Any]:
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    c = _container(request)
    try:
        schema = c.schema_manager.get_schema(force_refresh=refresh)
        tables = schema.tables
        rels = schema.relationships
        if user.role == "faculty":
            tables = [t for t in tables if t.name.lower() != "fee_payments"]
            rels = [r for r in rels if r.from_table.lower() != "fee_payments"]
        return {
            "database_name": schema.database_name,
            "total_tables": len(tables),
            "total_records": sum(t.row_count for t in tables),
            "tables": [t.model_dump() for t in tables],
            "relationships": [r.model_dump() for r in rels],
        }
    except DatabaseUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/database/tables/{table_name}/preview")
def get_table_preview(
    request: Request,
    table_name: str,
    limit: int = Query(default=15, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    if user.role == "faculty" and table_name.strip().lower() == "fee_payments":
        raise HTTPException(
            status_code=403,
            detail="Access denied: financial table 'fee_payments' requires Admin or Staff permissions.",
        )
    c = _container(request)
    try:
        schema = c.schema_manager.get_schema()
        matching = next((t for t in schema.tables if t.name.lower() == table_name.lower()), None)
        if not matching:
            raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found.")
        quoted = '"' + matching.name.replace('"', '""') + '"'
        with c.connection.connect(allow_introspection_pragmas=False) as conn:
            cur = conn.cursor()
            cur.execute(f"SELECT * FROM {quoted} LIMIT ? OFFSET ?", (limit, offset))
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = [{col: r[idx] for idx, col in enumerate(cols)} for r in cur.fetchall()]
        return {
            "table": matching.name,
            "columns": cols,
            "rows": rows,
            "limit": limit,
            "offset": offset,
            "total_row_count": matching.row_count,
        }
    except DatabaseUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/dashboard/overview", response_model=DashboardOverviewResponse)
def get_dashboard_overview(request: Request) -> DashboardOverviewResponse:
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    c = _container(request)
    db_status = c.schema_manager.get_status()
    entities: List[Dict[str, Any]] = []
    if db_status.connected:
        try:
            schema = c.schema_manager.get_schema()
            for tbl in schema.tables:
                if user.role == "faculty" and tbl.name.lower() == "fee_payments":
                    continue
                entities.append(
                    {
                        "name": tbl.name,
                        "row_count": tbl.row_count,
                        "column_count": len(tbl.columns),
                        "primary_keys": tbl.primary_keys,
                        "foreign_key_count": len(tbl.foreign_keys),
                    }
                )
        except Exception:
            pass

    is_admin = user.role == "admin"
    uid_scope = None if is_admin else user.user_id
    recent_queries = c.auth_db.list_query_history(limit=8, user_id=uid_scope)
    if not recent_queries:
        recent_queries = c.store.get_history(limit=8, user_id=uid_scope)
    recent_events = c.store.get_recent_events(limit=15, user_id=uid_scope)
    stats = c.auth_db.get_user_query_stats(user_id=uid_scope)
    if stats["total_queries"] == 0:
        mem_hist = c.store.get_history(limit=200, user_id=uid_scope)
        if mem_hist:
            tot = len(mem_hist)
            stats = {
                "total_queries": tot,
                "completed_queries": sum(1 for i in mem_hist if i.status == "completed"),
                "verified_queries": sum(1 for i in mem_hist if i.verification_passed is True),
                "avg_total_duration_ms": round(sum(i.total_duration_ms for i in mem_hist) / tot, 2),
                "total_agent_events": len(recent_events),
            }
        else:
            stats["total_agent_events"] = len(recent_events)
    else:
        stats["total_agent_events"] = len(recent_events)
    return DashboardOverviewResponse(
        database=db_status.model_copy(update={"database_path": Path(db_status.database_path).name}),
        entities=entities,
        recent_queries=recent_queries,
        recent_agent_events=recent_events,
        stats=stats,
        system_health={
            "backend": "online",
            "database_mode": "read_only",
            "sql_validator": "sqlglot + sqlite_authorizer",
            "llm_provider": c.config.llm_provider,
            "llm_configured": c.llm.is_configured(),
            "active_agents": len(c.store.get_agents_status()["agents"]),
            "role": user.role,
        },
    )


@router.get("/analytics/overview")
def get_analytics_overview(request: Request) -> Dict[str, Any]:
    """Dynamically computes live database distributions & metrics strictly from existing tables."""
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    c = _container(request)
    try:
        schema = c.schema_manager.get_schema()
    except DatabaseUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    visible_tables = (
        [t for t in schema.tables if t.name.lower() != "fee_payments"]
        if user.role == "faculty"
        else schema.tables
    )
    table_names = {t.name.lower(): t for t in visible_tables}
    insights: Dict[str, Any] = {
        "database_name": schema.database_name,
        "total_tables": len(visible_tables),
        "total_records": sum(t.row_count for t in visible_tables),
        "charts": [],
        "table_summaries": [],
        "comparisons": [],
    }

    # 1. Numeric profiling per discovered table (for statistical summary table)
    for tbl in visible_tables:
        num_summaries: Dict[str, Any] = {}
        for col in tbl.columns:
            if col.numeric_summary and not col.primary_key:
                num_summaries[col.name] = col.numeric_summary

        insights["table_summaries"].append(
            {
                "table": tbl.name,
                "row_count": tbl.row_count,
                "numeric_columns": num_summaries,
            }
        )

    try:
        with c.connection.connect(allow_introspection_pragmas=False) as conn:
            cur = conn.cursor()

            # 2. Meaningful domain-aware SQLite charts when corresponding tables exist,
            # falling back to dynamic categorical TEXT discovery for unknown schemas.
            if "students" in table_names:
                rows = cur.execute(
                    """
                    SELECT department, COUNT(*) AS student_count
                    FROM students
                    GROUP BY department
                    ORDER BY student_count DESC
                    """
                ).fetchall()
                insights["charts"].append(
                    {
                        "id": "students_by_department",
                        "title": "Students by Department",
                        "source_table": "students",
                        "chart_type": "bar",
                        "x_key": "department",
                        "y_key": "student_count",
                        "x_label": "Department",
                        "y_label": "Student Count",
                        "data": [dict(r) for r in rows],
                    }
                )

            if "enrollments" in table_names and "courses" in table_names:
                rows = cur.execute(
                    """
                    SELECT c.course_name AS course_name,
                           COUNT(e.enrollment_id) AS enrolled_students
                    FROM courses c
                    LEFT JOIN enrollments e ON c.course_id = e.course_id
                    GROUP BY c.course_id, c.course_name
                    ORDER BY enrolled_students DESC
                    """
                ).fetchall()
                insights["charts"].append(
                    {
                        "id": "course_enrollment_distribution",
                        "title": "Student Enrollments by Course",
                        "source_table": "courses + enrollments",
                        "chart_type": "donut",
                        "x_key": "course_name",
                        "y_key": "enrolled_students",
                        "x_label": "Course",
                        "y_label": "Enrolled Students",
                        "data": [dict(r) for r in rows],
                    }
                )

            # Fee analytics permitted for Admin and Staff operational roles (restricted for Faculty)
            if user.role in ("admin", "staff") and "fee_payments" in table_names:
                rows = cur.execute(
                    """
                    SELECT payment_status,
                           COUNT(*) AS student_count,
                           ROUND(SUM(amount_paid), 2) AS total_collected
                    FROM fee_payments
                    GROUP BY payment_status
                    ORDER BY student_count DESC
                    """
                ).fetchall()
                insights["charts"].append(
                    {
                        "id": "fee_payment_status_distribution",
                        "title": "Fee Payment Status Breakdown",
                        "source_table": "fee_payments",
                        "chart_type": "donut",
                        "x_key": "payment_status",
                        "y_key": "student_count",
                        "x_label": "Payment Status",
                        "y_label": "Students",
                        "data": [dict(r) for r in rows],
                    }
                )

            if "attendance" in table_names:
                rows = cur.execute(
                    """
                    SELECT CASE
                               WHEN (100.0 * classes_attended / total_classes) >= 75 THEN 'Regular (>=75%)'
                               WHEN (100.0 * classes_attended / total_classes) >= 60 THEN 'Moderate (60-74%)'
                               ELSE 'Low (<60%)'
                           END AS attendance_tier,
                           COUNT(*) AS record_count
                    FROM attendance
                    GROUP BY attendance_tier
                    ORDER BY record_count DESC
                    """
                ).fetchall()
                insights["charts"].append(
                    {
                        "id": "attendance_tier_distribution",
                        "title": "Attendance Health Distribution",
                        "source_table": "attendance",
                        "chart_type": "pie",
                        "x_key": "attendance_tier",
                        "y_key": "record_count",
                        "x_label": "Attendance Tier",
                        "y_label": "Records",
                        "data": [dict(r) for r in rows],
                    }
                )

            # Fallback generic TEXT categorical profiling for any extra non-standard tables
            handled_tables = {"students", "courses", "enrollments", "fee_payments", "attendance", "assessments"}
            for tbl in visible_tables:
                if tbl.name.lower() in handled_tables:
                    continue
                qt = '"' + tbl.name.replace('"', '""') + '"'
                cat_col = next(
                    (
                        col
                        for col in tbl.columns
                        if not col.primary_key
                        and "TEXT" in (col.data_type or "").upper()
                        and col.distinct_count is not None
                        and 2 <= col.distinct_count <= 10
                        and not col.name.lower().endswith("_id")
                    ),
                    None,
                )
                if cat_col:
                    qc = '"' + cat_col.name.replace('"', '""') + '"'
                    rows = cur.execute(
                        f"SELECT {qc} AS category, COUNT(*) AS count FROM {qt} GROUP BY {qc} ORDER BY count DESC LIMIT 10"
                    ).fetchall()
                    insights["charts"].append(
                        {
                            "id": f"dist_{tbl.name}_{cat_col.name}",
                            "title": f"{tbl.name.replace('_', ' ').title()} by {cat_col.name.replace('_', ' ').title()}",
                            "source_table": tbl.name,
                            "chart_type": "pie" if len(rows) <= 4 else "bar",
                            "x_key": "category",
                            "y_key": "count",
                            "data": [{"category": str(r["category"]), "count": int(r["count"])} for r in rows],
                        }
                    )

            if "students" in table_names and "assessments" in table_names:
                cohort_rows = cur.execute(
                    """
                    SELECT s.admission_year AS admission_year,
                           COUNT(DISTINCT s.student_id) AS students,
                           ROUND(AVG(a.exam_marks), 2) AS avg_exam_marks
                    FROM students s
                    JOIN assessments a ON s.student_id = a.student_id
                    GROUP BY s.admission_year
                    ORDER BY s.admission_year ASC
                    """
                ).fetchall()
                insights["charts"].append(
                    {
                        "id": "trend_admission_year",
                        "title": "Student Cohort & Exam Performance by Admission Year",
                        "source_table": "students + assessments",
                        "chart_type": "line",
                        "x_key": "admission_year",
                        "y_keys": ["students", "avg_exam_marks"],
                        "x_label": "Admission Year",
                        "y_label": "Count / Marks",
                        "data": [dict(r) for r in cohort_rows],
                    }
                )

            if "attendance" in table_names and "assessments" in table_names:
                scatter_rows = cur.execute(
                    """
                    SELECT ROUND(100.0 * at.classes_attended / at.total_classes, 2) AS attendance_pct,
                           ROUND(a.exam_marks, 2) AS exam_marks
                    FROM attendance at
                    JOIN assessments a ON at.student_id = a.student_id AND at.course_id = a.course_id
                    LIMIT 120
                    """
                ).fetchall()
                insights["charts"].append(
                    {
                        "id": "scatter_attendance_vs_exam",
                        "title": "Attendance % vs Exam Marks Correlation",
                        "source_table": "attendance + assessments",
                        "chart_type": "scatter",
                        "x_key": "attendance_pct",
                        "y_key": "exam_marks",
                        "x_label": "Attendance (%)",
                        "y_label": "Exam Marks",
                        "data": [dict(r) for r in scatter_rows],
                    }
                )

            if "assessments" in table_names and "students" in table_names:
                rows = cur.execute(
                    """
                    SELECT s.department AS department,
                           ROUND(AVG(a.internal_marks), 2) AS avg_internal,
                           ROUND(AVG(a.exam_marks), 2) AS avg_exam,
                           ROUND(AVG(a.assignment_score), 2) AS avg_assignment
                    FROM assessments a
                    JOIN students s ON a.student_id = s.student_id
                    GROUP BY s.department
                    ORDER BY avg_exam DESC
                    """
                ).fetchall()
                insights["charts"].append(
                    {
                        "id": "cross_dept_assessments",
                        "title": "Internal vs Exam vs Assignment Marks by Department",
                        "source_table": "assessments + students",
                        "chart_type": "bar",
                        "x_key": "department",
                        "y_keys": ["avg_internal", "avg_exam", "avg_assignment"],
                        "x_label": "Department",
                        "y_label": "Average Score",
                        "data": [dict(r) for r in rows],
                    }
                )

            if "attendance" in table_names and "courses" in table_names:
                rows = cur.execute(
                    """
                    SELECT c.course_name AS course_name,
                           ROUND(AVG(100.0 * at.classes_attended / at.total_classes), 2) AS avg_attendance_pct
                    FROM attendance at
                    JOIN courses c ON at.course_id = c.course_id
                    GROUP BY c.course_id, c.course_name
                    ORDER BY avg_attendance_pct DESC
                    """
                ).fetchall()
                insights["charts"].append(
                    {
                        "id": "cross_course_attendance",
                        "title": "Average Attendance % by Course",
                        "source_table": "attendance + courses",
                        "chart_type": "bar",
                        "x_key": "course_name",
                        "y_key": "avg_attendance_pct",
                        "x_label": "Course",
                        "y_label": "Attendance (%)",
                        "data": [dict(r) for r in rows],
                    }
                )

            if user.role in ("admin", "staff") and "fee_payments" in table_names and "students" in table_names:
                rows = cur.execute(
                    """
                    SELECT s.department AS department,
                           ROUND(SUM(fp.total_fees), 2) AS total_fees,
                           ROUND(SUM(fp.amount_paid), 2) AS amount_paid
                    FROM fee_payments fp
                    JOIN students s ON fp.student_id = s.student_id
                    GROUP BY s.department
                    ORDER BY total_fees DESC
                    """
                ).fetchall()
                insights["charts"].append(
                    {
                        "id": "cross_dept_fees",
                        "title": "Fee Collection vs Total Fees by Department",
                        "source_table": "fee_payments + students",
                        "chart_type": "bar",
                        "x_key": "department",
                        "y_keys": ["total_fees", "amount_paid"],
                        "x_label": "Department",
                        "y_label": "Amount (INR)",
                        "data": [dict(r) for r in rows],
                    }
                )
                fee_tot = sum(float(r["total_fees"]) for r in rows)
                fee_paid = sum(float(r["amount_paid"]) for r in rows)
                if fee_tot > 0:
                    insights["comparisons"].append(
                        {
                            "title": "Overall Fee Collection Rate",
                            "value": f"{round((fee_paid / fee_tot) * 100.0, 2)}%",
                            "detail": f"Collected {round(fee_paid):,} of {round(fee_tot):,} total fees across {len(rows)} departments",
                        }
                    )

            if "attendance" in table_names and "students" in table_names:
                att_rows = cur.execute(
                    """
                    SELECT s.department AS department,
                           ROUND(AVG(100.0 * at.classes_attended / at.total_classes), 2) AS avg_att
                    FROM attendance at
                    JOIN students s ON at.student_id = s.student_id
                    GROUP BY s.department
                    ORDER BY avg_att DESC
                    """
                ).fetchall()
                if len(att_rows) >= 2:
                    insights["comparisons"].append(
                        {
                            "title": "Department Attendance Spread",
                            "value": f"{att_rows[0]['department']} ({att_rows[0]['avg_att']}%)",
                            "detail": f"Highest vs lowest ({att_rows[-1]['department']} at {att_rows[-1]['avg_att']}%)",
                        }
                    )
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=f"Analytics query failed: {exc}") from exc

    if user.role == "faculty":
        insights["charts"] = [
            ch for ch in insights["charts"] if "fee" not in (ch.get("source_table") or "").lower()
        ]
        insights["table_summaries"] = [
            ts for ts in insights["table_summaries"] if (ts.get("table") or "").lower() != "fee_payments"
        ]
    return insights


@router.post("/query/execute", response_model=QueryExecuteResponse)
async def execute_query(request: Request, payload: QueryExecuteRequest) -> QueryExecuteResponse:
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=True)
    c = _container(request)
    c.sync_env_keys_if_needed()
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    raw_session = (payload.session_id or "default").strip() or "default"
    scoped_session = f"{user.user_id}:{raw_session}" if c.config.auth_required else raw_session
    resp = await run_in_threadpool(
        c.runner.execute,
        question,
        scoped_session,
        user_id=user.user_id,
        user_role=user.role,
    )
    if c.config.auth_required:
        try:
            c.auth_db.save_query_history(resp, user_id=user.user_id)
        except Exception:
            pass
    return resp


@router.get("/query/history", response_model=List[QueryHistoryItem])
def get_query_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    session_id: Optional[str] = Query(default=None),
) -> List[QueryHistoryItem]:
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    c = _container(request)
    scoped_session = (
        f"{user.user_id}:{session_id}"
        if (session_id and c.config.auth_required)
        else session_id
    )
    uid_scope = None if user.role == "admin" else user.user_id
    persisted = c.auth_db.list_query_history(
        limit=limit, session_id=scoped_session, user_id=uid_scope
    )
    if persisted:
        return persisted
    return c.store.get_history(
        limit=limit,
        session_id=scoped_session,
        user_id=uid_scope,
    )


@router.get("/query/{query_id}", response_model=QueryExecuteResponse)
def get_query_detail(request: Request, query_id: str) -> QueryExecuteResponse:
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    c = _container(request)
    persisted = c.auth_db.get_query_history_detail(query_id)
    if persisted is not None:
        owner, item = persisted
        if user.role != "admin" and owner != user.user_id:
            raise HTTPException(status_code=403, detail="Access denied to another user's query record.")
        return item
    item = c.store.get_query_by_id(query_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Query '{query_id}' not found.")
    owner = c.store.get_query_owner(query_id)
    if user.role != "admin" and owner != user.user_id:
        raise HTTPException(status_code=403, detail="Access denied to another user's query record.")
    return item


@router.get("/agents/status", response_model=AgentStatusResponse)
def get_agents_status(request: Request) -> AgentStatusResponse:
    require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    data = _container(request).store.get_agents_status()
    return AgentStatusResponse(**data)


@router.get("/agents/activity", response_model=List[AgentActivityEvent])
def get_agents_activity(
    request: Request,
    limit: int = Query(default=60, ge=1, le=300),
) -> List[AgentActivityEvent]:
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    uid_scope = None if user.role == "admin" else user.user_id
    return _container(request).store.get_recent_events(limit=limit, user_id=uid_scope)


@router.get("/workflow/{workflow_id}")
def get_workflow_detail(request: Request, workflow_id: str) -> Dict[str, Any]:
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    wf = _container(request).store.get_workflow(workflow_id)
    if not wf:
        raise HTTPException(status_code=404, detail=f"Workflow '{workflow_id}' not found.")
    if user.role != "admin" and wf.get("user_id") != user.user_id:
        raise HTTPException(status_code=403, detail="Access denied to another user's workflow.")
    return wf


@router.get("/ai/providers", response_model=List[AIProviderHealthItem])
def get_ai_providers(request: Request) -> List[AIProviderHealthItem]:
    require_auth(request, allowed_roles=("admin",), verify_csrf=False)
    c = _container(request)
    c.sync_env_keys_if_needed()
    return c.ai_health.get_providers_snapshot(c.config)


@router.get("/ai/health")
def get_ai_health(request: Request) -> Dict[str, Any]:
    user = require_auth(request, allowed_roles=("admin", "faculty", "staff"), verify_csrf=False)
    c = _container(request)
    providers = c.ai_health.get_providers_snapshot(c.config)
    primary = next((p for p in providers if p.provider == c.config.ai_provider), providers[0])
    secondary = next((p for p in providers if p.provider != c.config.ai_provider), None)
    safe_providers = []
    for p in providers:
        d = p.model_dump()
        if user.role != "admin":
            d["masked_key"] = None
            d["last_error"] = None
        safe_providers.append(d)
    return {
        "primary_provider": c.config.ai_provider,
        "secondary_provider": secondary.provider if secondary else None,
        "fallback_enabled": c.config.enable_fallback,
        "any_provider_configured": any(p.configured for p in providers),
        "primary_status": primary.status,
        "primary_model": primary.model,
        "providers": safe_providers,
        "timestamp": utc_now_iso(),
    }


@router.get("/ai/usage", response_model=AIUsageSummary)
def get_ai_usage(request: Request) -> AIUsageSummary:
    require_auth(request, allowed_roles=("admin",), verify_csrf=False)
    c = _container(request)
    return c.ai_health.get_usage_summary(c.config)


@router.get("/ai/configuration", response_model=AIConfigurationResponse)
def get_ai_configuration(request: Request) -> AIConfigurationResponse:
    require_auth(request, allowed_roles=("admin",), verify_csrf=False)
    c = _container(request)
    secondary = "groq" if c.config.ai_provider == "gemini" else "gemini"
    return AIConfigurationResponse(
        ai_provider=c.config.ai_provider,
        primary_provider=c.config.ai_provider,
        secondary_provider=secondary,
        enable_fallback=c.config.enable_fallback,
        gemini_model=c.config.gemini_model,
        gemini_api_key_configured=bool(c.config.gemini_api_key and c.config.gemini_api_key.strip()),
        gemini_api_key_masked=mask_secret(c.config.gemini_api_key),
        groq_model=c.config.groq_model,
        groq_api_key_configured=bool(c.config.groq_api_key and c.config.groq_api_key.strip()),
        groq_api_key_masked=mask_secret(c.config.groq_api_key),
        ai_temperature=c.config.ai_temperature,
        ai_max_output_tokens=c.config.ai_max_output_tokens,
        ai_request_timeout=c.config.ai_request_timeout,
        ai_max_retries=c.config.ai_max_retries,
        ai_max_concurrency=c.config.ai_max_concurrency,
    )


@router.post("/ai/test-connection", response_model=AITestConnectionResponse)
async def test_ai_connection(
    request: Request, payload: Optional[AITestConnectionRequest] = None
) -> AITestConnectionResponse:
    require_auth(request, allowed_roles=("admin",), verify_csrf=True)
    c = _container(request)
    c.sync_env_keys_if_needed()
    target = (payload.provider if payload and payload.provider else c.config.ai_provider).lower()
    model_name = c.config.gemini_model if target == "gemini" else c.config.groq_model

    if not isinstance(c.llm, ConfigurableLLMService):
        return AITestConnectionResponse(
            provider=target,
            model=model_name,
            ok=c.llm.is_configured(),
            latency_ms=0.0,
            status="healthy" if c.llm.is_configured() else "unconfigured",
            message="Custom test LLM client active.",
        )

    try:
        resp = await run_in_threadpool(c.llm.test_provider_connection, target)
        return AITestConnectionResponse(
            provider=resp.provider,
            model=resp.model,
            ok=True,
            latency_ms=resp.latency_ms,
            status="healthy",
            message=f"Connected to {resp.provider} ({resp.model}) successfully.",
            token_usage=TokenUsageSummary(
                prompt_tokens=resp.token_usage.prompt_tokens,
                completion_tokens=resp.token_usage.completion_tokens,
                total_tokens=resp.token_usage.total_tokens,
            ),
        )
    except LLMError as exc:
        return AITestConnectionResponse(
            provider=target,
            model=model_name,
            ok=False,
            latency_ms=0.0,
            status=exc.category,
            message=str(exc),
        )


@router.get("/settings", response_model=SettingsResponse)
def get_settings(request: Request) -> SettingsResponse:
    require_auth(request, allowed_roles=("admin",), verify_csrf=False)
    c = _container(request)
    c.sync_env_keys_if_needed()
    db_status = c.schema_manager.get_status()
    return SettingsResponse(
        ai_provider=c.config.ai_provider,
        llm_provider=c.config.ai_provider,
        enable_fallback=c.config.enable_fallback,
        gemini_model=c.config.gemini_model,
        gemini_api_key_configured=bool(c.config.gemini_api_key and c.config.gemini_api_key.strip()),
        gemini_api_key_masked=mask_secret(c.config.gemini_api_key),
        groq_model=c.config.groq_model,
        groq_api_key_configured=bool(c.config.groq_api_key and c.config.groq_api_key.strip()),
        groq_api_key_masked=mask_secret(c.config.groq_api_key),
        ai_temperature=c.config.ai_temperature,
        ai_max_output_tokens=c.config.ai_max_output_tokens,
        ai_request_timeout=c.config.ai_request_timeout,
        ai_max_retries=c.config.ai_max_retries,
        database_path=Path(c.config.database_path).name,
        database_connected=db_status.connected,
        read_only_mode=True,
        query_timeout_seconds=c.config.query_timeout_seconds,
        max_query_rows=c.config.max_query_rows,
        max_sql_retries=c.config.max_sql_retries,
        max_verification_retries=c.config.max_verification_retries,
        admin_auth_required=bool(c.config.admin_config_token),
        smtp_configured=c.email_service.is_configured(),
        smtp_host=c.config.smtp_host,
        smtp_port=c.config.smtp_port,
        smtp_username=c.config.smtp_username,
        smtp_from_email=c.config.smtp_from_email,
        smtp_use_tls=c.config.smtp_use_tls,
        app_name=c.config.app_name,
        app_version=c.config.app_version,
    )


@router.delete("/ai/api-key/{provider}", response_model=SettingsResponse)
def remove_ai_api_key(request: Request, provider: str) -> SettingsResponse:
    require_auth(request, allowed_roles=("admin",), verify_csrf=True)
    c = _container(request)
    _authorize_config_change(request, c)
    target = provider.strip().lower()
    if target not in ("gemini", "groq"):
        raise HTTPException(status_code=400, detail=f"Unsupported provider '{provider}'.")

    secret_updates: Dict[str, Any] = {}
    if target == "gemini":
        c.config.gemini_api_key = None
        secret_updates["gemini_api_key"] = None
    else:
        c.config.groq_api_key = None
        secret_updates["groq_api_key"] = None

    if c.config.app_env != "test":
        persist_secret_settings(secret_updates, auth_db=c.auth_db)

    c.ai_health.reset_provider_status(target, configured=False)
    c.rebuild_runner()
    return get_settings(request)


@router.post("/settings", response_model=SettingsResponse)
def update_settings(request: Request, payload: SettingsUpdateRequest) -> SettingsResponse:
    require_auth(request, allowed_roles=("admin",), verify_csrf=True)
    c = _container(request)
    _authorize_config_change(request, c)

    secret_updates: Dict[str, Any] = {}
    chosen_provider = payload.ai_provider or payload.llm_provider
    if chosen_provider is not None:
        c.config.ai_provider = chosen_provider
        secret_updates["ai_provider"] = chosen_provider
    if payload.enable_fallback is not None:
        c.config.enable_fallback = payload.enable_fallback
        secret_updates["enable_fallback"] = payload.enable_fallback
    if payload.gemini_model is not None and payload.gemini_model.strip():
        c.config.gemini_model = payload.gemini_model.strip()
        secret_updates["gemini_model"] = c.config.gemini_model
    if payload.clear_gemini_key:
        c.config.gemini_api_key = None
        secret_updates["gemini_api_key"] = None
        c.ai_health.reset_provider_status("gemini", configured=False)
    elif payload.gemini_api_key is not None and payload.gemini_api_key.strip():
        valid_key = _validate_api_key_format(payload.gemini_api_key, "Gemini")
        c.config.gemini_api_key = valid_key
        secret_updates["gemini_api_key"] = valid_key
        c.ai_health.reset_provider_status("gemini", configured=True)
    if payload.groq_model is not None and payload.groq_model.strip():
        c.config.groq_model = payload.groq_model.strip()
        secret_updates["groq_model"] = c.config.groq_model
    if payload.clear_groq_key:
        c.config.groq_api_key = None
        secret_updates["groq_api_key"] = None
        c.ai_health.reset_provider_status("groq", configured=False)
    elif payload.groq_api_key is not None and payload.groq_api_key.strip():
        valid_key = _validate_api_key_format(payload.groq_api_key, "Groq")
        c.config.groq_api_key = valid_key
        secret_updates["groq_api_key"] = valid_key
        c.ai_health.reset_provider_status("groq", configured=True)
    if payload.ai_temperature is not None:
        c.config.ai_temperature = payload.ai_temperature
        secret_updates["ai_temperature"] = c.config.ai_temperature
    if payload.ai_max_output_tokens is not None:
        c.config.ai_max_output_tokens = payload.ai_max_output_tokens
        secret_updates["ai_max_output_tokens"] = c.config.ai_max_output_tokens
    if payload.ai_request_timeout is not None:
        c.config.ai_request_timeout = payload.ai_request_timeout
        secret_updates["ai_request_timeout"] = c.config.ai_request_timeout
    if payload.ai_max_retries is not None:
        c.config.ai_max_retries = payload.ai_max_retries
        secret_updates["ai_max_retries"] = c.config.ai_max_retries
    if payload.query_timeout_seconds is not None:
        c.config.query_timeout_seconds = payload.query_timeout_seconds
        secret_updates["query_timeout_seconds"] = c.config.query_timeout_seconds
    if payload.max_query_rows is not None:
        c.config.max_query_rows = payload.max_query_rows
        secret_updates["max_query_rows"] = c.config.max_query_rows
    if payload.smtp_host is not None:
        c.config.smtp_host = payload.smtp_host.strip() or None
        secret_updates["smtp_host"] = c.config.smtp_host
    if payload.smtp_port is not None:
        c.config.smtp_port = payload.smtp_port
        secret_updates["smtp_port"] = c.config.smtp_port
    if payload.smtp_username is not None:
        c.config.smtp_username = payload.smtp_username.strip() or None
        secret_updates["smtp_username"] = c.config.smtp_username
    if payload.smtp_password is not None and payload.smtp_password.strip():
        c.config.smtp_password = payload.smtp_password.strip()
        secret_updates["smtp_password"] = c.config.smtp_password
    if payload.smtp_from_email is not None:
        c.config.smtp_from_email = payload.smtp_from_email.strip() or None
        secret_updates["smtp_from_email"] = c.config.smtp_from_email
    if payload.smtp_use_tls is not None:
        c.config.smtp_use_tls = payload.smtp_use_tls
        secret_updates["smtp_use_tls"] = c.config.smtp_use_tls

    if secret_updates and c.config.app_env != "test":
        persist_secret_settings(secret_updates, auth_db=c.auth_db)

    c.rebuild_runner()
    if c.llm.is_configured():
        c.store.reset_error_agents()
    return get_settings(request)
