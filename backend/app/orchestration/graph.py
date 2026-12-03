from __future__ import annotations

from typing import Any, Dict, List, Optional

from langgraph.graph import END, START, StateGraph

from app.agents.analytics_agent import AnalyticsInsightAgent
from app.agents.execution_agent import DatabaseExecutionAgent
from app.agents.planning_agent import QueryPlanningAgent
from app.agents.response_agent import ResponseVisualizationAgent
from app.agents.schema_agent import SchemaIntelligenceAgent
from app.agents.sql_agent import SQLGenerationAgent
from app.agents.supervisor import SupervisorAgent
from app.agents.validation_agent import SQLValidationAgent
from app.agents.verification_agent import VerificationAgent
from app.analytics.insights import DataAnalyticsEngine
from app.core.config import AppConfig
from app.database.connection import ReadOnlyDatabaseConnection
from app.database.schema_manager import SchemaManager
from app.models.schemas import AgentActivityEvent
from app.orchestration.state import UnivexGraphState
from app.security.sql_validator import SQLValidator
from app.services.event_bus import TelemetryAndHistoryStore
from app.services.llm_service import LLMClientProtocol


def build_univex_graph(
    *,
    config: AppConfig,
    llm: LLMClientProtocol,
    connection: ReadOnlyDatabaseConnection,
    schema_manager: SchemaManager,
    store: TelemetryAndHistoryStore,
):
    """Builds and compiles the 9-agent LangGraph workflow with provider telemetry and conditional recovery loops."""

    supervisor = SupervisorAgent(llm)
    schema_agent = SchemaIntelligenceAgent(schema_manager)
    planning_agent = QueryPlanningAgent(llm)
    sql_agent = SQLGenerationAgent(llm)
    validation_agent = SQLValidationAgent(SQLValidator(max_rows=config.max_query_rows))
    execution_agent = DatabaseExecutionAgent(connection, max_rows=config.max_query_rows)
    analytics_agent = AnalyticsInsightAgent(DataAnalyticsEngine(), llm=llm)
    verification_agent = VerificationAgent(llm)
    response_agent = ResponseVisualizationAgent(llm)

    def _emit(
        events_list: List[AgentActivityEvent],
        workflow_id: str,
        agent_id: str,
        status: str,
        task: str,
        detail: Optional[str] = None,
        duration_ms: Optional[float] = None,
    ) -> List[AgentActivityEvent]:
        ev = store.emit_event(
            workflow_id=workflow_id,
            agent_id=agent_id,
            status=status,
            task=task,
            detail=detail,
            duration_ms=duration_ms,
        )
        return list(events_list) + [ev]

    def _record_telemetry(
        state: UnivexGraphState,
        events_list: List[AgentActivityEvent],
        agent_id: str,
        out: Dict[str, Any],
    ) -> Dict[str, Any]:
        timings = dict(state.get("agent_timings") or {})
        if out.get("duration_ms") is not None:
            timings[agent_id] = round(timings.get(agent_id, 0.0) + float(out["duration_ms"]), 2)

        providers = list(state.get("providers_used") or [])
        models = list(state.get("models_used") or [])
        fallbacks = list(state.get("fallback_events") or [])
        p_tok = int(state.get("prompt_tokens") or 0)
        c_tok = int(state.get("completion_tokens") or 0)
        t_tok = int(state.get("total_tokens") or 0)

        meta = out.get("llm_meta")
        if meta:
            prov = meta.get("provider")
            mod = meta.get("model")
            if prov and prov not in providers:
                providers.append(prov)
            if mod and mod not in models:
                models.append(mod)
            p_tok += int(meta.get("prompt_tokens") or 0)
            c_tok += int(meta.get("completion_tokens") or 0)
            t_tok += int(meta.get("total_tokens") or 0)
            if meta.get("fallback_used"):
                fb_info = {
                    "agent_id": agent_id,
                    "from_provider": meta.get("fallback_from"),
                    "to_provider": prov,
                    "model": mod,
                    "reason": meta.get("fallback_reason"),
                }
                fallbacks.append(fb_info)
                events_list = _emit(
                    events_list,
                    state["workflow_id"],
                    agent_id,
                    "retrying",
                    f"Fallback triggered: {meta.get('fallback_from')} → {prov} ({mod})",
                    detail=meta.get("fallback_reason"),
                )

        return {
            "events": events_list,
            "agent_timings": timings,
            "providers_used": providers,
            "models_used": models,
            "fallback_events": fallbacks,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": t_tok,
        }

    def node_supervisor(state: UnivexGraphState) -> Dict[str, Any]:
        events = _emit(state.get("events") or [], state["workflow_id"], "supervisor", "started", "Analyzing question and session context")
        try:
            out = supervisor.run(state)
            detail = out.get("supervisor_reasoning") or out.get("supervisor_decision")
            meta = out.get("llm_meta")
            if meta:
                detail = f"[{meta.get('provider')}:{meta.get('model')}] {detail}"
            events = _emit(
                events,
                state["workflow_id"],
                "supervisor",
                "completed",
                f"Decision: {out.get('supervisor_decision')}",
                detail=detail,
                duration_ms=out.get("duration_ms"),
            )
            update: Dict[str, Any] = {
                "status": out["status"],
                "supervisor_decision": out.get("supervisor_decision", "proceed"),
                "resolved_question": out.get("resolved_question") or state["question"],
                "question_complexity": out.get("question_complexity") or "simple",
                **_record_telemetry(state, events, "supervisor", out),
            }
            if out["status"] == "clarification_needed":
                update["clarification_text"] = out.get("final_answer")
            return update
        except Exception as exc:
            events = _emit(events, state["workflow_id"], "supervisor", "failed", "Supervisor failed", detail=str(exc))
            return {"status": "failed", "error_message": str(exc), "events": events}

    def node_schema(state: UnivexGraphState) -> Dict[str, Any]:
        events = _emit(state.get("events") or [], state["workflow_id"], "schema_intelligence", "started", "Inspecting SQLite schema metadata")
        try:
            user_role = state.get("user_role", "admin")
            out = schema_agent.run(force_refresh=False, user_role=user_role)
            schema = out["schema"]
            visible_tables = out.get("visible_table_count", schema.total_tables)
            visible_rels = out.get("visible_relationship_count", len(schema.relationships))
            events = _emit(
                events,
                state["workflow_id"],
                "schema_intelligence",
                "completed",
                f"Discovered {visible_tables} tables & {visible_rels} relationships",
                duration_ms=out.get("duration_ms"),
            )
            return {
                "schema": schema,
                "schema_context": out["schema_context"],
                **_record_telemetry(state, events, "schema_intelligence", out),
            }
        except Exception as exc:
            events = _emit(events, state["workflow_id"], "schema_intelligence", "failed", "Schema discovery failed", detail=str(exc))
            return {"status": "failed", "error_message": str(exc), "events": events}

    def node_planning(state: UnivexGraphState) -> Dict[str, Any]:
        retry_idx = state.get("verification_retries", 0)
        task_label = (
            f"Re-planning query (verification revision #{retry_idx})"
            if retry_idx > 0
            else "Planning relational tables, joins, and aggregations"
        )
        events = _emit(state.get("events") or [], state["workflow_id"], "query_planning", "retrying" if retry_idx > 0 else "started", task_label)
        try:
            out = planning_agent.run(
                question=state["question"],
                resolved_question=state.get("resolved_question"),
                schema_context=state.get("schema_context", ""),
                session_context=state.get("session_context"),
                verification_feedback=state.get("verification_feedback"),
                user_role=state.get("user_role", "admin"),
            )
            plan = out["query_plan"]
            meta = out.get("llm_meta")
            detail = f"[{meta.get('provider')}:{meta.get('model')}] {plan.intent}" if meta else plan.intent
            events = _emit(
                events,
                state["workflow_id"],
                "query_planning",
                "completed",
                f"Planned query on {', '.join(plan.target_tables) or 'schema'}",
                detail=detail,
                duration_ms=out.get("duration_ms"),
            )
            next_status = state.get("status", "running")
            clarification = state.get("clarification_text")
            if plan.needs_clarification:
                next_status = "clarification_needed"
                clarification = plan.clarification_question
            elif not plan.is_answerable:
                next_status = "insufficient_data"

            return {
                "query_plan": plan,
                "status": next_status,
                "clarification_text": clarification,
                "verification_feedback": [],
                **_record_telemetry(state, events, "query_planning", out),
            }
        except Exception as exc:
            events = _emit(events, state["workflow_id"], "query_planning", "failed", "Query planning failed", detail=str(exc))
            return {"status": "failed", "error_message": str(exc), "events": events}

    def node_sql_gen(state: UnivexGraphState) -> Dict[str, Any]:
        retries = state.get("sql_retries", 0)
        task_label = f"Revising SQL query (attempt #{retries + 1})" if retries > 0 else "Synthesizing SQLite query"
        events = _emit(state.get("events") or [], state["workflow_id"], "sql_generation", "retrying" if retries > 0 else "started", task_label)
        try:
            out = sql_agent.run(
                question=state["question"],
                resolved_question=state.get("resolved_question"),
                query_plan=state["query_plan"],
                schema_context=state.get("schema_context", ""),
                session_context=state.get("session_context"),
                previous_sql=state.get("sql"),
                error_feedback=state.get("error_feedback"),
                user_role=state.get("user_role", "admin"),
            )
            meta = out.get("llm_meta")
            detail = f"[{meta.get('provider')}:{meta.get('model')}] {out['sql_explanation']}" if meta else out["sql_explanation"]
            events = _emit(
                events,
                state["workflow_id"],
                "sql_generation",
                "completed",
                "Generated dynamic SQL query",
                detail=detail,
                duration_ms=out.get("duration_ms"),
            )
            return {
                "sql": out["sql"],
                "sql_explanation": out["sql_explanation"],
                "error_feedback": [],
                **_record_telemetry(state, events, "sql_generation", out),
            }
        except Exception as exc:
            events = _emit(events, state["workflow_id"], "sql_generation", "failed", "SQL generation failed", detail=str(exc))
            return {"status": "failed", "error_message": str(exc), "events": events}

    def node_validation(state: UnivexGraphState) -> Dict[str, Any]:
        events = _emit(state.get("events") or [], state["workflow_id"], "sql_validation", "started", "Validating SQL AST & read-only safety")
        try:
            out = validation_agent.run(
                sql=state.get("sql") or "",
                schema=state["schema"],
                user_role=state.get("user_role", "admin"),
            )
            val = out["validation"]
            if val.is_valid:
                events = _emit(
                    events,
                    state["workflow_id"],
                    "sql_validation",
                    "completed",
                    f"Approved {val.statement_type} on {', '.join(val.referenced_tables)}",
                    detail="; ".join(val.warnings) if val.warnings else "Passed SQLGlot safety audit",
                    duration_ms=out.get("duration_ms"),
                )
                return {"validation": val, **_record_telemetry(state, events, "sql_validation", out)}

            retries = state.get("sql_retries", 0) + 1
            err_msg = "; ".join(val.errors)
            events = _emit(
                events,
                state["workflow_id"],
                "sql_validation",
                "failed",
                "SQL validation rejected query",
                detail=err_msg,
                duration_ms=out.get("duration_ms"),
            )
            update: Dict[str, Any] = {
                "validation": val,
                "sql_retries": retries,
                "error_feedback": val.errors,
                **_record_telemetry(state, events, "sql_validation", out),
            }
            if retries > config.max_sql_retries:
                update["status"] = "failed"
                update["error_message"] = f"SQL validation failed after {config.max_sql_retries} retries: {err_msg}"
            return update
        except Exception as exc:
            events = _emit(events, state["workflow_id"], "sql_validation", "failed", "SQL validation error", detail=str(exc))
            return {"status": "failed", "error_message": str(exc), "events": events}

    def node_execution(state: UnivexGraphState) -> Dict[str, Any]:
        events = _emit(state.get("events") or [], state["workflow_id"], "database_execution", "started", "Executing validated read-only SQLite query")
        try:
            out = execution_agent.run(
                validation=state["validation"],
                user_role=state.get("user_role", "admin"),
            )
            if out["execution_error"] is None and out["result"] is not None:
                res = out["result"]
                events = _emit(
                    events,
                    state["workflow_id"],
                    "database_execution",
                    "completed",
                    f"Retrieved {res.row_count} row(s) in {res.execution_duration_ms}ms",
                    duration_ms=out.get("duration_ms"),
                )
                return {
                    "result": res,
                    "execution_error": None,
                    **_record_telemetry(state, events, "database_execution", out),
                }

            retries = state.get("sql_retries", 0) + 1
            err_msg = out["execution_error"] or "Unknown execution error"
            events = _emit(
                events,
                state["workflow_id"],
                "database_execution",
                "failed",
                "Database execution error",
                detail=err_msg,
                duration_ms=out.get("duration_ms"),
            )
            update: Dict[str, Any] = {
                "result": None,
                "execution_error": err_msg,
                "sql_retries": retries,
                "error_feedback": [err_msg],
                **_record_telemetry(state, events, "database_execution", out),
            }
            if retries > config.max_sql_retries:
                update["status"] = "failed"
                update["error_message"] = f"Database execution failed after {config.max_sql_retries} retries: {err_msg}"
            return update
        except Exception as exc:
            events = _emit(events, state["workflow_id"], "database_execution", "failed", "Database execution crashed", detail=str(exc))
            return {"status": "failed", "result": None, "execution_error": str(exc), "error_message": str(exc), "events": events}

    def node_analytics(state: UnivexGraphState) -> Dict[str, Any]:
        events = _emit(state.get("events") or [], state["workflow_id"], "analytics_insight", "started", "Analyzing retrieved records & statistics")
        try:
            out = analytics_agent.run(
                result=state["result"],
                question=state.get("resolved_question") or state.get("question", ""),
            )
            summary = out["analytics"]
            events = _emit(
                events,
                state["workflow_id"],
                "analytics_insight",
                "completed",
                f"Generated {len(summary.summary_points)} insight(s)",
                detail="; ".join(summary.summary_points[:2]),
                duration_ms=out.get("duration_ms"),
            )
            return {"analytics": summary, **_record_telemetry(state, events, "analytics_insight", out)}
        except Exception as exc:
            events = _emit(events, state["workflow_id"], "analytics_insight", "failed", "Analytics processing failed", detail=str(exc))
            return {"status": "failed", "error_message": str(exc), "events": events}

    def node_verification(state: UnivexGraphState) -> Dict[str, Any]:
        events = _emit(state.get("events") or [], state["workflow_id"], "verification", "started", "Auditing result completeness & math consistency")
        try:
            out = verification_agent.run(
                question=state["question"],
                resolved_question=state.get("resolved_question"),
                query_plan=state["query_plan"],
                sql=state["validation"].normalized_sql if state.get("validation") else (state.get("sql") or ""),
                validation=state["validation"],
                result=state["result"],
                analytics=state["analytics"],
                schema=state.get("schema"),
            )
            ver = out["verification"]
            meta = out.get("llm_meta")
            prov_tag = f"[{meta.get('provider')}:{meta.get('model')}] " if meta else ""
            if ver.passed:
                events = _emit(
                    events,
                    state["workflow_id"],
                    "verification",
                    "completed",
                    f"Verified (confidence {int(ver.confidence * 100)}%)",
                    detail=f"{prov_tag}All safety and semantic checks passed",
                    duration_ms=out.get("duration_ms"),
                )
                return {"verification": ver, "status": "completed", **_record_telemetry(state, events, "verification", out)}

            v_retries = state.get("verification_retries", 0) + 1
            should_revise = ver.recommendation == "revise" and v_retries <= config.max_verification_retries
            hard_failed = ver.recommendation == "revise" and not should_revise
            events = _emit(
                events,
                state["workflow_id"],
                "verification",
                "retrying" if should_revise else ("failed" if hard_failed else "completed"),
                "Verification requested query revision"
                if should_revise
                else (
                    "Verification failed checks after retries"
                    if hard_failed
                    else "Verification completed with caveats"
                ),
                detail=prov_tag + "; ".join(ver.issues),
                duration_ms=out.get("duration_ms"),
            )
            if should_revise:
                return {
                    "verification": ver,
                    "verification_retries": v_retries,
                    "verification_feedback": ver.issues or ["Result did not sufficiently answer the question."],
                    **_record_telemetry(state, events, "verification", out),
                }
            if hard_failed:
                return {
                    "verification": ver,
                    "status": "failed",
                    "error_message": "; ".join(ver.issues) or "Verification checks failed.",
                    **_record_telemetry(state, events, "verification", out),
                }
            return {"verification": ver, "status": "completed", **_record_telemetry(state, events, "verification", out)}
        except Exception as exc:
            events = _emit(events, state["workflow_id"], "verification", "failed", "Verification audit error", detail=str(exc))
            return {"status": "failed", "error_message": str(exc), "events": events}

    def node_response(state: UnivexGraphState) -> Dict[str, Any]:
        status = state.get("status", "completed")
        if status == "running":
            status = "failed" if state.get("error_message") else "completed"
        user_role = state.get("user_role", "admin")

        if status == "failed":
            events = _emit(
                state.get("events") or [],
                state["workflow_id"],
                "response_visualization",
                "skipped",
                "Halted due to upstream failure",
                detail=state.get("error_message"),
            )
            out = response_agent.run(
                question=state["question"],
                resolved_question=state.get("resolved_question"),
                complexity=state.get("question_complexity") or "simple",
                status="failed",
                query_plan=state.get("query_plan"),
                sql=state["validation"].normalized_sql if state.get("validation") else state.get("sql"),
                result=None,
                analytics=None,
                verification=state.get("verification"),
                schema_context=state.get("schema_context", ""),
                error_message=state.get("error_message"),
                clarification_text=state.get("clarification_text"),
                user_role=user_role,
            )
            return {
                "status": "failed",
                "final_answer": out["answer"],
                "key_metrics": [],
                "key_findings": [],
                "analysis": "",
                "data_summary": [],
                "limitations": [],
                "chart": out["chart"],
                "follow_up_suggestions": [],
                "events": events,
            }

        events = _emit(state.get("events") or [], state["workflow_id"], "response_visualization", "started", "Composing explanation and chart specification")
        try:
            out = response_agent.run(
                question=state["question"],
                resolved_question=state.get("resolved_question"),
                complexity=state.get("question_complexity") or "simple",
                status=status,
                query_plan=state.get("query_plan"),
                sql=state["validation"].normalized_sql if state.get("validation") else state.get("sql"),
                result=state.get("result"),
                analytics=state.get("analytics"),
                verification=state.get("verification"),
                schema_context=state.get("schema_context", ""),
                error_message=state.get("error_message"),
                clarification_text=state.get("clarification_text"),
                user_role=user_role,
            )
            meta = out.get("llm_meta")
            detail = f"Provider: {meta.get('provider')}:{meta.get('model')}" if meta else None
            events = _emit(
                events,
                state["workflow_id"],
                "response_visualization",
                "completed",
                f"Prepared response ({out['chart'].chart_type} chart)",
                detail=detail,
                duration_ms=out.get("duration_ms"),
            )
            return {
                "status": status,
                "final_answer": out["answer"],
                "key_metrics": out.get("key_metrics") or [],
                "key_findings": out.get("key_findings") or [],
                "analysis": out.get("analysis") or "",
                "data_summary": out.get("data_summary") or [],
                "limitations": out.get("limitations") or [],
                "chart": out["chart"],
                "follow_up_suggestions": out["follow_up_suggestions"],
                **_record_telemetry(state, events, "response_visualization", out),
            }
        except Exception as exc:
            events = _emit(events, state["workflow_id"], "response_visualization", "failed", "Response formatting error", detail=str(exc))
            return {
                "status": "failed",
                "final_answer": f"Unable to format final response: {exc}",
                "error_message": str(exc),
                "events": events,
            }

    def route_after_supervisor(state: UnivexGraphState) -> str:
        if state.get("status") in ("clarification_needed", "failed"):
            return "response_visualization"
        return "schema_intelligence"

    def route_after_schema(state: UnivexGraphState) -> str:
        if state.get("status") == "failed":
            return "response_visualization"
        return "query_planning"

    def route_after_planning(state: UnivexGraphState) -> str:
        if state.get("status") in ("clarification_needed", "insufficient_data", "failed"):
            return "response_visualization"
        return "sql_generation"

    def route_after_validation(state: UnivexGraphState) -> str:
        if state.get("status") == "failed":
            return "response_visualization"
        val = state.get("validation")
        if val and val.is_valid:
            return "database_execution"
        return "sql_generation"

    def route_after_execution(state: UnivexGraphState) -> str:
        if state.get("status") == "failed":
            return "response_visualization"
        if state.get("execution_error") is None and state.get("result") is not None:
            return "analytics_insight"
        return "sql_generation"

    def route_after_verification(state: UnivexGraphState) -> str:
        if state.get("status") in ("completed", "failed"):
            return "response_visualization"
        return "query_planning"

    graph = StateGraph(UnivexGraphState)
    graph.add_node("supervisor", node_supervisor)
    graph.add_node("schema_intelligence", node_schema)
    graph.add_node("query_planning", node_planning)
    graph.add_node("sql_generation", node_sql_gen)
    graph.add_node("sql_validation", node_validation)
    graph.add_node("database_execution", node_execution)
    graph.add_node("analytics_insight", node_analytics)
    graph.add_node("verification", node_verification)
    graph.add_node("response_visualization", node_response)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {"schema_intelligence": "schema_intelligence", "response_visualization": "response_visualization"},
    )
    graph.add_conditional_edges(
        "schema_intelligence",
        route_after_schema,
        {"query_planning": "query_planning", "response_visualization": "response_visualization"},
    )
    graph.add_conditional_edges(
        "query_planning",
        route_after_planning,
        {"sql_generation": "sql_generation", "response_visualization": "response_visualization"},
    )
    graph.add_edge("sql_generation", "sql_validation")
    graph.add_conditional_edges(
        "sql_validation",
        route_after_validation,
        {
            "database_execution": "database_execution",
            "sql_generation": "sql_generation",
            "response_visualization": "response_visualization",
        },
    )
    graph.add_conditional_edges(
        "database_execution",
        route_after_execution,
        {
            "analytics_insight": "analytics_insight",
            "sql_generation": "sql_generation",
            "response_visualization": "response_visualization",
        },
    )
    graph.add_edge("analytics_insight", "verification")
    graph.add_conditional_edges(
        "verification",
        route_after_verification,
        {"query_planning": "query_planning", "response_visualization": "response_visualization"},
    )
    graph.add_edge("response_visualization", END)

    return graph.compile()
