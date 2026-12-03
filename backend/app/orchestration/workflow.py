from __future__ import annotations

import time
import uuid

from typing import Optional

from app.core.config import AppConfig
from app.database.connection import ReadOnlyDatabaseConnection
from app.database.schema_manager import SchemaManager
from app.models.schemas import (
    ChartSpec,
    ProviderTelemetry,
    QueryExecuteResponse,
    TokenUsageSummary,
)
from app.orchestration.graph import build_univex_graph
from app.orchestration.state import UnivexGraphState
from app.services.event_bus import TelemetryAndHistoryStore
from app.services.llm_service import LLMClientProtocol


class UnivexWorkflowRunner:
    """High-level entry point executing the compiled LangGraph workflow and recording telemetry."""

    def __init__(
        self,
        *,
        config: AppConfig,
        llm: LLMClientProtocol,
        connection: ReadOnlyDatabaseConnection,
        schema_manager: SchemaManager,
        store: TelemetryAndHistoryStore,
    ) -> None:
        self.config = config
        self.llm = llm
        self.connection = connection
        self.schema_manager = schema_manager
        self.store = store
        self.graph = build_univex_graph(
            config=config,
            llm=llm,
            connection=connection,
            schema_manager=schema_manager,
            store=store,
        )

    def execute(
        self,
        question: str,
        session_id: str = "default",
        *,
        user_id: Optional[str] = None,
        user_role: str = "admin",
    ) -> QueryExecuteResponse:
        t0 = time.perf_counter()
        query_id = f"q_{uuid.uuid4().hex[:10]}"
        workflow_id = f"wf_{uuid.uuid4().hex[:10]}"

        self.store.start_workflow(workflow_id, question, session_id, user_id=user_id)
        session_context = self.store.get_session_context(session_id)

        initial_state: UnivexGraphState = {
            "query_id": query_id,
            "workflow_id": workflow_id,
            "session_id": session_id,
            "user_id": user_id,
            "user_role": user_role,
            "question": question,
            "resolved_question": question,
            "question_complexity": "simple",
            "session_context": session_context,
            "status": "running",
            "sql_retries": 0,
            "verification_retries": 0,
            "error_feedback": [],
            "verification_feedback": [],
            "events": [],
            "providers_used": [],
            "models_used": [],
            "fallback_events": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "agent_timings": {},
        }

        try:
            final_state = self.graph.invoke(
                initial_state,
                config={"recursion_limit": self.config.max_graph_iterations},
            )
            total_ms = round((time.perf_counter() - t0) * 1000, 2)
            sql_text = None
            if final_state.get("validation") and final_state["validation"].normalized_sql:
                sql_text = final_state["validation"].normalized_sql
            elif final_state.get("sql"):
                sql_text = final_state["sql"]

            provider_meta = ProviderTelemetry(
                primary_provider=self.config.ai_provider,
                providers_used=final_state.get("providers_used") or [],
                models_used=final_state.get("models_used") or [],
                fallback_events=final_state.get("fallback_events") or [],
            )
            token_usage = TokenUsageSummary(
                prompt_tokens=int(final_state.get("prompt_tokens") or 0),
                completion_tokens=int(final_state.get("completion_tokens") or 0),
                total_tokens=int(final_state.get("total_tokens") or 0),
            )

            response = QueryExecuteResponse(
                query_id=query_id,
                workflow_id=workflow_id,
                session_id=session_id,
                question=question,
                status=final_state.get("status", "completed"),  # type: ignore[arg-type]
                answer=final_state.get("final_answer") or final_state.get("error_message") or "",
                key_metrics=final_state.get("key_metrics") or [],
                key_findings=final_state.get("key_findings") or [],
                analysis=final_state.get("analysis") or "",
                data_summary=final_state.get("data_summary") or [],
                limitations=final_state.get("limitations") or [],
                sql=sql_text,
                sql_explanation=final_state.get("sql_explanation"),
                query_plan=final_state.get("query_plan"),
                validation=final_state.get("validation"),
                result=final_state.get("result"),
                analytics=final_state.get("analytics"),
                verification=final_state.get("verification"),
                chart=final_state.get("chart") or ChartSpec(chart_type="none"),
                follow_up_suggestions=final_state.get("follow_up_suggestions") or [],
                agent_events=final_state.get("events") or [],
                provider_metadata=provider_meta,
                token_usage=token_usage,
                agent_timings=final_state.get("agent_timings") or {},
                total_duration_ms=total_ms,
                error=final_state.get("error_message"),
            )
        except Exception as exc:
            total_ms = round((time.perf_counter() - t0) * 1000, 2)
            ev = self.store.emit_event(
                workflow_id=workflow_id,
                agent_id="supervisor",
                status="failed",
                task="Workflow aborted",
                detail=str(exc),
                duration_ms=total_ms,
            )
            response = QueryExecuteResponse(
                query_id=query_id,
                workflow_id=workflow_id,
                session_id=session_id,
                question=question,
                status="failed",
                answer=f"**Workflow Execution Error**\n\n{exc}",
                chart=ChartSpec(chart_type="none"),
                agent_events=[ev],
                provider_metadata=ProviderTelemetry(primary_provider=self.config.ai_provider),
                token_usage=TokenUsageSummary(),
                total_duration_ms=total_ms,
                error=str(exc),
            )

        self.store.finish_workflow(response, user_id=user_id)
        return response
