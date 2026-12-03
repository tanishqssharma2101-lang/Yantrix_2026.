from __future__ import annotations

import asyncio
import threading
import uuid
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from fastapi import WebSocket

from app.models.schemas import (
    AgentActivityEvent,
    AgentDefinition,
    QueryExecuteResponse,
    QueryHistoryItem,
    utc_now_iso,
)

AGENT_REGISTRY: List[Dict[str, Any]] = [
    {
        "agent_id": "supervisor",
        "name": "Supervisor Agent",
        "role": "Central Orchestrator",
        "responsibilities": [
            "Understand incoming user objectives and conversational context",
            "Create execution plans and coordinate multi-agent handoffs",
            "Handle workflow failures, retries, and completion gates",
        ],
    },
    {
        "agent_id": "schema_intelligence",
        "name": "Database Schema Intelligence Agent",
        "role": "Database Investigator",
        "responsibilities": [
            "Inspect SQLite tables, columns, data types, PKs, and FKs",
            "Map inter-table relationships dynamically",
            "Provide live schema metadata to downstream agents",
        ],
    },
    {
        "agent_id": "query_planning",
        "name": "Query Planning Agent",
        "role": "Query Strategist",
        "responsibilities": [
            "Interpret natural language intent and identify required entities",
            "Plan joins, filters, aggregations, and sorting",
            "Detect unanswerable or ambiguous questions honestly",
        ],
    },
    {
        "agent_id": "sql_generation",
        "name": "SQL Generation Agent",
        "role": "Database Query Engineer",
        "responsibilities": [
            "Synthesize dynamic SQLite SELECT/CTE queries from QueryPlan",
            "Build multi-table joins and aggregations from live schema",
            "Revise SQL based on validation or execution feedback",
        ],
    },
    {
        "agent_id": "sql_validation",
        "name": "SQL Validation Agent",
        "role": "Security & Correctness Reviewer",
        "responsibilities": [
            "Parse SQL AST via SQLGlot and enforce read-only SELECT policy",
            "Verify referenced tables and columns against live schema",
            "Reject multi-statements and enforce row limits",
        ],
    },
    {
        "agent_id": "database_execution",
        "name": "Database Execution Agent",
        "role": "Query Execution Specialist",
        "responsibilities": [
            "Execute validated SQL through read-only SQLite + authorizer",
            "Enforce execution timeout and row cap",
            "Capture structured rows and execution timing",
        ],
    },
    {
        "agent_id": "analytics_insight",
        "name": "Analytics & Insight Agent",
        "role": "Data Intelligence Specialist",
        "responsibilities": [
            "Compute descriptive statistics and category comparisons",
            "Identify trends, distributions, and data-backed anomalies",
            "Generate grounded analytical summaries",
        ],
    },
    {
        "agent_id": "verification",
        "name": "Verification Agent",
        "role": "Independent Result Auditor",
        "responsibilities": [
            "Audit SQL results against the original user question",
            "Verify mathematical consistency and completeness",
            "Reject unsupported conclusions and request corrections",
        ],
    },
    {
        "agent_id": "response_visualization",
        "name": "Response & Visualization Agent",
        "role": "Presentation Specialist",
        "responsibilities": [
            "Compose clear natural language explanations",
            "Build Recharts-ready charts from real query results",
            "Provide SQL explanations and follow-up suggestions",
        ],
    },
]


class TelemetryAndHistoryStore:
    """Thread-safe store for live agent statuses, WebSocket events, workflow snapshots, and query history."""

    def __init__(self, max_events: int = 300, max_history: int = 200) -> None:
        self._lock = threading.RLock()
        self._agents: Dict[str, AgentDefinition] = {
            item["agent_id"]: AgentDefinition(**item) for item in AGENT_REGISTRY
        }
        self._events: Deque[AgentActivityEvent] = deque(maxlen=max_events)
        self._event_owners: Dict[str, Optional[str]] = {}
        self._history: Deque[QueryHistoryItem] = deque(maxlen=max_history)
        self._workflows: Dict[str, Dict[str, Any]] = {}
        self._workflow_owners: Dict[str, Optional[str]] = {}
        self._query_owners: Dict[str, str] = {}
        self._sessions: Dict[str, List[Dict[str, Any]]] = {}
        self._active_workflows: Set[str] = set()
        self._active_workflow_id: Optional[str] = None
        self._ws_connections: Dict[WebSocket, Tuple[Optional[str], str]] = {}
        self._main_loop: Optional[asyncio.AbstractEventLoop] = None

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._main_loop = loop

    async def register_ws(
        self, ws: WebSocket, *, user_id: Optional[str] = None, role: str = "admin"
    ) -> None:
        await ws.accept()
        with self._lock:
            self._ws_connections[ws] = (user_id, role)

    def unregister_ws(self, ws: WebSocket) -> None:
        with self._lock:
            self._ws_connections.pop(ws, None)

    def _broadcast_async(
        self, payload: Dict[str, Any], *, target_user_id: Optional[str] = None
    ) -> None:
        with self._lock:
            targets = [
                ws
                for ws, (ws_uid, ws_role) in self._ws_connections.items()
                if target_user_id is None or ws_role == "admin" or ws_uid == target_user_id
            ]
        if not targets or self._main_loop is None:
            return

        async def _send_all() -> None:
            dead: List[WebSocket] = []
            for ws in targets:
                try:
                    await ws.send_json(payload)
                except Exception:
                    dead.append(ws)
            if dead:
                with self._lock:
                    for ws in dead:
                        self._ws_connections.pop(ws, None)

        try:
            running = asyncio.get_running_loop()
            if running == self._main_loop:
                asyncio.create_task(_send_all())
                return
        except RuntimeError:
            pass

        try:
            asyncio.run_coroutine_threadsafe(_send_all(), self._main_loop)
        except Exception:
            pass

    def start_workflow(
        self,
        workflow_id: str,
        question: str,
        session_id: str,
        *,
        user_id: Optional[str] = None,
    ) -> None:
        with self._lock:
            had_active = len(self._active_workflows) > 0
            self._active_workflows.add(workflow_id)
            self._active_workflow_id = workflow_id
            self._workflow_owners[workflow_id] = user_id
            self._workflows[workflow_id] = {
                "workflow_id": workflow_id,
                "question": question,
                "session_id": session_id,
                "user_id": user_id,
                "status": "running",
                "started_at": utc_now_iso(),
                "completed_at": None,
                "events": [],
                "result": None,
            }
            while len(self._workflows) > 250:
                oldest_wf = next(iter(self._workflows))
                self._workflows.pop(oldest_wf, None)
                self._workflow_owners.pop(oldest_wf, None)
            if not had_active:
                for ag in self._agents.values():
                    ag.status = "idle"
                    ag.current_task = None

    def emit_event(
        self,
        *,
        workflow_id: str,
        agent_id: str,
        status: str,
        task: str,
        detail: Optional[str] = None,
        duration_ms: Optional[float] = None,
    ) -> AgentActivityEvent:
        with self._lock:
            ag = self._agents.get(agent_id)
            agent_name = ag.name if ag else agent_id
            ev = AgentActivityEvent(
                event_id=str(uuid.uuid4())[:12],
                workflow_id=workflow_id,
                agent_id=agent_id,
                agent_name=agent_name,
                status=status,  # type: ignore[arg-type]
                task=task,
                detail=detail,
                duration_ms=round(duration_ms, 2) if duration_ms is not None else None,
            )
            owner_uid = self._workflow_owners.get(workflow_id)
            self._events.appendleft(ev)
            self._event_owners[ev.event_id] = owner_uid
            if len(self._event_owners) > 600:
                valid_ids = {e.event_id for e in self._events}
                self._event_owners = {k: v for k, v in self._event_owners.items() if k in valid_ids}

            if ag:
                if status == "started" or status == "retrying":
                    ag.status = "running"
                    ag.current_task = task
                elif status == "completed":
                    ag.status = "completed"
                    ag.current_task = None
                    ag.last_duration_ms = ev.duration_ms
                    ag.total_runs += 1
                    ag.last_run_at = ev.timestamp
                elif status == "failed":
                    ag.status = "error"
                    ag.current_task = detail or task
                    ag.last_duration_ms = ev.duration_ms
                    ag.total_runs += 1
                    ag.last_run_at = ev.timestamp

            wf = self._workflows.get(workflow_id)
            if wf is not None:
                wf["events"].append(ev.model_dump())

        self._broadcast_async({"type": "agent_event", "event": ev.model_dump()}, target_user_id=owner_uid)
        return ev

    def finish_workflow(self, response: QueryExecuteResponse, *, user_id: Optional[str] = None) -> None:
        with self._lock:
            self._active_workflows.discard(response.workflow_id)
            if user_id:
                self._query_owners[response.query_id] = user_id
                while len(self._query_owners) > 500:
                    oldest_q = next(iter(self._query_owners))
                    self._query_owners.pop(oldest_q, None)
            if self._active_workflow_id == response.workflow_id:
                self._active_workflow_id = next(iter(self._active_workflows), None)
            wf = self._workflows.get(response.workflow_id)
            if wf is not None:
                wf["status"] = response.status
                wf["completed_at"] = utc_now_iso()
                wf["result"] = response.model_dump()

            provider_label = None
            if response.provider_metadata:
                used = response.provider_metadata.providers_used
                provider_label = " → ".join(used) if used else response.provider_metadata.primary_provider

            history_item = QueryHistoryItem(
                query_id=response.query_id,
                workflow_id=response.workflow_id,
                session_id=response.session_id,
                question=response.question,
                status=response.status,
                provider=provider_label,
                sql=response.sql,
                row_count=response.result.row_count if response.result else 0,
                execution_duration_ms=(
                    response.result.execution_duration_ms if response.result else 0.0
                ),
                total_duration_ms=response.total_duration_ms,
                verification_passed=(
                    response.verification.passed if response.verification else None
                ),
                answer_preview=response.answer[:220],
                created_at=response.created_at,
                full_response=response,
            )
            self._history.appendleft(history_item)

            sess = self._sessions.setdefault(response.session_id, [])
            sess.append(
                {
                    "question": response.question,
                    "status": response.status,
                    "sql": response.sql,
                    "answer": response.answer[:800],
                    "key_findings": response.key_findings[:4],
                    "tables_used": (
                        response.validation.referenced_tables if response.validation else []
                    ),
                    "columns": response.result.columns if response.result else [],
                    "row_count": response.result.row_count if response.result else 0,
                    "sample_rows": (response.result.rows[:10] if response.result else []),
                }
            )
            if len(sess) > 10:
                self._sessions[response.session_id] = sess[-10:]
            while len(self._sessions) > 200:
                oldest_sess = next(iter(self._sessions))
                self._sessions.pop(oldest_sess, None)
            owner_uid = user_id or self._workflow_owners.get(response.workflow_id)

        self._broadcast_async(
            {
                "type": "workflow_completed",
                "workflow_id": response.workflow_id,
                "query_id": response.query_id,
                "status": response.status,
            },
            target_user_id=owner_uid,
        )

    def get_session_context(self, session_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def reset_error_agents(self) -> None:
        with self._lock:
            for ag in self._agents.values():
                if ag.status == "error":
                    ag.status = "idle"
                    ag.current_task = None
            agents_dump = [a.model_dump() for a in self._agents.values()]
            active_wf = self._active_workflow_id

        self._broadcast_async(
            {
                "type": "snapshot",
                "agents": agents_dump,
                "active_workflow_id": active_wf,
                "recent_events": [e.model_dump() for e in self.get_recent_events(limit=25)],
            }
        )

    def get_agents_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "agents": [ag.model_copy() for ag in self._agents.values()],
                "active_workflow_id": self._active_workflow_id,
            }

    def get_recent_events(
        self, limit: int = 60, *, user_id: Optional[str] = None
    ) -> List[AgentActivityEvent]:
        with self._lock:
            events = list(self._events)
            if user_id is not None:
                events = [e for e in events if self._event_owners.get(e.event_id) == user_id]
            return events[:limit]

    def get_history(
        self,
        limit: int = 50,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> List[QueryHistoryItem]:
        with self._lock:
            items = list(self._history)
            if session_id:
                items = [i for i in items if i.session_id == session_id]
            if user_id:
                items = [i for i in items if self._query_owners.get(i.query_id) == user_id]
            return items[:limit]

    def get_query_owner(self, query_id: str) -> Optional[str]:
        with self._lock:
            return self._query_owners.get(query_id)

    def get_query_by_id(self, query_id: str) -> Optional[QueryExecuteResponse]:
        with self._lock:
            for item in self._history:
                if item.query_id == query_id:
                    return item.full_response
        return None

    def get_workflow(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            wf = self._workflows.get(workflow_id)
            if not wf:
                return None
            copy_wf = dict(wf)
            copy_wf["events"] = list(wf.get("events") or [])
            return copy_wf

    def get_execution_stats(self) -> Dict[str, Any]:
        with self._lock:
            items = list(self._history)
            total = len(items)
            completed = sum(1 for i in items if i.status == "completed")
            verified = sum(1 for i in items if i.verification_passed is True)
            avg_ms = (
                round(sum(i.total_duration_ms for i in items) / total, 2) if total > 0 else 0.0
            )
            return {
                "total_queries": total,
                "completed_queries": completed,
                "verified_queries": verified,
                "avg_total_duration_ms": avg_ms,
                "total_agent_events": len(self._events),
            }
