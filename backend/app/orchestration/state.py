from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from app.models.schemas import (
    AgentActivityEvent,
    AnalyticsSummary,
    ChartSpec,
    DatabaseSchemaResponse,
    QueryPlan,
    QueryResultData,
    SQLValidationResult,
    VerificationReport,
)


class UnivexGraphState(TypedDict, total=False):
    query_id: str
    workflow_id: str
    session_id: str
    user_id: Optional[str]
    user_role: str
    question: str
    resolved_question: str
    question_complexity: str
    session_context: List[Dict[str, Any]]

    status: str  # running | completed | clarification_needed | insufficient_data | failed
    supervisor_decision: str
    clarification_text: Optional[str]
    error_message: Optional[str]

    schema: Optional[DatabaseSchemaResponse]
    schema_context: str
    query_plan: Optional[QueryPlan]

    sql: Optional[str]
    sql_explanation: Optional[str]
    validation: Optional[SQLValidationResult]
    result: Optional[QueryResultData]
    execution_error: Optional[str]

    analytics: Optional[AnalyticsSummary]
    verification: Optional[VerificationReport]

    final_answer: str
    key_metrics: List[Dict[str, Any]]
    key_findings: List[str]
    analysis: str
    data_summary: List[str]
    limitations: List[str]
    chart: Optional[ChartSpec]
    follow_up_suggestions: List[str]

    error_feedback: List[str]
    verification_feedback: List[str]
    sql_retries: int
    verification_retries: int
    events: List[AgentActivityEvent]

    # Provider, token usage & timing telemetry
    providers_used: List[str]
    models_used: List[str]
    fallback_events: List[Dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    agent_timings: Dict[str, float]
