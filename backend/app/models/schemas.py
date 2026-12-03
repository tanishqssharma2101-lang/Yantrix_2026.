from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ColumnInfo(BaseModel):
    name: str
    data_type: str
    nullable: bool
    primary_key: bool
    default_value: Optional[Any] = None
    sample_values: List[Any] = Field(default_factory=list)
    distinct_count: Optional[int] = None
    null_count: int = 0
    null_percentage: float = 0.0
    semantic_kind: Optional[str] = None
    numeric_summary: Optional[Dict[str, Optional[float]]] = None
    date_summary: Optional[Dict[str, Optional[str]]] = None


class ForeignKeyInfo(BaseModel):
    column: str
    references_table: str
    references_column: str
    on_update: str = "NO ACTION"
    on_delete: str = "NO ACTION"


class RelationshipEdge(BaseModel):
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    relationship_type: str = "many_to_one"


class TableMetadata(BaseModel):
    name: str
    row_count: int
    primary_keys: List[str] = Field(default_factory=list)
    columns: List[ColumnInfo] = Field(default_factory=list)
    foreign_keys: List[ForeignKeyInfo] = Field(default_factory=list)


class DatabaseSchemaResponse(BaseModel):
    database_name: str
    database_path: str
    connected: bool
    read_only: bool = True
    total_tables: int
    total_records: int
    tables: List[TableMetadata] = Field(default_factory=list)
    relationships: List[RelationshipEdge] = Field(default_factory=list)
    discovered_at: str = Field(default_factory=utc_now_iso)


class DatabaseStatusResponse(BaseModel):
    connected: bool
    read_only: bool = True
    database_name: str
    database_path: str
    file_exists: bool
    file_size_bytes: Optional[int] = None
    integrity_ok: Optional[bool] = None
    total_tables: int = 0
    total_records: int = 0
    error: Optional[str] = None


class QueryExecuteRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default="default")


class QueryPlan(BaseModel):
    intent: str
    is_answerable: bool = True
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    unanswerable_reason: Optional[str] = None
    target_tables: List[str] = Field(default_factory=list)
    required_columns: List[str] = Field(default_factory=list)
    joins: List[str] = Field(default_factory=list)
    filters: List[str] = Field(default_factory=list)
    aggregations: List[str] = Field(default_factory=list)
    group_by: List[str] = Field(default_factory=list)
    order_by: List[str] = Field(default_factory=list)
    execution_steps: List[str] = Field(default_factory=list)
    limit: Optional[int] = None
    preferred_chart: Literal["bar", "line", "pie", "donut", "scatter", "area", "table", "none"] = "bar"
    reasoning: str = ""


class SQLValidationResult(BaseModel):
    is_valid: bool
    normalized_sql: str = ""
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    referenced_tables: List[str] = Field(default_factory=list)
    statement_type: str = "UNKNOWN"


class QueryResultData(BaseModel):
    columns: List[str] = Field(default_factory=list)
    rows: List[Dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_duration_ms: float = 0.0


class AnalyticsSummary(BaseModel):
    summary_points: List[str] = Field(default_factory=list)
    numeric_stats: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    comparisons: List[Dict[str, Any]] = Field(default_factory=list)
    anomalies: List[str] = Field(default_factory=list)


class VerificationReport(BaseModel):
    passed: bool
    confidence: float = 0.0
    checks: List[Dict[str, Any]] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)
    recommendation: str = "approve"


class ChartSeriesItem(BaseModel):
    key: str
    label: str
    color: Optional[str] = None


class ChartSpec(BaseModel):
    chart_type: Literal["bar", "line", "pie", "donut", "scatter", "area", "none"] = "none"
    title: str = ""
    subtitle: str = ""
    x_key: Optional[str] = None
    x_label: str = ""
    y_label: str = ""
    y_keys: List[ChartSeriesItem] = Field(default_factory=list)
    data: List[Dict[str, Any]] = Field(default_factory=list)


class AgentActivityEvent(BaseModel):
    event_id: str
    workflow_id: str
    agent_id: str
    agent_name: str
    status: Literal["started", "completed", "retrying", "failed", "skipped"]
    task: str
    detail: Optional[str] = None
    duration_ms: Optional[float] = None
    timestamp: str = Field(default_factory=utc_now_iso)


class TokenUsageSummary(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ProviderTelemetry(BaseModel):
    primary_provider: str = "gemini"
    providers_used: List[str] = Field(default_factory=list)
    models_used: List[str] = Field(default_factory=list)
    fallback_events: List[Dict[str, Any]] = Field(default_factory=list)


class QueryExecuteResponse(BaseModel):
    query_id: str
    workflow_id: str
    session_id: str
    question: str
    status: Literal["completed", "clarification_needed", "insufficient_data", "failed"]
    answer: str
    key_metrics: List[Dict[str, Any]] = Field(default_factory=list)
    key_findings: List[str] = Field(default_factory=list)
    analysis: str = ""
    data_summary: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    sql: Optional[str] = None
    sql_explanation: Optional[str] = None
    query_plan: Optional[QueryPlan] = None
    validation: Optional[SQLValidationResult] = None
    result: Optional[QueryResultData] = None
    analytics: Optional[AnalyticsSummary] = None
    verification: Optional[VerificationReport] = None
    chart: Optional[ChartSpec] = None
    follow_up_suggestions: List[str] = Field(default_factory=list)
    agent_events: List[AgentActivityEvent] = Field(default_factory=list)
    provider_metadata: Optional[ProviderTelemetry] = None
    token_usage: Optional[TokenUsageSummary] = None
    agent_timings: Dict[str, float] = Field(default_factory=dict)
    total_duration_ms: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)
    error: Optional[str] = None


class QueryHistoryItem(BaseModel):
    query_id: str
    workflow_id: str
    session_id: str
    question: str
    status: str
    provider: Optional[str] = None
    sql: Optional[str] = None
    row_count: int = 0
    execution_duration_ms: float = 0.0
    total_duration_ms: float = 0.0
    verification_passed: Optional[bool] = None
    answer_preview: str = ""
    created_at: str
    full_response: Optional[QueryExecuteResponse] = None


class AgentDefinition(BaseModel):
    agent_id: str
    name: str
    role: str
    responsibilities: List[str]
    status: Literal["idle", "running", "completed", "error"] = "idle"
    current_task: Optional[str] = None
    last_duration_ms: Optional[float] = None
    total_runs: int = 0
    last_run_at: Optional[str] = None


class AgentStatusResponse(BaseModel):
    agents: List[AgentDefinition]
    active_workflow_id: Optional[str] = None


class DashboardOverviewResponse(BaseModel):
    database: DatabaseStatusResponse
    entities: List[Dict[str, Any]] = Field(default_factory=list)
    recent_queries: List[QueryHistoryItem] = Field(default_factory=list)
    recent_agent_events: List[AgentActivityEvent] = Field(default_factory=list)
    stats: Dict[str, Any] = Field(default_factory=dict)
    system_health: Dict[str, Any] = Field(default_factory=dict)


class AIProviderHealthItem(BaseModel):
    provider: str
    role: Literal["primary", "secondary"]
    configured: bool
    available: bool
    model: str
    status: str
    masked_key: Optional[str] = None
    last_success_at: Optional[str] = None
    last_latency_ms: Optional[float] = None
    avg_latency_ms: Optional[float] = None
    last_error: Optional[str] = None
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    fallback_invocations: int = 0
    total_tokens: int = 0


class AIUsageSummary(BaseModel):
    primary_provider: str
    fallback_enabled: bool
    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_fallbacks: int = 0
    by_provider: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    by_agent: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class AIConfigurationResponse(BaseModel):
    ai_provider: str
    primary_provider: str
    secondary_provider: str
    enable_fallback: bool
    gemini_model: str
    gemini_api_key_configured: bool
    gemini_api_key_masked: Optional[str] = None
    groq_model: str
    groq_api_key_configured: bool
    groq_api_key_masked: Optional[str] = None
    ai_temperature: float
    ai_max_output_tokens: int
    ai_request_timeout: float
    ai_max_retries: int
    ai_max_concurrency: int


class AITestConnectionRequest(BaseModel):
    provider: Optional[Literal["gemini", "groq"]] = None


class AITestConnectionResponse(BaseModel):
    provider: str
    model: str
    ok: bool
    latency_ms: float
    status: str
    message: str
    token_usage: Optional[TokenUsageSummary] = None


class SettingsResponse(BaseModel):
    ai_provider: str
    llm_provider: str
    enable_fallback: bool = True
    gemini_model: str
    gemini_api_key_configured: bool
    gemini_api_key_masked: Optional[str] = None
    groq_model: str
    groq_api_key_configured: bool
    groq_api_key_masked: Optional[str] = None
    ai_temperature: float = 0.1
    ai_max_output_tokens: int = 4096
    ai_request_timeout: float = 60.0
    ai_max_retries: int = 2
    database_path: str
    database_connected: bool
    read_only_mode: bool = True
    query_timeout_seconds: float
    max_query_rows: int
    max_sql_retries: int
    max_verification_retries: int
    admin_auth_required: bool = False
    smtp_configured: bool = False
    smtp_host: Optional[str] = None
    smtp_port: int = 587
    smtp_username: Optional[str] = None
    smtp_from_email: Optional[str] = None
    smtp_use_tls: bool = True
    app_name: str
    app_version: str


class SettingsUpdateRequest(BaseModel):
    ai_provider: Optional[Literal["gemini", "groq"]] = None
    llm_provider: Optional[Literal["gemini", "groq"]] = None
    enable_fallback: Optional[bool] = None
    gemini_model: Optional[str] = None
    gemini_api_key: Optional[str] = None
    clear_gemini_key: bool = False
    groq_model: Optional[str] = None
    groq_api_key: Optional[str] = None
    clear_groq_key: bool = False
    ai_temperature: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ai_max_output_tokens: Optional[int] = Field(default=None, ge=256, le=32768)
    ai_request_timeout: Optional[float] = Field(default=None, ge=5.0, le=180.0)
    ai_max_retries: Optional[int] = Field(default=None, ge=0, le=5)
    query_timeout_seconds: Optional[float] = Field(default=None, ge=0.5, le=30.0)
    max_query_rows: Optional[int] = Field(default=None, ge=10, le=5000)
    smtp_host: Optional[str] = None
    smtp_port: Optional[int] = Field(default=None, ge=1, le=65535)
    smtp_username: Optional[str] = None
    smtp_password: Optional[str] = None
    smtp_from_email: Optional[str] = None
    smtp_use_tls: Optional[bool] = None


# ---------------------------------------------------------------------------
# Staff-Only Authentication & RBAC Schemas
# ---------------------------------------------------------------------------

UserRole = Literal["admin", "faculty", "staff"]
AccountStatus = Literal["active", "inactive", "suspended"]


class AuthUserPublic(BaseModel):
    user_id: str
    full_name: str
    email: str
    university_id: Optional[str] = None
    department: str
    role: UserRole
    account_status: AccountStatus = "active"
    created_at: str
    last_login: Optional[str] = None


class AuthMeResponse(BaseModel):
    authenticated: bool
    user: Optional[AuthUserPublic] = None
    csrf_token: Optional[str] = None
    needs_admin_setup: bool = False
    auth_required: bool = True


class LoginRequest(BaseModel):
    identifier: Optional[str] = Field(default=None, min_length=2, max_length=254)
    email: Optional[str] = Field(default=None, min_length=2, max_length=254)
    password: str = Field(..., min_length=1, max_length=256)
    remember_me: bool = False


class BootstrapAdminRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=256)
    confirm_password: str = Field(..., min_length=8, max_length=256)


class BootstrapAdminResponse(BaseModel):
    created: bool = True
    authenticated: bool = False
    needs_admin_setup: bool = False
    user: AuthUserPublic
    message: str = "Initial Admin account created. Please sign in."


class CreateAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=254)
    role: Literal["faculty", "staff"] = "staff"
    department: str = Field(default="General", min_length=2, max_length=100)
    university_id: Optional[str] = Field(default=None, max_length=40)
    password: str = Field(..., min_length=8, max_length=256)
    confirm_password: str = Field(..., min_length=8, max_length=256)


class CreateAccountResponse(BaseModel):
    created: bool = True
    authenticated: bool = False
    user: AuthUserPublic
    message: str = "Account created successfully. Please sign in."


class AuthSessionResponse(BaseModel):
    authenticated: bool = True
    user: AuthUserPublic
    csrf_token: str
    message: str = "Authenticated"


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)


class ResetPasswordRequest(BaseModel):
    token: str = Field(..., min_length=16, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=256)
    confirm_password: str = Field(..., min_length=8, max_length=256)


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    department: Optional[str] = Field(default=None, min_length=2, max_length=100)
    university_id: Optional[str] = Field(default=None, max_length=40)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=256)
    confirm_password: str = Field(..., min_length=8, max_length=256)


class AdminCreateUserRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=254)
    university_id: Optional[str] = Field(default=None, max_length=40)
    department: str = Field(..., min_length=2, max_length=100)
    role: UserRole = "staff"
    password: str = Field(..., min_length=8, max_length=256)


class AdminUpdateUserRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    department: Optional[str] = Field(default=None, min_length=2, max_length=100)
    university_id: Optional[str] = Field(default=None, max_length=40)
    role: Optional[UserRole] = None
    account_status: Optional[AccountStatus] = None


class AdminResetPasswordRequest(BaseModel):
    new_password: str = Field(..., min_length=8, max_length=256)
    confirm_password: str = Field(..., min_length=8, max_length=256)


class AdminRecoveryResetRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    recovery_token: str = Field(..., min_length=12, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=256)
    confirm_password: str = Field(..., min_length=8, max_length=256)


class ActiveSessionInfo(BaseModel):
    session_id: str
    user_id: str
    full_name: str
    email: str
    role: UserRole
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    created_at: str
    last_seen_at: str
    expires_at: str
    is_current: bool = False


class SecurityAuditLogItem(BaseModel):
    log_id: str
    user_id: Optional[str] = None
    action: str
    detail: str
    ip_address: Optional[str] = None
    created_at: str
