from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Type

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.core.config import AppConfig
from app.database.connection import ReadOnlyDatabaseConnection
from app.database.schema_manager import SchemaManager
from app.main import create_app
from app.orchestration.workflow import UnivexWorkflowRunner
from app.services.api_health import AIHealthMonitor
from app.services.event_bus import TelemetryAndHistoryStore
from app.services.llm_service import ConfigurableLLMService
from app.services.provider_factory import (
    BaseLLMProvider,
    GeminiProvider,
    GroqProvider,
    LLMAuthenticationError,
    LLMNotConfiguredError,
    LLMRateLimitError,
    LLMResponse,
    LLMSchemaValidationError,
    LLMTimeoutError,
    LLMTransientError,
    ProviderFactory,
    TokenUsage,
    extract_json_object,
)


class SampleSchema(BaseModel):
    answer: str
    count: int


class MockProvider(BaseLLMProvider):
    def __init__(
        self,
        name: str,
        *,
        api_key: Optional[str] = "test-key-12345678",
        model_name: str = "mock-model",
        outcomes: Optional[List[Any]] = None,
    ) -> None:
        super().__init__(api_key=api_key, model_name=model_name)
        self.provider_name = name
        self.outcomes = list(outcomes or [])
        self.calls = 0

    def _next(self, schema_model: Optional[Type[BaseModel]] = None) -> LLMResponse:
        self.calls += 1
        if self.outcomes:
            item = self.outcomes.pop(0)
            if isinstance(item, Exception):
                raise item
            if callable(item):
                return item(schema_model)
            return item
        if schema_model is not None:
            return LLMResponse(
                text='{"answer": "ok", "count": 1}',
                parsed_json={"answer": "ok", "count": 1},
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=18.5,
                token_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )
        return LLMResponse(
            text="OK",
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=12.0,
            token_usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
        )

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
        max_output_tokens: int = 4096,
        timeout: Optional[float] = None,
        tools: Optional[List[Any]] = None,
    ) -> LLMResponse:
        return self._next()

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Type[BaseModel],
        *,
        temperature: float = 0.1,
        max_output_tokens: int = 4096,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        return self._next(schema_model)


def _agent_scripted_response(provider_name: str, model_name: str):
    def _builder(schema_model: Optional[Type[BaseModel]]) -> LLMResponse:
        sname = schema_model.__name__ if schema_model else ""
        if sname == "SupervisorDecision":
            payload = {"action": "proceed", "clarification_question": "", "reasoning": "Proceeding."}
        elif sname == "QueryPlan":
            payload = {
                "intent": "Department count comparison",
                "is_answerable": True,
                "needs_clarification": False,
                "target_tables": ["students"],
                "required_columns": ["department", "student_id"],
                "aggregations": ["COUNT(*)"],
                "group_by": ["department"],
                "execution_steps": ["Group students by department"],
                "preferred_chart": "bar",
            }
        elif sname == "GeneratedSQLOutput":
            payload = {
                "sql": "SELECT department, COUNT(*) AS student_count FROM students GROUP BY department ORDER BY student_count DESC",
                "sql_explanation": "Counts students per department.",
                "tables_used": ["students"],
                "columns_used": ["department", "student_id"],
                "assumptions": [],
            }
        elif sname == "LLMAnalyticsInsights":
            payload = {"insights": ["BCA and BSc Data Science share the largest enrollment cohort at 84 students each."]}
        elif sname == "LLMVerificationCheck":
            payload = {"passed": True, "confidence": 0.98, "issues": [], "recommendation": "approve"}
        elif sname == "ResponseNarrativeOutput":
            payload = {
                "answer": "BCA and BSc Data Science each have 84 students, while MCA has 82.",
                "key_findings": ["Total 250 students across 3 departments."],
                "data_summary": ["BCA: 84", "BSc Data Science: 84", "MCA: 82"],
                "limitations": [],
                "chart_type": "bar",
                "chart_title": "Students by Department",
                "chart_subtitle": "Live SQLite query",
                "x_key": "department",
                "y_keys": ["student_count"],
                "follow_up_suggestions": ["Compare exam marks by department"],
            }
        else:
            payload = {"answer": "ok", "count": 1}

        return LLMResponse(
            text=json.dumps(payload),
            parsed_json=payload,
            provider=provider_name,
            model=model_name,
            latency_ms=22.5,
            token_usage=TokenUsage(prompt_tokens=100, completion_tokens=40, total_tokens=140),
        )

    return _builder


def test_provider_factory_instantiates_gemini_and_groq(test_config: AppConfig) -> None:
    test_config.gemini_api_key = "AIzaTestKey"
    test_config.groq_api_key = "gsk_TestKey"
    providers = ProviderFactory.create_all(test_config)
    assert isinstance(providers["gemini"], GeminiProvider)
    assert isinstance(providers["groq"], GroqProvider)
    assert providers["gemini"].is_configured() is True
    assert providers["groq"].is_configured() is True

    test_config.ai_provider = "groq"
    primary, fallback = ProviderFactory.get_primary_and_fallback(test_config)
    assert primary.provider_name == "groq"
    assert fallback is not None and fallback.provider_name == "gemini"


def test_provider_switching_and_token_usage_tracking(test_config: AppConfig) -> None:
    test_config.ai_provider = "gemini"
    test_config.gemini_api_key = "AIzaTestKey12345"
    test_config.groq_api_key = "gsk_TestKey12345"

    gemini = MockProvider("gemini", model_name="gemini-2.5-flash")
    groq_p = MockProvider("groq", model_name="llama-3.3-70b-versatile")
    health = AIHealthMonitor()
    service = ConfigurableLLMService(
        test_config,
        health_monitor=health,
        providers_override={"gemini": gemini, "groq": groq_p},
        sleep_fn=lambda _: None,
    )

    r1 = service.invoke_structured("sys", "usr", SampleSchema, agent_id="query_planning")
    assert r1.provider == "gemini"
    assert r1.token_usage.total_tokens == 15

    # Switch active provider to Groq dynamically
    test_config.ai_provider = "groq"
    r2 = service.invoke_structured("sys", "usr", SampleSchema, agent_id="sql_generation")
    assert r2.provider == "groq"
    assert r2.token_usage.total_tokens == 15

    usage = health.get_usage_summary(test_config)
    assert usage.total_requests == 2
    assert usage.total_tokens == 30
    assert usage.by_provider["gemini"]["successful_requests"] == 1
    assert usage.by_provider["groq"]["successful_requests"] == 1


def test_rate_limit_retry_and_groq_fallback_logic(test_config: AppConfig) -> None:
    test_config.ai_provider = "gemini"
    test_config.enable_fallback = True
    test_config.ai_max_retries = 2

    sleeps: List[float] = []
    # Gemini fails all 3 attempts (initial + 2 retries) with 429 rate limit -> falls back to Groq
    gemini = MockProvider(
        "gemini",
        outcomes=[
            LLMRateLimitError("429 quota exceeded", provider="gemini"),
            LLMRateLimitError("429 quota exceeded", provider="gemini"),
            LLMRateLimitError("429 quota exceeded", provider="gemini"),
        ],
    )
    groq_p = MockProvider("groq")
    health = AIHealthMonitor()
    service = ConfigurableLLMService(
        test_config,
        health_monitor=health,
        providers_override={"gemini": gemini, "groq": groq_p},
        sleep_fn=lambda s: sleeps.append(s),
    )

    resp = service.invoke_structured("sys", "usr", SampleSchema, agent_id="query_planning")
    assert gemini.calls == 3
    assert len(sleeps) == 2  # exponential backoff occurred twice
    assert resp.provider == "groq"
    assert resp.fallback_used is True
    assert resp.fallback_from == "gemini"
    assert health.get_usage_summary(test_config).total_fallbacks == 1


def test_timeout_fallback_and_auth_error_never_retries_or_falls_back(test_config: AppConfig) -> None:
    test_config.ai_provider = "gemini"
    test_config.enable_fallback = True
    test_config.ai_max_retries = 2

    # 1. Authentication failure must NOT retry and must NOT fall back silently
    gemini_auth = MockProvider(
        "gemini",
        outcomes=[LLMAuthenticationError("Invalid API key", provider="gemini")],
    )
    groq_ok = MockProvider("groq")
    service_auth = ConfigurableLLMService(
        test_config,
        providers_override={"gemini": gemini_auth, "groq": groq_ok},
        sleep_fn=lambda _: None,
    )
    with pytest.raises(LLMAuthenticationError):
        service_auth.invoke_text("sys", "usr", agent_id="supervisor")
    assert gemini_auth.calls == 1
    assert groq_ok.calls == 0

    # 2. Timeout failure retries and falls back when Groq is configured
    gemini_timeout = MockProvider(
        "gemini",
        outcomes=[
            LLMTimeoutError("Timed out", provider="gemini"),
            LLMTimeoutError("Timed out", provider="gemini"),
            LLMTimeoutError("Timed out", provider="gemini"),
        ],
    )
    groq_ok2 = MockProvider("groq")
    service_timeout = ConfigurableLLMService(
        test_config,
        providers_override={"gemini": gemini_timeout, "groq": groq_ok2},
        sleep_fn=lambda _: None,
    )
    res = service_timeout.invoke_text("sys", "usr", agent_id="response_visualization")
    assert res.provider == "groq"
    assert res.fallback_used is True


def test_invalid_json_retries_same_provider_without_switching(test_config: AppConfig) -> None:
    test_config.ai_provider = "gemini"
    test_config.enable_fallback = True
    test_config.ai_max_retries = 1

    # Invalid JSON / schema error recovers on second attempt on Gemini without touching Groq
    gemini = MockProvider(
        "gemini",
        outcomes=[
            LLMSchemaValidationError("Invalid JSON", provider="gemini"),
            LLMResponse(
                text='{"answer": "recovered", "count": 5}',
                parsed_json={"answer": "recovered", "count": 5},
                provider="gemini",
                model="gemini-2.5-flash",
                latency_ms=14.0,
                token_usage=TokenUsage(prompt_tokens=8, completion_tokens=4, total_tokens=12),
            ),
        ],
    )
    groq_p = MockProvider("groq")
    service = ConfigurableLLMService(
        test_config,
        providers_override={"gemini": gemini, "groq": groq_p},
        sleep_fn=lambda _: None,
    )

    resp = service.invoke_structured("sys", "usr", SampleSchema, agent_id="sql_generation")
    assert resp.provider == "gemini"
    assert resp.parsed_json == {"answer": "recovered", "count": 5}
    assert groq_p.calls == 0

    with pytest.raises(ValueError):
        extract_json_object("not json at all")


def test_persist_env_settings_writes_safely(tmp_path) -> None:
    from app.core.config import persist_env_settings

    env_path = tmp_path / ".env"
    persist_env_settings(
        {"AI_PROVIDER": "gemini", "GEMINI_API_KEY": "AIzaTempTest12345"},
        env_file=env_path,
    )
    content = env_path.read_text(encoding="utf-8")
    assert "AI_PROVIDER=" in content
    assert "GEMINI_API_KEY=" in content
    assert "AIzaTempTest12345" in content


def test_missing_api_keys_raise_not_configured(test_config: AppConfig) -> None:
    test_config.gemini_api_key = None
    test_config.groq_api_key = None
    service = ConfigurableLLMService(test_config, sleep_fn=lambda _: None)
    assert service.is_configured() is False
    with pytest.raises(LLMNotConfiguredError):
        service.invoke_text("sys", "usr", agent_id="supervisor")


def test_full_langgraph_agent_integration_with_fallback_telemetry(
    test_config: AppConfig,
    db_connection: ReadOnlyDatabaseConnection,
    schema_manager: SchemaManager,
) -> None:
    test_config.ai_provider = "gemini"
    test_config.enable_fallback = True
    test_config.ai_max_retries = 0

    # Supervisor succeeds on Gemini; QueryPlanning hits transient error on Gemini & falls back to Groq;
    # remaining LLM agents run on Gemini
    gemini = MockProvider(
        "gemini",
        model_name="gemini-2.5-flash",
        outcomes=[
            _agent_scripted_response("gemini", "gemini-2.5-flash"),  # Supervisor
            LLMTransientError("503 Unavailable", provider="gemini"),  # QueryPlanning -> fallback to Groq!
            _agent_scripted_response("gemini", "gemini-2.5-flash"),  # SQLGen
            _agent_scripted_response("gemini", "gemini-2.5-flash"),  # Analytics
            _agent_scripted_response("gemini", "gemini-2.5-flash"),  # Verification
            _agent_scripted_response("gemini", "gemini-2.5-flash"),  # Response
        ],
    )
    groq_p = MockProvider(
        "groq",
        model_name="llama-3.3-70b-versatile",
        outcomes=[_agent_scripted_response("groq", "llama-3.3-70b-versatile")],
    )

    health = AIHealthMonitor()
    service = ConfigurableLLMService(
        test_config,
        health_monitor=health,
        providers_override={"gemini": gemini, "groq": groq_p},
        sleep_fn=lambda _: None,
    )
    store = TelemetryAndHistoryStore()
    runner = UnivexWorkflowRunner(
        config=test_config,
        llm=service,
        connection=db_connection,
        schema_manager=schema_manager,
        store=store,
    )

    resp = runner.execute("Compare student counts by department", session_id="multi_prov")
    assert resp.status == "completed"
    assert resp.result is not None and resp.result.row_count == 3
    assert resp.provider_metadata is not None
    assert set(resp.provider_metadata.providers_used) == {"gemini", "groq"}
    assert len(resp.provider_metadata.fallback_events) == 1
    assert resp.provider_metadata.fallback_events[0]["from_provider"] == "gemini"
    assert resp.provider_metadata.fallback_events[0]["to_provider"] == "groq"
    assert resp.token_usage is not None and resp.token_usage.total_tokens == 6 * 140
    assert any("Fallback triggered" in ev.task for ev in resp.agent_events)


def test_ai_health_endpoints_secret_masking_and_db_only_mode(test_config: AppConfig) -> None:
    test_config.gemini_api_key = "AIzaSuperSecretGeminiKey9999"
    test_config.groq_api_key = "gsk_SuperSecretGroqKey8888"
    test_config.auth_required = False

    app = create_app(app_config=test_config)
    with TestClient(app) as client:
        provs = client.get("/api/ai/providers").json()
        assert len(provs) == 2
        assert "AIzaSuperSecretGeminiKey9999" not in str(provs)
        assert "gsk_SuperSecretGroqKey8888" not in str(provs)

        ai_health = client.get("/api/ai/health").json()
        assert ai_health["primary_provider"] == "gemini"
        assert ai_health["fallback_enabled"] is True

        ai_cfg = client.get("/api/ai/configuration").json()
        assert ai_cfg["gemini_api_key_configured"] is True
        assert ai_cfg["groq_api_key_configured"] is True
        assert "SuperSecret" not in str(ai_cfg)

        usage = client.get("/api/ai/usage").json()
        assert usage["total_requests"] == 0

        # Database-only endpoints work even when no AI keys are configured
        test_config_nokey = test_config.model_copy(
            update={"gemini_api_key": None, "groq_api_key": None}
        )
        app_nokey = create_app(app_config=test_config_nokey)
        with TestClient(app_nokey) as c2:
            assert c2.get("/api/database/status").json()["connected"] is True
            assert c2.get("/api/database/schema").json()["total_records"] == 2759
            assert c2.get("/api/analytics/overview").status_code == 200
            test_conn = c2.post("/api/ai/test-connection", json={"provider": "gemini"}).json()
            assert test_conn["ok"] is False
            assert test_conn["status"] == "not_configured"


def test_encrypted_secret_store_and_runtime_key_management(test_config: AppConfig, tmp_path) -> None:
    from app.services.secret_store import EncryptedSecretStore

    # 1. Verify Fernet encryption hides plaintext key on disk
    store = EncryptedSecretStore(tmp_path)
    store.update({"gemini_api_key": "AIzaRealSecretValue987654", "ai_provider": "gemini"})
    raw_bytes = store.store_file.read_bytes()
    assert b"AIzaRealSecretValue987654" not in raw_bytes
    assert store.load()["gemini_api_key"] == "AIzaRealSecretValue987654"

    # 2. Verify runtime save, switch, test, remove, malformed key rejection & admin auth without restart
    cfg = test_config.model_copy(
        update={
            "auth_required": False,
            "gemini_api_key": None,
            "groq_api_key": None,
            "admin_config_token": "super-admin-token",
        }
    )
    app = create_app(app_config=cfg)
    with TestClient(app) as client:
        # Missing/wrong admin token rejected
        unauth = client.post("/api/settings", json={"gemini_api_key": "AIzaTestValidKey123456"})
        assert unauth.status_code == 401
        wrong_auth = client.post(
            "/api/settings",
            headers={"X-Admin-Token": "wrong"},
            json={"gemini_api_key": "AIzaTestValidKey123456"},
        )
        assert wrong_auth.status_code == 403

        headers = {"X-Admin-Token": "super-admin-token"}

        # Malformed key rejected
        bad = client.post("/api/settings", headers=headers, json={"gemini_api_key": "short"})
        assert bad.status_code == 422

        # Save Gemini key -> immediate health & masked response without restart
        saved_gem = client.post(
            "/api/settings",
            headers=headers,
            json={"ai_provider": "gemini", "gemini_api_key": "AIzaTestValidKey123456"},
        )
        assert saved_gem.status_code == 200
        body = saved_gem.json()
        assert body["gemini_api_key_configured"] is True
        assert body["gemini_api_key_masked"] == "AIza••••••••3456"
        assert "AIzaTestValidKey123456" not in str(body)
        assert client.get("/api/health").json()["llm_configured"] is True

        # Save Groq key and switch provider live
        saved_groq = client.post(
            "/api/settings",
            headers=headers,
            json={"ai_provider": "groq", "groq_api_key": "gsk_TestValidGroqKey654321"},
        )
        assert saved_groq.status_code == 200
        g_body = saved_groq.json()
        assert g_body["ai_provider"] == "groq"
        assert g_body["groq_api_key_configured"] is True
        assert g_body["groq_api_key_masked"] == "gsk_••••••••4321"
        assert "gsk_TestValidGroqKey654321" not in str(g_body)

        # Remove Gemini and Groq keys via DELETE endpoint
        del_gem = client.delete("/api/ai/api-key/gemini", headers=headers)
        assert del_gem.status_code == 200
        assert del_gem.json()["gemini_api_key_configured"] is False

        del_groq = client.delete("/api/ai/api-key/groq", headers=headers)
        assert del_groq.status_code == 200
        assert del_groq.json()["groq_api_key_configured"] is False
        assert client.get("/api/health").json()["llm_configured"] is False
