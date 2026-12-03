from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import AppConfig
from app.main import create_app
from tests.test_workflow_and_agents import ScriptedTestLLM


def test_all_rest_endpoints_and_websocket(test_config: AppConfig) -> None:
    test_config.gemini_api_key = "AIzaSyTestSecretKeyValue123456"
    test_config.auth_required = False
    app = create_app(app_config=test_config, llm_client=ScriptedTestLLM())

    with TestClient(app) as client:
        # 1. Health
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["database_connected"] is True
        assert r.json()["read_only"] is True

        # 2. Database status, schema, tables, preview
        assert client.get("/api/database/status").json()["total_tables"] == 6
        schema = client.get("/api/database/schema").json()
        assert schema["total_records"] == 2759
        tables = client.get("/api/database/tables").json()
        assert len(tables["tables"]) == 6
        preview = client.get("/api/database/tables/students/preview?limit=5").json()
        assert len(preview["rows"]) == 5

        # 3. Dashboard & Analytics overview (all live from SQLite)
        dash = client.get("/api/dashboard/overview").json()
        assert dash["database"]["total_records"] == 2759
        assert len(dash["entities"]) == 6

        analytics = client.get("/api/analytics/overview").json()
        assert analytics["total_records"] == 2759
        chart_types = {c["chart_type"] for c in analytics["charts"]}
        assert {"bar", "pie", "donut", "line", "scatter"}.issubset(chart_types)
        chart_ids = {c["id"] for c in analytics["charts"]}
        assert {
            "students_by_department",
            "course_enrollment_distribution",
            "fee_payment_status_distribution",
            "attendance_tier_distribution",
        }.issubset(chart_ids)
        assert len(analytics["comparisons"]) >= 2

        preview_page2 = client.get("/api/database/tables/students/preview?limit=5&offset=5").json()
        assert len(preview_page2["rows"]) == 5
        assert preview_page2["offset"] == 5

        # 4. Execute query & check history/workflow endpoints
        q_resp = client.post(
            "/api/query/execute",
            json={"question": "Show fee payment status breakdown", "session_id": "api_test"},
        )
        assert q_resp.status_code == 200
        q_body = q_resp.json()
        assert q_body["status"] == "completed"
        assert q_body["result"]["row_count"] == 2

        query_id = q_body["query_id"]
        workflow_id = q_body["workflow_id"]

        assert client.get(f"/api/query/{query_id}").status_code == 200
        hist = client.get("/api/query/history").json()
        assert any(item["query_id"] == query_id for item in hist)

        wf = client.get(f"/api/workflow/{workflow_id}").json()
        assert wf["workflow_id"] == workflow_id
        assert len(wf["events"]) > 0

        # 5. Agents status & activity
        agents = client.get("/api/agents/status").json()
        assert len(agents["agents"]) == 9
        activity = client.get("/api/agents/activity").json()
        assert len(activity) > 0

        # 6. Settings never exposes plaintext key
        settings = client.get("/api/settings").json()
        assert settings["gemini_api_key_configured"] is True
        assert "AIzaSyTestSecretKeyValue123456" not in str(settings)
        assert settings["gemini_api_key_masked"] is not None

        # 7. WebSocket connection & initial snapshot + ping
        with client.websocket_connect("/ws/agent-activity") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            assert len(snap["agents"]) == 9
            ws.send_text("ping")
            pong = ws.receive_json()
            assert pong["type"] == "pong"

        # 8. Update settings via POST /api/settings (key remains masked)
        upd = client.post(
            "/api/settings",
            json={"gemini_model": "gemini-2.5-pro", "max_query_rows": 250},
        )
        assert upd.status_code == 200
        assert upd.json()["gemini_model"] == "gemini-2.5-pro"
        assert upd.json()["max_query_rows"] == 250
        assert "AIzaSyTestSecretKeyValue123456" not in str(upd.json())

        # 9. Invalid table preview returns 404
        assert client.get("/api/database/tables/not_a_real_table/preview").status_code == 404


def test_unconfigured_llm_fails_honestly_without_fake_execution(test_config: AppConfig) -> None:
    test_config.gemini_api_key = None
    test_config.groq_api_key = None
    test_config.auth_required = False
    app = create_app(app_config=test_config)

    with TestClient(app) as client:
        assert client.get("/api/health").json()["llm_configured"] is False
        resp = client.post(
            "/api/query/execute",
            json={"question": "Show student counts by department", "session_id": "no_key"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "failed"
        assert "API key" in (body.get("error") or body.get("answer") or "")
        assert body["result"] is None
        by_agent = {ev["agent_id"]: ev for ev in body["agent_events"]}
        assert by_agent["supervisor"]["status"] == "failed"
        assert by_agent["response_visualization"]["status"] == "skipped"
        assert "query_planning" not in by_agent
        assert "sql_generation" not in by_agent
        assert "database_execution" not in by_agent
