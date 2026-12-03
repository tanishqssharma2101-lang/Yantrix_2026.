from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from typing import Any, Dict, Optional, Type

from fastapi.testclient import TestClient
from pydantic import BaseModel
import pytest

from app.core.config import AppConfig, load_config
from app.main import create_app
from app.services.auth_db import AuthDatabase, AuthError, _DbSession, _ensure_postgres_ssl_url, _parse_iso_dt
from app.services.provider_factory import _sanitize_provider_error
from tests.conftest import EXPECTED_DB_SHA256, compute_db_sha256
from tests.test_workflow_and_agents import ScriptedTestLLM


class AlwaysReviseLLM(ScriptedTestLLM):
    """Forces VerificationAgent to fail all verification attempts so hard_fail handling can be verified."""

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Optional[Type[BaseModel]] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        name = schema_model.__name__ if schema_model else ""
        if name == "LLMVerificationCheck":
            return {
                "passed": False,
                "confidence": 0.25,
                "issues": ["Simulated persistent semantic discrepancy."],
                "recommendation": "revise",
            }
        return super().generate_json(
            system_prompt, user_prompt, schema_model=schema_model, temperature=temperature
        )


def _bootstrap_and_login_admin(client: TestClient) -> str:
    r = client.post(
        "/api/auth/bootstrap-admin",
        json={
            "full_name": "Master Audit Admin",
            "email": "admin@univex.edu",
            "password": "AdminPass#2026",
            "confirm_password": "AdminPass#2026",
        },
    )
    assert r.status_code == 201
    login = client.post(
        "/api/auth/login",
        json={"identifier": "admin@univex.edu", "password": "AdminPass#2026"},
    )
    assert login.status_code == 200
    return login.json()["csrf_token"]


def test_concurrent_initial_admin_bootstrap_only_allows_one(test_config: AppConfig) -> None:
    app = create_app(app_config=test_config, llm_client=ScriptedTestLLM())

    def attempt_bootstrap(idx: int) -> int:
        with TestClient(app) as c:
            resp = c.post(
                "/api/auth/bootstrap-admin",
                json={
                    "full_name": f"Race Admin {idx}",
                    "email": f"race{idx}@univex.edu",
                    "password": "AdminPass#2026",
                    "confirm_password": "AdminPass#2026",
                },
            )
            return resp.status_code

    with TestClient(app):
        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(attempt_bootstrap, range(8)))

        assert statuses.count(201) == 1
        assert statuses.count(403) == 7

        with TestClient(app) as c:
            me = c.get("/api/auth/me").json()
            assert me["needs_admin_setup"] is False
            assert me["authenticated"] is False


def test_multi_user_scale_5_faculty_10_staff_concurrent_sessions_and_duplicates(
    test_config: AppConfig,
) -> None:
    app = create_app(app_config=test_config, llm_client=ScriptedTestLLM())

    with TestClient(app) as admin_client:
        admin_csrf = _bootstrap_and_login_admin(admin_client)
        admin_cookies = dict(admin_client.cookies)

        def create_account(spec: Dict[str, str]) -> int:
            with TestClient(app) as c:
                c.cookies.update(admin_cookies)
                resp = c.post(
                    "/api/admin/users",
                    headers={"X-CSRF-Token": admin_csrf},
                    json=spec,
                )
                return resp.status_code

        specs = [
            {
                "full_name": f"Faculty Member {i}",
                "email": f"faculty{i}@univex.edu",
                "university_id": f"FAC-{100 + i}",
                "department": "BCA" if i % 2 == 0 else "MCA",
                "role": "faculty",
                "password": f"FacultyPass#{2026 + i}",
            }
            for i in range(1, 6)
        ] + [
            {
                "full_name": f"Staff Officer {i}",
                "email": f"staff{i}@univex.edu",
                "university_id": f"STF-{200 + i}",
                "department": "Operations",
                "role": "staff",
                "password": f"StaffPass#{2026 + i}",
            }
            for i in range(1, 11)
        ]

        # Admin simultaneously provisions 5 Faculty + 10 Staff accounts (16 users total)
        with ThreadPoolExecutor(max_workers=6) as pool:
            creation_codes = list(pool.map(create_account, specs))
        assert all(code == 201 for code in creation_codes), creation_codes

        users = admin_client.get("/api/admin/users").json()
        assert len(users) == 16
        assert sum(1 for u in users if u["role"] == "admin") == 1
        assert sum(1 for u in users if u["role"] == "faculty") == 5
        assert sum(1 for u in users if u["role"] == "staff") == 10

        # Duplicate email (different casing) & duplicate Staff ID rejected clearly with 409
        dup_email = admin_client.post(
            "/api/admin/users",
            headers={"X-CSRF-Token": admin_csrf},
            json={
                "full_name": "Duplicate Email User",
                "email": "FACULTY1@UNIVEX.EDU",
                "university_id": "FAC-999",
                "department": "BCA",
                "role": "faculty",
                "password": "FacultyPass#2099",
            },
        )
        assert dup_email.status_code == 409
        assert "email" in dup_email.json()["detail"].lower()

        dup_id = admin_client.post(
            "/api/admin/users",
            headers={"X-CSRF-Token": admin_csrf},
            json={
                "full_name": "Duplicate Staff ID User",
                "email": "unique_new@univex.edu",
                "university_id": "stf-201",
                "department": "Operations",
                "role": "staff",
                "password": "StaffPass#2099",
            },
        )
        assert dup_id.status_code == 409
        assert "staff id" in dup_id.json()["detail"].lower()

        # Concurrent login across all 15 created staff/faculty accounts
        def login_user(spec: Dict[str, str]) -> Dict[str, Any]:
            with TestClient(app) as c:
                r = c.post(
                    "/api/auth/login",
                    json={"identifier": spec["email"], "password": spec["password"]},
                )
                assert r.status_code == 200
                me = c.get("/api/auth/me").json()
                assert me["authenticated"] is True
                assert me["user"]["email"] == spec["email"]
                # Faculty & Staff cannot create users or escalate privileges
                r_unauth = c.post(
                    "/api/admin/users",
                    headers={"X-CSRF-Token": r.json()["csrf_token"]},
                    json={
                        "full_name": "Unauthorized Escalation",
                        "email": "esc@univex.edu",
                        "department": "BCA",
                        "role": "admin",
                        "password": "AdminPass#2026",
                    },
                )
                assert r_unauth.status_code == 403
                return {
                    "email": spec["email"],
                    "role": spec["role"],
                    "cookies": dict(c.cookies),
                    "csrf": r.json()["csrf_token"],
                }

        with ThreadPoolExecutor(max_workers=8) as pool:
            sessions = list(pool.map(login_user, specs))
        assert len(sessions) == 15

        # Deactivating one faculty immediately revokes their session without disrupting others
        target_fac = next(u for u in users if u["email"] == "faculty1@univex.edu")
        fac1_sess = next(s for s in sessions if s["email"] == "faculty1@univex.edu")
        fac2_sess = next(s for s in sessions if s["email"] == "faculty2@univex.edu")

        deact = admin_client.patch(
            f"/api/admin/users/{target_fac['user_id']}",
            headers={"X-CSRF-Token": admin_csrf},
            json={"account_status": "suspended"},
        )
        assert deact.status_code == 200

        with TestClient(app) as c1:
            c1.cookies.update(fac1_sess["cookies"])
            assert c1.get("/api/auth/me").json()["authenticated"] is False
            assert c1.get("/api/dashboard/overview").status_code == 401

        with TestClient(app) as c2:
            c2.cookies.update(fac2_sess["cookies"])
            assert c2.get("/api/auth/me").json()["authenticated"] is True
            assert c2.get("/api/dashboard/overview").status_code == 200

        # Reactivate Faculty 1 and confirm login works again
        react = admin_client.patch(
            f"/api/admin/users/{target_fac['user_id']}",
            headers={"X-CSRF-Token": admin_csrf},
            json={"account_status": "active"},
        )
        assert react.status_code == 200
        with TestClient(app) as c1_relogin:
            re = c1_relogin.post(
                "/api/auth/login",
                json={"identifier": "FAC-101", "password": "FacultyPass#2027"},
            )
            assert re.status_code == 200


def test_concurrent_queries_isolation_persistence_across_restart_and_rbac(
    test_config: AppConfig, real_db_path: Path
) -> None:
    test_config.gemini_api_key = "AIzaSyTestSecretKeyValue123456"
    app = create_app(app_config=test_config, llm_client=ScriptedTestLLM())

    with TestClient(app) as admin_c:
        admin_csrf = _bootstrap_and_login_admin(admin_c)
        assert admin_c.post(
            "/api/admin/users",
            headers={"X-CSRF-Token": admin_csrf},
            json={
                "full_name": "Prof. Ananya",
                "email": "ananya@univex.edu",
                "university_id": "FAC-501",
                "department": "BCA",
                "role": "faculty",
                "password": "FacultyPass#2026",
            },
        ).status_code == 201
        assert admin_c.post(
            "/api/admin/users",
            headers={"X-CSRF-Token": admin_csrf},
            json={
                "full_name": "Staff Vikram",
                "email": "vikram@univex.edu",
                "university_id": "STF-501",
                "department": "Finance",
                "role": "staff",
                "password": "StaffPass#2026",
            },
        ).status_code == 201
        admin_cookies = dict(admin_c.cookies)

    with TestClient(app) as fac_c, TestClient(app) as staff_c:
        fac_csrf = fac_c.post(
            "/api/auth/login", json={"identifier": "ananya@univex.edu", "password": "FacultyPass#2026"}
        ).json()["csrf_token"]
        staff_csrf = staff_c.post(
            "/api/auth/login", json={"identifier": "vikram@univex.edu", "password": "StaffPass#2026"}
        ).json()["csrf_token"]

        fac_cookies = dict(fac_c.cookies)
        staff_cookies = dict(staff_c.cookies)

    def run_user_query(cookies: Dict[str, str], csrf: str, question: str, sess: str) -> Dict[str, Any]:
        with TestClient(app) as c:
            c.cookies.update(cookies)
            resp = c.post(
                "/api/query/execute",
                headers={"X-CSRF-Token": csrf},
                json={"question": question, "session_id": sess},
            )
            assert resp.status_code == 200
            return resp.json()

    # Simultaneous execution across Admin, Faculty, and Staff
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_admin = pool.submit(
            run_user_query,
            admin_cookies,
            admin_csrf,
            "Show fee payment status breakdown",
            "sess_admin",
        )
        f_fac = pool.submit(
            run_user_query,
            fac_cookies,
            fac_csrf,
            "Compare average exam marks and student counts across departments",
            "sess_fac",
        )
        f_fac_blocked = pool.submit(
            run_user_query,
            fac_cookies,
            fac_csrf,
            "Show fee payment status breakdown",
            "sess_fac_blocked",
        )
        f_staff = pool.submit(
            run_user_query,
            staff_cookies,
            staff_csrf,
            "Show fee payment status breakdown",
            "sess_staff",
        )

        r_admin = f_admin.result()
        r_fac = f_fac.result()
        r_fac_blocked = f_fac_blocked.result()
        r_staff = f_staff.result()

    assert r_admin["status"] == "completed"
    assert r_fac["status"] == "completed"
    assert r_fac_blocked["status"] == "failed"
    assert "fee_payments" in (r_fac_blocked.get("error") or "")
    assert r_staff["status"] == "completed"

    # Cross-user privacy/IDOR enforcement: Staff CANNOT read Faculty query/workflow details
    with TestClient(app) as staff_check, TestClient(app) as admin_check:
        staff_check.cookies.update(staff_cookies)
        assert staff_check.get(f"/api/query/{r_fac['query_id']}").status_code == 403
        assert staff_check.get(f"/api/workflow/{r_fac['workflow_id']}").status_code == 403

        staff_hist_ids = {h["query_id"] for h in staff_check.get("/api/query/history").json()}
        assert r_staff["query_id"] in staff_hist_ids
        assert r_fac["query_id"] not in staff_hist_ids

        # Path disclosure check on API metadata
        db_status = staff_check.get("/api/database/status").json()
        assert "/" not in db_status["database_path"]

        admin_check.cookies.update(admin_cookies)
        settings_json = admin_check.get("/api/settings").json()
        assert "/" not in settings_json["database_path"]
        assert "AIzaSyTestSecretKeyValue123456" not in str(settings_json)

    # Simulate application restart (new container & telemetry store against persisted Auth DB)
    app_restarted = create_app(app_config=test_config, llm_client=ScriptedTestLLM())
    with TestClient(app_restarted) as fac_after_restart:
        fac_after_restart.cookies.update(fac_cookies)
        hist_after = fac_after_restart.get("/api/query/history").json()
        assert any(item["query_id"] == r_fac["query_id"] for item in hist_after)
        detail_after = fac_after_restart.get(f"/api/query/{r_fac['query_id']}").json()
        assert detail_after["status"] == "completed"
        assert detail_after["result"]["row_count"] == 3

        dash_after = fac_after_restart.get("/api/dashboard/overview").json()
        assert dash_after["stats"]["total_queries"] >= 2

    # Verify supplied SQLite intelligence DB stayed untouched byte-for-byte
    assert compute_db_sha256(real_db_path) == EXPECTED_DB_SHA256


def test_verification_hard_fail_never_marks_query_completed(test_config: AppConfig) -> None:
    test_config.gemini_api_key = "AIzaSyTestSecretKeyValue123456"
    test_config.auth_required = False
    test_config.max_verification_retries = 1
    app = create_app(app_config=test_config, llm_client=AlwaysReviseLLM())

    with TestClient(app) as c:
        resp = c.post(
            "/api/query/execute",
            json={"question": "Compare student counts by department", "session_id": "ver_fail"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "failed"
        assert body["verification"] is not None and body["verification"]["passed"] is False
        ver_events = [e for e in body["agent_events"] if e["agent_id"] == "verification"]
        assert any(e["status"] == "failed" for e in ver_events)
        resp_events = [e for e in body["agent_events"] if e["agent_id"] == "response_visualization"]
        assert resp_events and resp_events[-1]["status"] == "skipped"


def test_provider_error_sanitization_and_db_concurrency(
    test_config: AppConfig, real_db_path: Path
) -> None:
    leaked = "https://generativelanguage.googleapis.com/v1beta/models?key=AIzaSySecret1234567890&token=AQ.Ab8RN6SecretToken123"
    cleaned = _sanitize_provider_error(leaked)
    assert "AIzaSySecret1234567890" not in cleaned
    assert "AQ.Ab8RN6SecretToken123" not in cleaned
    assert "REDACTED" in cleaned

    # Concurrent read-only queries under SQLite pressure
    from app.database.connection import ReadOnlyDatabaseConnection

    ro_conn = ReadOnlyDatabaseConnection(str(real_db_path), timeout_seconds=5.0)

    def run_read(idx: int) -> int:
        with ro_conn.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM students").fetchone()
            return int(row["cnt"])

    with ThreadPoolExecutor(max_workers=12) as pool:
        counts = list(pool.map(run_read, range(24)))
    assert all(c == 250 for c in counts)
    assert compute_db_sha256(real_db_path) == EXPECTED_DB_SHA256


@pytest.mark.skipif(
    not os.getenv("RUN_LIVE_GEMINI"),
    reason="Set RUN_LIVE_GEMINI=1 to run live external Gemini API integration test.",
)
def test_live_gemini_end_to_end_pipeline(test_config: AppConfig, real_db_path: Path) -> None:
    live_cfg = load_config()
    test_config.gemini_api_key = live_cfg.gemini_api_key or os.getenv("GEMINI_API_KEY")
    test_config.ai_provider = "gemini"
    test_config.gemini_model = live_cfg.gemini_model or "gemini-3.5-flash-lite"
    test_config.auth_required = False
    assert test_config.gemini_api_key, "GEMINI_API_KEY must be configured for live test"

    app = create_app(app_config=test_config)
    with TestClient(app) as c:
        health = c.post("/api/ai/test-connection", json={"provider": "gemini"})
        assert health.status_code == 200
        assert health.json()["ok"] is True

        resp = c.post(
            "/api/query/execute",
            json={
                "question": "How many students are in each department?",
                "session_id": "live_gemini_audit",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed", body
        assert body["result"] is not None
        assert body["result"]["row_count"] == 3
        total = sum(
            int(v)
            for row in body["result"]["rows"]
            for k, v in row.items()
            if isinstance(v, (int, float))
        )
        assert total == 250
        assert compute_db_sha256(real_db_path) == EXPECTED_DB_SHA256


def test_postgres_helpers_and_auth_health(test_config: AppConfig) -> None:
    secured = _ensure_postgres_ssl_url("postgresql://user:pass@ep-demo.neon.tech/neondb")
    assert "sslmode=require" in secured
    local = _ensure_postgres_ssl_url("postgresql://user:pass@localhost:5432/neondb")
    assert "sslmode=require" not in local

    dt_z = _parse_iso_dt("2026-12-03T01:00:00Z")
    assert dt_z.tzinfo is not None
    dt_naive = _parse_iso_dt("2026-12-03T01:00:00")
    assert dt_naive.tzinfo is not None

    captured: Dict[str, Any] = {}

    class _FakeConn:
        def execute(self, sql: str, params: Any) -> str:
            captured["sql"] = sql
            captured["params"] = params
            return "ok"

    sess = _DbSession(_FakeConn(), is_postgres=True)
    sess.execute("SELECT * FROM users WHERE email = ? AND detail LIKE '100%'", ("a@b.edu",))
    assert captured["sql"] == "SELECT * FROM users WHERE email = %s AND detail LIKE '100%%'"

    app = create_app(app_config=test_config, llm_client=ScriptedTestLLM())
    with TestClient(app) as c:
        dash = c.get("/api/health")
        assert dash.status_code == 200
        body = dash.json()
        assert body["auth_database_connected"] is True
        assert body["auth_database_backend"] == "sqlite"

    # Verify /api/auth/admin-recovery stays disabled (503) when ADMIN_CONFIG_TOKEN is unset,
    # rejects wrong token (403), and resets existing Admin password cleanly when token matches.
    app_no_tok = create_app(app_config=test_config, llm_client=ScriptedTestLLM())
    with TestClient(app_no_tok) as c0:
        _bootstrap_and_login_admin(c0)
        assert c0.post(
            "/api/auth/admin-recovery",
            json={
                "email": "admin@univex.edu",
                "recovery_token": "some-invalid-token-value",
                "new_password": "RecoveredAdmin#2027",
                "confirm_password": "RecoveredAdmin#2027",
            },
        ).status_code == 503

    tok_cfg = test_config.model_copy(update={"admin_config_token": "ServerRecoverySecret#2026"})
    app_tok = create_app(app_config=tok_cfg, llm_client=ScriptedTestLLM())
    with TestClient(app_tok) as c1:
        assert c1.post(
            "/api/auth/admin-recovery",
            json={
                "email": "admin@univex.edu",
                "recovery_token": "wrong-recovery-token-value",
                "new_password": "RecoveredAdmin#2027",
                "confirm_password": "RecoveredAdmin#2027",
            },
        ).status_code == 403
        assert c1.post(
            "/api/auth/admin-recovery",
            json={
                "email": "admin@univex.edu",
                "recovery_token": "ServerRecoverySecret#2026",
                "new_password": "RecoveredAdmin#2027",
                "confirm_password": "RecoveredAdmin#2027",
            },
        ).status_code == 200
        assert c1.post(
            "/api/auth/login",
            json={"identifier": "admin@univex.edu", "password": "AdminPass#2026"},
        ).status_code == 401
        assert c1.post(
            "/api/auth/login",
            json={"identifier": "admin@univex.edu", "password": "RecoveredAdmin#2027"},
        ).status_code == 200

    # Verify /api/auth/create-account creates multiple Faculty & Staff accounts after Admin setup
    # while blocking admin/student privilege escalation and duplicate emails
    with TestClient(app_tok) as c_multi:
        assert c_multi.post(
            "/api/auth/create-account",
            json={
                "full_name": "Rogue Admin",
                "email": "rogue@univex.edu",
                "role": "admin",
                "password": "MultiPass#2026",
                "confirm_password": "MultiPass#2026",
            },
        ).status_code == 422
        assert c_multi.post(
            "/api/auth/create-account",
            json={
                "full_name": "Rogue Student",
                "email": "stud@univex.edu",
                "role": "student",
                "password": "MultiPass#2026",
                "confirm_password": "MultiPass#2026",
            },
        ).status_code == 422

        for idx in range(1, 4):
            r_c = c_multi.post(
                "/api/auth/create-account",
                json={
                    "full_name": f"Self Reg User {idx}",
                    "email": f"selfreg{idx}@univex.edu",
                    "role": "faculty" if idx % 2 else "staff",
                    "department": "BCA",
                    "password": "MultiPass#2026",
                    "confirm_password": "MultiPass#2026",
                },
            )
            assert r_c.status_code == 201
            assert r_c.json()["authenticated"] is False

        assert c_multi.post(
            "/api/auth/create-account",
            json={
                "full_name": "Dup Self Reg",
                "email": "SELFREG1@UNIVEX.EDU",
                "role": "staff",
                "department": "Operations",
                "password": "MultiPass#2026",
                "confirm_password": "MultiPass#2026",
            },
        ).status_code == 409

        assert c_multi.post(
            "/api/auth/login",
            json={"identifier": "selfreg1@univex.edu", "password": "MultiPass#2026"},
        ).status_code == 200
        assert c_multi.post(
            "/api/auth/login",
            json={"identifier": "selfreg2@univex.edu", "password": "MultiPass#2026"},
        ).status_code == 200


@pytest.mark.skipif(
    not os.getenv("RUN_LIVE_NEON"),
    reason="Set RUN_LIVE_NEON=1 with NEON_TEST_DATABASE_URL to run live non-destructive Neon Postgres auth test.",
)
def test_live_neon_postgres_auth_lifecycle_non_destructive(tmp_path: Path) -> None:
    db_url = os.getenv("NEON_TEST_DATABASE_URL") or os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL")
    unpooled = os.getenv("NEON_TEST_UNPOOLED_URL") or os.getenv("DATABASE_URL_UNPOOLED")
    assert db_url, "NEON_TEST_DATABASE_URL / POSTGRES_URL required"

    auth = AuthDatabase(str(tmp_path / "unused.db"), db_url=db_url, unpooled_db_url=unpooled)
    assert auth.ping() is True
    before_users = {u.user_id: u.email for u in auth.list_users()}

    # Repeated schema initialization must be idempotent and never fail
    auth._init_schema()

    prefix = "diag_pg_audit_"
    diag_specs = [
        ("Diag PG Faculty 1", f"{prefix}fac1@univex.edu", "DIAGPG-101", "BCA", "faculty", "DiagPgPass#101"),
        ("Diag PG Faculty 2", f"{prefix}fac2@univex.edu", "DIAGPG-102", "MCA", "faculty", "DiagPgPass#102"),
        ("Diag PG Staff 1", f"{prefix}stf1@univex.edu", "DIAGPG-201", "Operations", "staff", "DiagPgPass#201"),
        ("Diag PG Staff 2", f"{prefix}stf2@univex.edu", "DIAGPG-202", "Finance", "staff", "DiagPgPass#202"),
    ]
    created_ids: list[str] = []
    tokens: list[str] = []
    try:
        def _create(spec):
            name, email, uid, dept, role, pw = spec
            return auth.create_user(
                full_name=name,
                email=email,
                university_id=uid,
                department=dept,
                role=role,
                password=pw,
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            created = list(pool.map(_create, diag_specs))
        created_ids = [u.user_id for u in created]
        assert len(created_ids) == 4

        # Duplicate email & Staff ID rejected cleanly
        with pytest.raises(AuthError) as dup_e:
            auth.create_user(
                full_name="Dup PG Email",
                email=diag_specs[0][1].upper(),
                university_id="DIAGPG-999",
                department="BCA",
                role="faculty",
                password="DiagPgPass#999",
            )
        assert dup_e.value.status_code == 409

        with pytest.raises(AuthError) as dup_sid:
            auth.create_user(
                full_name="Dup PG SID",
                email=f"{prefix}unique@univex.edu",
                university_id="diagpg-101",
                department="BCA",
                role="faculty",
                password="DiagPgPass#999",
            )
        assert dup_sid.value.status_code == 409

        # Authenticate by mixed-case email and Staff ID, then verify session persistence across restart
        u1, tok1, _, _ = auth.authenticate(identifier=diag_specs[0][1].upper(), password=diag_specs[0][5])
        u2, tok2, _, _ = auth.authenticate(identifier="diagpg-201", password=diag_specs[2][5])
        tokens = [tok1, tok2]
        assert u1.email == diag_specs[0][1]
        assert u2.university_id == "DIAGPG-201"

        auth_restarted = AuthDatabase(str(tmp_path / "unused2.db"), db_url=db_url, unpooled_db_url=unpooled)
        assert auth_restarted.admin_count() == sum(1 for u in auth_restarted.list_users() if u.role == "admin")
        s1 = auth_restarted.get_session(tok1)
        s2 = auth_restarted.get_session(tok2)
        assert s1 is not None and s1[0].user_id == u1.user_id
        assert s2 is not None and s2[0].user_id == u2.user_id

        # If an admin exists in Neon, bootstrap-admin must remain permanently locked (403)
        if auth_restarted.admin_count() > 0:
            with pytest.raises(AuthError) as boot_err:
                auth_restarted.create_initial_admin(
                    full_name="Blocked Admin",
                    email=f"{prefix}blocked_admin@univex.edu",
                    password="DiagPgPass#999",
                )
            assert boot_err.value.status_code == 403

        # Full HTTP FastAPI workflow against live Neon Postgres (no bypass, real cookies + CSRF + SMTP recovery)
        sent_tokens: list[str] = []

        def _capture_email(to_email: str, subject: str, body: str, raw_token: str) -> None:
            sent_tokens.append(raw_token)

        pg_cfg = load_config().model_copy(
            update={
                "app_env": "test",
                "auth_database_url": db_url,
                "auth_database_unpooled_url": unpooled,
                "auth_required": True,
                "cookie_secure": False,
            }
        )
        pg_app = create_app(app_config=pg_cfg, llm_client=ScriptedTestLLM(), email_sender_override=_capture_email)

        http_admin = auth.create_user(
            full_name="Diag PG HTTP Admin",
            email=f"{prefix}http_admin@univex.edu",
            university_id="DIAGPG-ADM-900",
            department="Administration",
            role="admin",
            password="DiagAdminPass#2026",
        )
        created_ids.append(http_admin.user_id)

        with TestClient(pg_app) as c_anon:
            me = c_anon.get("/api/auth/me")
            assert me.status_code == 200
            assert me.json()["needs_admin_setup"] is False
            assert c_anon.post(
                "/api/auth/bootstrap-admin",
                json={
                    "full_name": "Should Fail",
                    "email": f"{prefix}failboot@univex.edu",
                    "password": "DiagAdminPass#2026",
                    "confirm_password": "DiagAdminPass#2026",
                },
            ).status_code == 403
            assert c_anon.post(
                "/api/admin/users",
                json={
                    "full_name": "Anon Attempt",
                    "email": f"{prefix}anon@univex.edu",
                    "department": "BCA",
                    "role": "faculty",
                    "password": "DiagFacultyPass#2026",
                },
            ).status_code == 401

        with TestClient(pg_app) as c_admin:
            l_adm = c_admin.post(
                "/api/auth/login",
                json={"identifier": f"{prefix}http_admin@univex.edu", "password": "DiagAdminPass#2026"},
            )
            assert l_adm.status_code == 200
            adm_csrf = l_adm.json()["csrf_token"]

            r_fac_http = c_admin.post(
                "/api/admin/users",
                headers={"X-CSRF-Token": adm_csrf},
                json={
                    "full_name": "Diag PG HTTP Faculty",
                    "email": f"{prefix}http_fac@univex.edu",
                    "university_id": "DIAGPG-301",
                    "department": "BCA",
                    "role": "faculty",
                    "password": "DiagFacultyPass#2026",
                },
            )
            assert r_fac_http.status_code == 201
            created_ids.append(r_fac_http.json()["user_id"])

            r_stf_http = c_admin.post(
                "/api/admin/users",
                headers={"X-CSRF-Token": adm_csrf},
                json={
                    "full_name": "Diag PG HTTP Staff",
                    "email": f"{prefix}http_stf@univex.edu",
                    "university_id": "DIAGPG-302",
                    "department": "Operations",
                    "role": "staff",
                    "password": "DiagStaffPass#2026",
                },
            )
            assert r_stf_http.status_code == 201
            created_ids.append(r_stf_http.json()["user_id"])

            assert c_admin.post(
                "/api/auth/logout", headers={"X-CSRF-Token": adm_csrf}
            ).status_code == 200

        with TestClient(pg_app) as c_fac:
            l_fac = c_fac.post(
                "/api/auth/login",
                json={"identifier": "DIAGPG-301", "password": "DiagFacultyPass#2026"},
            )
            assert l_fac.status_code == 200
            fac_csrf = l_fac.json()["csrf_token"]
            assert c_fac.post(
                "/api/admin/users",
                headers={"X-CSRF-Token": fac_csrf},
                json={
                    "full_name": "Blocked Staff",
                    "email": f"{prefix}blocked@univex.edu",
                    "department": "BCA",
                    "role": "staff",
                    "password": "DiagStaffPass#2026",
                },
            ).status_code == 403

            # Verify password recovery end-to-end against Neon Postgres
            r_fp = c_fac.post(
                "/api/auth/forgot-password",
                json={"email": f"{prefix}http_fac@univex.edu"},
            )
            assert r_fp.status_code == 200
            assert len(sent_tokens) == 1
            tok = sent_tokens[0]
            assert tok not in r_fp.text

            r_rp = c_fac.post(
                "/api/auth/reset-password",
                json={
                    "token": tok,
                    "new_password": "DiagFacultyNew#2027",
                    "confirm_password": "DiagFacultyNew#2027",
                },
            )
            assert r_rp.status_code == 200
            # Token is single-use
            assert c_fac.post(
                "/api/auth/reset-password",
                json={
                    "token": tok,
                    "new_password": "DiagFacultyNew#2028",
                    "confirm_password": "DiagFacultyNew#2028",
                },
            ).status_code == 400
            # Old password rejected, new password succeeds
            assert c_fac.post(
                "/api/auth/login",
                json={"identifier": f"{prefix}http_fac@univex.edu", "password": "DiagFacultyPass#2026"},
            ).status_code == 401
            l_new = c_fac.post(
                "/api/auth/login",
                json={"identifier": f"{prefix}http_fac@univex.edu", "password": "DiagFacultyNew#2027"},
            )
            assert l_new.status_code == 200
            assert c_fac.post(
                "/api/auth/logout", headers={"X-CSRF-Token": l_new.json()["csrf_token"]}
            ).status_code == 200
    finally:
        for tok in tokens:
            auth.revoke_session(tok)
        with auth._connect() as conn:
            conn.execute("DELETE FROM auth_audit_logs WHERE detail LIKE ?", (f"%{prefix}%",))
            for uid in created_ids:
                conn.execute("DELETE FROM users WHERE user_id = ?", (uid,))
        after_users = {u.user_id: u.email for u in auth.list_users()}
        assert before_users == after_users
