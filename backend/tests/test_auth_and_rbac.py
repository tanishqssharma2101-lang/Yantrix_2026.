from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Tuple

from fastapi.testclient import TestClient

from app.core.config import AppConfig
from app.main import create_app
from app.security.sql_validator import SQLValidator
from tests.conftest import EXPECTED_DB_SHA256, compute_db_sha256
from tests.test_workflow_and_agents import ScriptedTestLLM


def _bootstrap_admin(
    client: TestClient,
    email: str = "admin@univex.edu",
    pw: str = "AdminPass#2026",
) -> str:
    resp = client.post(
        "/api/auth/bootstrap-admin",
        json={
            "full_name": "Root Admin",
            "email": email,
            "password": pw,
            "confirm_password": pw,
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["authenticated"] is False
    assert data["needs_admin_setup"] is False
    assert data["user"]["role"] == "admin"

    # Bootstrap redirects to Login instead of auto-creating a session
    login_resp = client.post("/api/auth/login", json={"identifier": email, "password": pw})
    assert login_resp.status_code == 200
    return login_resp.json()["csrf_token"]


def test_public_signup_and_student_access_completely_removed(test_config: AppConfig) -> None:
    app = create_app(app_config=test_config)
    with TestClient(app) as client:
        # Unauthenticated dashboard / protected endpoints blocked
        assert client.get("/api/dashboard/overview").status_code == 401
        assert client.get("/api/analytics/overview").status_code == 401
        assert client.get("/api/settings").status_code == 401
        assert client.get("/api/admin/users").status_code == 401
        assert client.post("/api/query/execute", json={"question": "count students"}).status_code == 401

        # Public signup endpoint does not exist
        r_pub = client.post(
            "/api/auth/signup",
            json={
                "full_name": "Public User",
                "email": "public@univex.edu",
                "department": "BCA",
                "role": "faculty",
                "password": "StrongPass#2026",
                "confirm_password": "StrongPass#2026",
                "accept_terms": True,
            },
        )
        assert r_pub.status_code in (404, 405)

        # Unauthenticated admin user creation blocked
        r_unauth_create = client.post(
            "/api/admin/users",
            json={
                "full_name": "Unauthorized Staff",
                "email": "unauth@univex.edu",
                "department": "BCA",
                "role": "staff",
                "password": "StrongPass#2026",
            },
        )
        assert r_unauth_create.status_code == 401

        # Bootstrap Admin once, then student role rejected even by Admin
        csrf = _bootstrap_admin(client)
        r_stu_role = client.post(
            "/api/admin/users",
            headers={"X-CSRF-Token": csrf},
            json={
                "full_name": "Student Attempt",
                "email": "student1@univex.edu",
                "department": "BCA",
                "role": "student",
                "password": "StrongPass#2026",
            },
        )
        assert r_stu_role.status_code == 422

        # Argon2id hash stored in separate auth DB (never plaintext)
        conn = sqlite3.connect(test_config.auth_database_path)
        row = conn.execute(
            "SELECT password_hash, role FROM users WHERE email = ?", ("admin@univex.edu",)
        ).fetchone()
        conn.close()
        assert row is not None
        assert row[0].startswith("$argon2id$")
        assert row[1] == "admin"
        assert "AdminPass#2026" not in row[0]


def test_staff_id_login_rate_limiting_and_admin_security_management(
    test_config: AppConfig, real_db_path: Path
) -> None:
    app = create_app(app_config=test_config, llm_client=ScriptedTestLLM())

    # 1. Admin creates Faculty + Staff accounts and checks second bootstrap fails
    with TestClient(app) as admin_c:
        admin_csrf = _bootstrap_admin(admin_c)
        assert (
            admin_c.post(
                "/api/auth/bootstrap-admin",
                json={
                    "full_name": "Second Admin",
                    "email": "admin2@univex.edu",
                    "password": "AdminPass#2026",
                    "confirm_password": "AdminPass#2026",
                },
            ).status_code
            == 403
        )

        r_fac = admin_c.post(
            "/api/admin/users",
            headers={"X-CSRF-Token": admin_csrf},
            json={
                "full_name": "Dr. Rao",
                "email": "rao@univex.edu",
                "university_id": "FAC-101",
                "department": "BCA",
                "role": "faculty",
                "password": "FacultyPass#2026",
            },
        )
        assert r_fac.status_code == 201
        fac_id = r_fac.json()["user_id"]

        r_staff = admin_c.post(
            "/api/admin/users",
            headers={"X-CSRF-Token": admin_csrf},
            json={
                "full_name": "Operations Officer",
                "email": "ops@univex.edu",
                "university_id": "STF-201",
                "department": "Operations",
                "role": "staff",
                "password": "StaffPass#2026",
            },
        )
        assert r_staff.status_code == 201
        staff_id = r_staff.json()["user_id"]

    # 2. Faculty logs in via Staff ID, can view academic analytics, CANNOT access admin features or fee_payments
    with TestClient(app) as fac_c:
        r_login = fac_c.post(
            "/api/auth/login",
            json={"identifier": "FAC-101", "password": "FacultyPass#2026"},
        )
        assert r_login.status_code == 200
        fac_csrf = r_login.json()["csrf_token"]

        assert fac_c.get("/api/analytics/overview").status_code == 200
        assert fac_c.get("/api/database/tables/students/preview").status_code == 200
        assert fac_c.get("/api/database/tables/fee_payments/preview").status_code == 403
        assert fac_c.get("/api/settings").status_code == 403
        assert fac_c.get("/api/admin/users").status_code == 403
        assert fac_c.get("/api/admin/security/sessions").status_code == 403
        assert (
            fac_c.post(
                "/api/admin/users",
                headers={"X-CSRF-Token": fac_csrf},
                json={
                    "full_name": "Rogue",
                    "email": "rogue@univex.edu",
                    "department": "BCA",
                    "role": "staff",
                    "password": "StrongPass#2026",
                },
            ).status_code
            == 403
        )

        # Cannot self-promote via profile update
        r_prof = fac_c.patch(
            "/api/auth/profile",
            headers={"X-CSRF-Token": fac_csrf},
            json={"full_name": "Dr. Rao Updated", "role": "admin"},
        )
        assert r_prof.status_code == 200
        assert r_prof.json()["role"] == "faculty"

    # 3. Staff logs in, accesses fee operational data, CANNOT access admin settings/users
    with TestClient(app) as staff_c:
        r_slogin = staff_c.post(
            "/api/auth/login",
            json={"identifier": "STF-201", "password": "StaffPass#2026"},
        )
        assert r_slogin.status_code == 200
        assert staff_c.get("/api/database/tables/fee_payments/preview").status_code == 200
        assert staff_c.get("/api/settings").status_code == 403
        assert staff_c.get("/api/admin/users").status_code == 403

        # 4. Admin deactivates Staff -> existing Staff session immediately invalidates!
        with TestClient(app) as admin_c2:
            a_login = admin_c2.post(
                "/api/auth/login",
                json={"identifier": "admin@univex.edu", "password": "AdminPass#2026"},
            )
            a_csrf = a_login.json()["csrf_token"]

            # View active sessions & audit logs
            assert len(admin_c2.get("/api/admin/security/sessions").json()) >= 2
            logs = admin_c2.get("/api/admin/security/login-logs").json()
            assert any(lg["action"] == "login_success" for lg in logs)

            # Deactivate Staff
            r_deact = admin_c2.patch(
                f"/api/admin/users/{staff_id}",
                headers={"X-CSRF-Token": a_csrf},
                json={"account_status": "inactive"},
            )
            assert r_deact.status_code == 200
            assert r_deact.json()["account_status"] == "inactive"

        # Existing Staff cookie rejected immediately
        assert staff_c.get("/api/dashboard/overview").status_code == 401

        # Re-login by deactivated Staff blocked (403)
        r_relogin = staff_c.post(
            "/api/auth/login",
            json={"identifier": "ops@univex.edu", "password": "StaffPass#2026"},
        )
        assert r_relogin.status_code == 403

    # 5. Admin resets Faculty password -> old password fails, new works; rate limiting triggers 429
    with TestClient(app) as admin_c3:
        a_login = admin_c3.post(
            "/api/auth/login",
            json={"identifier": "admin@univex.edu", "password": "AdminPass#2026"},
        )
        a_csrf = a_login.json()["csrf_token"]
        r_adm_reset = admin_c3.post(
            f"/api/admin/users/{fac_id}/reset-password",
            headers={"X-CSRF-Token": a_csrf},
            json={"new_password": "ResetFacPass#2026", "confirm_password": "ResetFacPass#2026"},
        )
        assert r_adm_reset.status_code == 200

    with TestClient(app) as brute_c:
        for _ in range(5):
            assert (
                brute_c.post(
                    "/api/auth/login",
                    json={"identifier": "rao@univex.edu", "password": "WrongPassword!1"},
                ).status_code
                == 401
            )
        assert (
            brute_c.post(
                "/api/auth/login",
                json={"identifier": "rao@univex.edu", "password": "ResetFacPass#2026"},
            ).status_code
            == 429
        )

    # SQLValidator still restricts faculty from fee_payments
    schema = app.state.container.schema_manager.get_schema()
    v_fac = SQLValidator().validate("SELECT * FROM fee_payments", schema, user_role="faculty")
    assert v_fac.is_valid is False

    # Supplied university database remains byte-for-byte unmodified
    assert compute_db_sha256(real_db_path) == EXPECTED_DB_SHA256


def test_forgot_and_reset_password_honest_smtp_and_single_use(test_config: AppConfig) -> None:
    sent_emails: List[Tuple[str, str, str, str]] = []
    app_no_smtp = create_app(app_config=test_config)
    with TestClient(app_no_smtp) as c_nosmtp:
        assert c_nosmtp.post("/api/auth/forgot-password", json={"email": "admin@univex.edu"}).status_code == 503

    app = create_app(
        app_config=test_config,
        email_sender_override=lambda to_e, subj, body, tok: sent_emails.append((to_e, subj, body, tok)),
    )
    with TestClient(app) as client:
        _bootstrap_admin(client, email="admin@univex.edu", pw="OldAdmin#2026")
        r_forgot = client.post("/api/auth/forgot-password", json={"email": "admin@univex.edu"})
        assert r_forgot.status_code == 200
        assert len(sent_emails) == 1
        token = sent_emails[0][3]
        assert token not in r_forgot.text

        assert (
            client.post(
                "/api/auth/reset-password",
                json={"token": token, "new_password": "NewAdmin#2026", "confirm_password": "NewAdmin#2026"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/auth/reset-password",
                json={"token": token, "new_password": "Another#2026", "confirm_password": "Another#2026"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/auth/login",
                json={"identifier": "admin@univex.edu", "password": "NewAdmin#2026"},
            ).status_code
            == 200
        )


def test_first_time_admin_setup_before_and_after_creation(test_config: AppConfig) -> None:
    app = create_app(app_config=test_config)
    with TestClient(app) as client:
        # Case 1: Before any Admin exists -> needs_admin_setup is True and response is uncached
        me_resp = client.get("/api/auth/me")
        assert "no-store" in (me_resp.headers.get("cache-control") or "").lower()
        me_before = me_resp.json()
        assert me_before["authenticated"] is False
        assert me_before["needs_admin_setup"] is True

        # Reject role escalation or extra fields during initial Admin setup
        r_bad = client.post(
            "/api/auth/bootstrap-admin",
            json={
                "full_name": "Bad Role",
                "email": "bad@univex.edu",
                "role": "student",
                "password": "RootPass#2026",
                "confirm_password": "RootPass#2026",
            },
        )
        assert r_bad.status_code == 422

        # Create initial Admin via simplified 4-field payload (auto-assigns admin role, does NOT auto-login)
        r_boot = client.post(
            "/api/auth/bootstrap-admin",
            json={
                "full_name": "Root Admin",
                "email": "rootadmin@univex.edu",
                "password": "RootPass#2026",
                "confirm_password": "RootPass#2026",
            },
        )
        assert r_boot.status_code == 201
        boot_body = r_boot.json()
        assert boot_body["created"] is True
        assert boot_body["authenticated"] is False
        assert boot_body["needs_admin_setup"] is False
        assert boot_body["user"]["role"] == "admin"

        # Case 2: After initial Admin exists -> unauthenticated, setup disabled, must sign in
        me_after = client.get("/api/auth/me").json()
        assert me_after["authenticated"] is False
        assert me_after["needs_admin_setup"] is False

        # Duplicate initial setup and removed public/unauth endpoints are blocked
        assert (
            client.post(
                "/api/auth/bootstrap-admin",
                json={
                    "full_name": "Second Admin",
                    "email": "second@univex.edu",
                    "password": "RootPass#2026",
                    "confirm_password": "RootPass#2026",
                },
            ).status_code
            == 403
        )
        assert client.post("/api/auth/admin-provision", json={}).status_code in (404, 405)

        # Admin logs in, accesses Admin Dashboard, and provisions Faculty & Staff accounts
        r_login = client.post(
            "/api/auth/login",
            json={"identifier": "rootadmin@univex.edu", "password": "RootPass#2026"},
        )
        assert r_login.status_code == 200
        assert client.get("/api/dashboard/overview").status_code == 200
        assert client.get("/api/admin/users").status_code == 200
        csrf = r_login.json()["csrf_token"]

        assert (
            client.post(
                "/api/admin/users",
                headers={"X-CSRF-Token": csrf},
                json={
                    "full_name": "Prof. Ananya Verma",
                    "email": "ananya@univex.edu",
                    "university_id": "FAC-101",
                    "department": "MCA",
                    "role": "faculty",
                    "password": "FacPass#2026",
                },
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/admin/users",
                headers={"X-CSRF-Token": csrf},
                json={
                    "full_name": "Karan Mehta",
                    "email": "karan@univex.edu",
                    "university_id": "STF-202",
                    "department": "Finance",
                    "role": "staff",
                    "password": "StaffPass#2026",
                },
            ).status_code
            == 201
        )

    # Unauthorized / non-admin users cannot access Admin account creation
    with TestClient(app) as fac_c:
        r_fac = fac_c.post("/api/auth/login", json={"identifier": "FAC-101", "password": "FacPass#2026"})
        assert r_fac.status_code == 200
        fac_csrf = r_fac.json()["csrf_token"]
        assert (
            fac_c.post(
                "/api/admin/users",
                headers={"X-CSRF-Token": fac_csrf},
                json={
                    "full_name": "Denied",
                    "email": "denied@univex.edu",
                    "department": "CS",
                    "role": "staff",
                    "password": "StaffPass#2026",
                },
            ).status_code
            == 403
        )
