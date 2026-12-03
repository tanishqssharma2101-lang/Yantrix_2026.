from __future__ import annotations

from typing import Dict, List

from fastapi import APIRouter, HTTPException, Query, Request, Response

from app.api.auth_helpers import (
    CSRF_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    get_client_ip,
    require_auth,
)
from app.models.schemas import (
    ActiveSessionInfo,
    AdminCreateUserRequest,
    AdminRecoveryResetRequest,
    AdminResetPasswordRequest,
    AdminUpdateUserRequest,
    AuthMeResponse,
    AuthSessionResponse,
    AuthUserPublic,
    BootstrapAdminRequest,
    BootstrapAdminResponse,
    ChangePasswordRequest,
    CreateAccountRequest,
    CreateAccountResponse,
    ForgotPasswordRequest,
    LoginRequest,
    ProfileUpdateRequest,
    ResetPasswordRequest,
    SecurityAuditLogItem,
)
from app.services.auth_db import AuthError
from app.services.email_service import EmailDeliveryError, EmailServiceNotConfiguredError

auth_router = APIRouter(prefix="/api")


def _set_auth_cookies(
    response: Response,
    *,
    session_token: str,
    csrf_token: str,
    max_age: int,
    cookie_secure: bool,
) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session_token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=cookie_secure,
        path="/",
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        max_age=max_age,
        httponly=False,
        samesite="lax",
        secure=cookie_secure,
        path="/",
    )


def _clear_auth_cookies(response: Response) -> None:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    response.delete_cookie(key=CSRF_COOKIE_NAME, path="/")


@auth_router.get("/auth/me", response_model=AuthMeResponse)
def get_auth_me(request: Request, response: Response) -> AuthMeResponse:
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    c = request.app.state.container
    try:
        needs_setup = c.auth_db.admin_count() == 0
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Authentication database unavailable ({type(exc).__name__}). Please retry.",
        ) from exc

    if not c.config.auth_required:
        user = require_auth(request, verify_csrf=False)
        return AuthMeResponse(
            authenticated=True,
            user=user,
            csrf_token="test-csrf-token",
            needs_admin_setup=False,
            auth_required=False,
        )

    raw_session = request.cookies.get(SESSION_COOKIE_NAME)
    try:
        sess = c.auth_db.get_session(raw_session)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Authentication database unavailable ({type(exc).__name__}). Please retry.",
        ) from exc
    if not sess:
        if raw_session:
            _clear_auth_cookies(response)
        return AuthMeResponse(
            authenticated=False,
            user=None,
            csrf_token=None,
            needs_admin_setup=needs_setup,
            auth_required=True,
        )
    user, csrf_token = sess
    return AuthMeResponse(
        authenticated=True,
        user=user,
        csrf_token=csrf_token,
        needs_admin_setup=needs_setup,
        auth_required=True,
    )


@auth_router.post("/auth/login", response_model=AuthSessionResponse)
def login(request: Request, response: Response, payload: LoginRequest) -> AuthSessionResponse:
    c = request.app.state.container
    identifier = (payload.identifier or payload.email or "").strip()
    if not identifier:
        raise HTTPException(status_code=422, detail="Please enter your email address or Staff ID.")

    ip = get_client_ip(request)
    ua = request.headers.get("user-agent")
    try:
        user, raw_token, csrf_token, ttl = c.auth_db.authenticate(
            identifier=identifier,
            password=payload.password,
            remember_me=payload.remember_me,
            ip_address=ip,
            user_agent=ua,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=exc.headers) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Authentication database unavailable ({type(exc).__name__}). Please retry.",
        ) from exc

    _set_auth_cookies(
        response,
        session_token=raw_token,
        csrf_token=csrf_token,
        max_age=ttl,
        cookie_secure=c.config.cookie_secure,
    )
    return AuthSessionResponse(
        authenticated=True,
        user=user,
        csrf_token=csrf_token,
        message="Login successful.",
    )


@auth_router.post("/auth/bootstrap-admin", response_model=BootstrapAdminResponse, status_code=201)
def bootstrap_admin(
    request: Request, response: Response, payload: BootstrapAdminRequest
) -> BootstrapAdminResponse:
    c = request.app.state.container
    if payload.password != payload.confirm_password:
        raise HTTPException(status_code=422, detail="Password and Confirm Password do not match.")

    ip = get_client_ip(request)
    try:
        user = c.auth_db.create_initial_admin(
            full_name=payload.full_name,
            email=payload.email,
            password=payload.password,
            ip_address=ip,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=exc.headers) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Authentication database unavailable ({type(exc).__name__}). Please retry.",
        ) from exc

    _clear_auth_cookies(response)
    return BootstrapAdminResponse(
        created=True,
        authenticated=False,
        needs_admin_setup=False,
        user=user,
        message="Initial Admin account created. Please sign in.",
    )


@auth_router.post("/auth/create-account", response_model=CreateAccountResponse, status_code=201)
def create_account(
    request: Request, response: Response, payload: CreateAccountRequest
) -> CreateAccountResponse:
    c = request.app.state.container
    if payload.password != payload.confirm_password:
        raise HTTPException(status_code=422, detail="Password and Confirm Password do not match.")
    if payload.role not in ("faculty", "staff"):
        raise HTTPException(status_code=403, detail="Only Faculty and Staff accounts can be created here.")

    ip = get_client_ip(request)
    try:
        user = c.auth_db.create_user(
            full_name=payload.full_name,
            email=payload.email,
            university_id=payload.university_id,
            department=payload.department,
            role=payload.role,
            password=payload.password,
            ip_address=ip,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=exc.headers) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Authentication database unavailable ({type(exc).__name__}). Please retry.",
        ) from exc

    _clear_auth_cookies(response)
    return CreateAccountResponse(
        created=True,
        authenticated=False,
        user=user,
        message="Account created successfully. Please sign in.",
    )


@auth_router.post("/auth/logout")
def logout(request: Request, response: Response) -> Dict[str, str]:
    c = request.app.state.container
    require_auth(request, verify_csrf=True)
    raw_session = request.cookies.get(SESSION_COOKIE_NAME)
    c.auth_db.revoke_session(raw_session)
    _clear_auth_cookies(response)
    return {"message": "Logged out successfully."}


@auth_router.post("/auth/forgot-password")
def forgot_password(request: Request, payload: ForgotPasswordRequest) -> Dict[str, str]:
    c = request.app.state.container
    if not c.email_service.is_configured():
        raise HTTPException(
            status_code=503,
            detail=(
                "Password reset email delivery is unavailable because SMTP is not configured. "
                "Contact an Administrator to configure SMTP settings or reset your account password."
            ),
        )

    ip = get_client_ip(request)
    try:
        issued = c.auth_db.create_password_reset_token(email=payload.email, ip_address=ip)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


    if issued is not None:
        user, raw_token, ttl_seconds = issued
        try:
            c.email_service.send_password_reset_email(
                to_email=user.email,
                full_name=user.full_name,
                reset_token=raw_token,
                expires_minutes=max(1, ttl_seconds // 60),
            )
        except EmailServiceNotConfiguredError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except EmailDeliveryError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "message": "If an active personnel account matches that email address, a password reset link has been sent."
    }


@auth_router.post("/auth/reset-password")
def reset_password(request: Request, payload: ResetPasswordRequest) -> Dict[str, str]:
    c = request.app.state.container
    if payload.new_password != payload.confirm_password:
        raise HTTPException(status_code=422, detail="New password and confirmation do not match.")

    ip = get_client_ip(request)
    try:
        c.auth_db.consume_password_reset_token(
            raw_token=payload.token,
            new_password=payload.new_password,
            ip_address=ip,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


    return {"message": "Your password has been reset successfully. Please sign in."}


@auth_router.post("/auth/admin-recovery")
def admin_recovery_reset(request: Request, payload: AdminRecoveryResetRequest) -> Dict[str, str]:
    c = request.app.state.container
    expected = (c.config.admin_config_token or "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail=(
                "Server-secret Admin recovery is disabled because ADMIN_CONFIG_TOKEN is not configured. "
                "Configure SMTP email delivery or set ADMIN_CONFIG_TOKEN in your server environment."
            ),
        )
    if payload.new_password != payload.confirm_password:
        raise HTTPException(status_code=422, detail="New password and confirmation do not match.")

    ip = get_client_ip(request)
    try:
        c.auth_db.recover_admin_password_with_token(
            email=payload.email,
            provided_token=payload.recovery_token,
            expected_token=expected,
            new_password=payload.new_password,
            ip_address=ip,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=exc.headers) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Authentication database unavailable ({type(exc).__name__}). Please retry.",
        ) from exc

    return {"message": "Administrator password updated successfully. Please sign in with your new password."}


@auth_router.get("/auth/profile", response_model=AuthUserPublic)
def get_profile(request: Request) -> AuthUserPublic:
    return require_auth(request, verify_csrf=False)


@auth_router.patch("/auth/profile", response_model=AuthUserPublic)
def update_profile(request: Request, payload: ProfileUpdateRequest) -> AuthUserPublic:
    c = request.app.state.container
    user = require_auth(request, verify_csrf=True)
    try:
        return c.auth_db.update_profile(
            user_id=user.user_id,
            full_name=payload.full_name,
            department=payload.department,
            university_id=payload.university_id,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc



@auth_router.post("/auth/change-password")
def change_password(request: Request, payload: ChangePasswordRequest) -> Dict[str, str]:
    c = request.app.state.container
    user = require_auth(request, verify_csrf=True)
    if payload.new_password != payload.confirm_password:
        raise HTTPException(status_code=422, detail="New password and confirmation do not match.")
    raw_session = request.cookies.get(SESSION_COOKIE_NAME)
    try:
        c.auth_db.change_password(
            user_id=user.user_id,
            current_password=payload.current_password,
            new_password=payload.new_password,
            current_session_token=raw_session,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return {"message": "Password updated successfully."}


# ---------------------------------------------------------------------------
# Admin-Only Staff & Security Management Routes
# ---------------------------------------------------------------------------


@auth_router.get("/admin/users", response_model=List[AuthUserPublic])
def list_users(request: Request) -> List[AuthUserPublic]:
    c = request.app.state.container
    require_auth(request, allowed_roles=("admin",), verify_csrf=False)
    return c.auth_db.list_users()


@auth_router.post("/admin/users", response_model=AuthUserPublic, status_code=201)
def admin_create_user(request: Request, payload: AdminCreateUserRequest) -> AuthUserPublic:
    c = request.app.state.container
    actor = require_auth(request, allowed_roles=("admin",), verify_csrf=True)
    ip = get_client_ip(request)
    try:
        return c.auth_db.create_user(
            full_name=payload.full_name,
            email=payload.email,
            university_id=payload.university_id,
            department=payload.department,
            role=payload.role,
            password=payload.password,
            ip_address=ip,
            actor_user_id=actor.user_id,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Authentication database unavailable ({type(exc).__name__}). Please retry.",
        ) from exc


@auth_router.patch("/admin/users/{target_user_id}", response_model=AuthUserPublic)
def admin_update_user(
    request: Request, target_user_id: str, payload: AdminUpdateUserRequest
) -> AuthUserPublic:
    c = request.app.state.container
    actor = require_auth(request, allowed_roles=("admin",), verify_csrf=True)
    try:
        return c.auth_db.admin_update_user(
            actor_user_id=actor.user_id,
            target_user_id=target_user_id,
            full_name=payload.full_name,
            department=payload.department,
            university_id=payload.university_id,
            role=payload.role,
            account_status=payload.account_status,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc



@auth_router.post("/admin/users/{target_user_id}/reset-password", response_model=AuthUserPublic)
def admin_reset_user_password(
    request: Request, target_user_id: str, payload: AdminResetPasswordRequest
) -> AuthUserPublic:
    c = request.app.state.container
    actor = require_auth(request, allowed_roles=("admin",), verify_csrf=True)
    if payload.new_password != payload.confirm_password:
        raise HTTPException(status_code=422, detail="New password and confirmation do not match.")
    try:
        return c.auth_db.admin_reset_password(
            actor_user_id=actor.user_id,
            target_user_id=target_user_id,
            new_password=payload.new_password,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc



@auth_router.post("/admin/users/{target_user_id}/revoke-sessions")
def admin_revoke_user_sessions(request: Request, target_user_id: str) -> Dict[str, int]:
    c = request.app.state.container
    actor = require_auth(request, allowed_roles=("admin",), verify_csrf=True)
    revoked = c.auth_db.revoke_user_sessions(
        actor_user_id=actor.user_id, target_user_id=target_user_id
    )
    return {"revoked_sessions": revoked}


@auth_router.delete("/admin/users/{target_user_id}")
def admin_delete_user(request: Request, target_user_id: str) -> Dict[str, str]:
    c = request.app.state.container
    actor = require_auth(request, allowed_roles=("admin",), verify_csrf=True)
    try:
        c.auth_db.delete_user(actor_user_id=actor.user_id, target_user_id=target_user_id)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return {"message": "Personnel account deleted."}


@auth_router.get("/admin/security/sessions", response_model=List[ActiveSessionInfo])
def admin_list_active_sessions(request: Request) -> List[ActiveSessionInfo]:
    c = request.app.state.container
    require_auth(request, allowed_roles=("admin",), verify_csrf=False)
    raw_session = request.cookies.get(SESSION_COOKIE_NAME)
    return c.auth_db.list_active_sessions(current_raw_token=raw_session)


@auth_router.delete("/admin/security/sessions/{session_id}")
def admin_revoke_session(request: Request, session_id: str) -> Dict[str, str]:
    c = request.app.state.container
    actor = require_auth(request, allowed_roles=("admin",), verify_csrf=True)
    try:
        c.auth_db.revoke_session_by_id(actor_user_id=actor.user_id, session_id=session_id)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return {"message": "Session revoked."}


@auth_router.get("/admin/security/login-logs", response_model=List[SecurityAuditLogItem])
def admin_list_login_logs(
    request: Request, limit: int = Query(default=100, ge=1, le=300)
) -> List[SecurityAuditLogItem]:
    c = request.app.state.container
    require_auth(request, allowed_roles=("admin",), verify_csrf=False)
    return c.auth_db.list_audit_logs(limit=limit)
