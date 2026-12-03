from __future__ import annotations

import hmac
from typing import Iterable, Optional

from fastapi import HTTPException, Request

from app.models.schemas import AuthUserPublic, UserRole

SESSION_COOKIE_NAME = "univex_session"
CSRF_COOKIE_NAME = "univex_csrf"
STATE_CHANGING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def get_client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def require_auth(
    request: Request,
    *,
    allowed_roles: Optional[Iterable[UserRole]] = None,
    verify_csrf: bool = True,
) -> AuthUserPublic:
    container = request.app.state.container
    if not container.config.auth_required:
        return AuthUserPublic(
            user_id="system_local",
            full_name="Local Test Admin",
            email="admin@univex.local",
            university_id="ADMIN-LOCAL",
            department="Administration",
            role="admin",
            account_status="active",
            created_at="2026-01-01T00:00:00+00:00",
        )

    raw_session = request.cookies.get(SESSION_COOKIE_NAME)
    if not raw_session:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")

    sess = container.auth_db.get_session(raw_session)
    if not sess:
        raise HTTPException(
            status_code=401,
            detail="Your session has expired or been revoked. Please log in again.",
        )

    user, expected_csrf = sess

    if verify_csrf and request.method.upper() in STATE_CHANGING_METHODS:
        header_csrf = (request.headers.get("x-csrf-token") or "").strip()
        if not header_csrf or not hmac.compare_digest(expected_csrf, header_csrf):
            raise HTTPException(status_code=403, detail="CSRF verification failed. Refresh and try again.")

    if allowed_roles is not None and user.role not in set(allowed_roles):
        raise HTTPException(
            status_code=403,
            detail=f"Access denied. Required role: {', '.join(allowed_roles)}.",
        )

    return user
