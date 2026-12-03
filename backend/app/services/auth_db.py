from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import time
import urllib.parse
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

from app.models.schemas import (
    AccountStatus,
    ActiveSessionInfo,
    AuthUserPublic,
    QueryExecuteResponse,
    QueryHistoryItem,
    SecurityAuditLogItem,
    UserRole,
)

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
ALLOWED_ROLES = {"admin", "faculty", "staff"}
ALLOWED_STATUSES = {"active", "inactive", "suspended"}
PASSWORD_HASHER = PasswordHasher()


class AuthError(Exception):
    def __init__(self, message: str, status_code: int = 400, headers: Optional[dict[str, str]] = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.headers = headers or {}


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso_dt(raw: str) -> datetime:
    cleaned = (raw or "").strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _ensure_postgres_ssl_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    host = (parsed.hostname or "").lower()
    if host not in ("localhost", "127.0.0.1") and "sslmode" not in params:
        params["sslmode"] = ["require"]
        new_query = urllib.parse.urlencode(params, doseq=True)
        return urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment)
        )
    return url


def _is_unique_violation(exc: Exception) -> bool:
    if isinstance(exc, sqlite3.IntegrityError):
        return True
    if getattr(exc, "sqlstate", None) == "23505":
        return True
    msg = str(exc).lower()
    return "unique constraint" in msg or "duplicate key value violates unique constraint" in msg


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def normalize_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if not cleaned or not EMAIL_REGEX.match(cleaned):
        raise AuthError("Please enter a valid university email address.", status_code=422)
    return cleaned


def validate_password_strength(password: str) -> str:
    if not password or len(password) < 8:
        raise AuthError("Password must be at least 8 characters long.", status_code=422)
    if len(password) > 256:
        raise AuthError("Password must not exceed 256 characters.", status_code=422)
    checks = [
        (r"[A-Z]", "one uppercase letter"),
        (r"[a-z]", "one lowercase letter"),
        (r"[0-9]", "one number"),
        (r"[^A-Za-z0-9]", "one special character"),
    ]
    missing = [label for pattern, label in checks if not re.search(pattern, password)]
    if missing:
        raise AuthError(
            "Password must include at least " + ", ".join(missing) + ".",
            status_code=422,
        )
    return password


class _DbSession:
    """Thin database connection wrapper normalizing SQL placeholders across SQLite and PostgreSQL."""

    def __init__(self, conn: Any, *, is_postgres: bool) -> None:
        self._conn = conn
        self._is_postgres = is_postgres

    def execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        if self._is_postgres:
            pg_sql = sql.replace("%", "%%").replace("?", "%s")
            return self._conn.execute(pg_sql, tuple(params))
        return self._conn.execute(sql, tuple(params))

    def executescript(self, sql: str) -> Any:
        return self._conn.executescript(sql)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()


class AuthDatabase:
    """Dedicated SQLite / PostgreSQL Staff-Only authentication & security audit store."""

    MAX_LOGIN_ATTEMPTS = 5
    RATE_WINDOW_SECONDS = 900  # 15 minutes
    LOCKOUT_SECONDS = 900  # 15 minutes

    def __init__(
        self,
        db_path: str,
        *,
        db_url: Optional[str] = None,
        unpooled_db_url: Optional[str] = None,
        session_ttl_seconds: int = 43200,
        remember_me_ttl_seconds: int = 2592000,
        reset_token_ttl_seconds: int = 900,
    ) -> None:
        self.db_path = str(Path(db_path).resolve())
        cleaned_url = (db_url or "").strip()
        self.db_url = (
            _ensure_postgres_ssl_url(cleaned_url)
            if cleaned_url.startswith(("postgres://", "postgresql://"))
            else None
        )
        cleaned_unpooled = (unpooled_db_url or "").strip()
        self.unpooled_db_url = (
            _ensure_postgres_ssl_url(cleaned_unpooled)
            if cleaned_unpooled.startswith(("postgres://", "postgresql://"))
            else None
        )
        self._is_postgres = self.db_url is not None
        self.session_ttl_seconds = session_ttl_seconds
        self.remember_me_ttl_seconds = remember_me_ttl_seconds
        self.reset_token_ttl_seconds = reset_token_ttl_seconds
        self._lock = threading.RLock()
        self._schema_ready = False
        try:
            self._init_schema()
            self._schema_ready = True
        except Exception:
            if not self._is_postgres:
                raise
            # Allow ASGI module startup even if Neon compute is waking from suspend;
            # subsequent requests retry schema verification automatically.
            self._schema_ready = False

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._lock:
            if not self._schema_ready:
                self._init_schema()
                self._schema_ready = True

    def ping(self) -> bool:
        try:
            self.ensure_schema()
            with self._lock, self._connect() as conn:
                row = conn.execute("SELECT 1 AS ok").fetchone()
                return bool(row and row["ok"] == 1)
        except Exception:
            return False

    @contextmanager
    def _connect(self, *, use_unpooled: bool = False) -> Iterator[_DbSession]:
        if self._is_postgres:
            import psycopg
            from psycopg.rows import dict_row

            target_url = (
                self.unpooled_db_url
                if (use_unpooled and self.unpooled_db_url)
                else self.db_url
            )
            conn = None
            last_exc: Optional[Exception] = None
            for attempt in range(3):
                try:
                    # Disable server-side prepared statements for PgBouncer / Neon pooler compatibility
                    conn = psycopg.connect(
                        target_url,
                        row_factory=dict_row,
                        connect_timeout=12,
                        prepare_threshold=None,
                    )
                    break
                except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
                    last_exc = exc
                    if attempt < 2:
                        time.sleep(0.35 * (attempt + 1))
            if conn is None:
                assert last_exc is not None
                raise last_exc

            wrapped = _DbSession(conn, is_postgres=True)
            try:
                yield wrapped
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            return

        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        wrapped = _DbSession(conn, is_postgres=False)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA journal_mode = WAL")
            yield wrapped
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        if self._is_postgres:
            with self._lock, self._connect(use_unpooled=True) as conn:
                existing_tables = {
                    r["table_name"]
                    for r in conn.execute(
                        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
                    ).fetchall()
                }
                required_tables = {
                    "users",
                    "sessions",
                    "password_reset_tokens",
                    "auth_rate_limits",
                    "auth_audit_logs",
                    "app_settings",
                    "query_history",
                }
                has_lower_idx = False
                if "users" in existing_tables:
                    idx_row = conn.execute(
                        "SELECT to_regclass('public.idx_users_email_lower') AS oid_val"
                    ).fetchone()
                    has_lower_idx = bool(idx_row and idx_row["oid_val"] is not None)

                if required_tables.issubset(existing_tables) and has_lower_idx:
                    user_cols = {
                        r["column_name"]
                        for r in conn.execute(
                            "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = 'users'"
                        ).fetchall()
                    }
                    if {
                        "user_id",
                        "full_name",
                        "email",
                        "university_id",
                        "department",
                        "role",
                        "password_hash",
                        "account_status",
                        "created_at",
                        "last_login",
                    }.issubset(user_cols):
                        return

                # Serialize Postgres DDL migrations across concurrent serverless cold starts
                conn.execute("SELECT pg_advisory_xact_lock(782340)")
                self._apply_ddl(conn, is_postgres=True)
            return

        with self._lock, self._connect() as conn:
            # Check if upgrading from previous SQLite schema that allowed 'student'
            existing_sql = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='users'"
            ).fetchone()
            if existing_sql and "'student'" in (existing_sql["sql"] or ""):
                conn.executescript(
                    """
                    PRAGMA foreign_keys = OFF;
                    CREATE TABLE users_new (
                        user_id TEXT PRIMARY KEY,
                        full_name TEXT NOT NULL,
                        email TEXT NOT NULL UNIQUE,
                        university_id TEXT,
                        department TEXT NOT NULL,
                        role TEXT NOT NULL CHECK (role IN ('admin', 'faculty', 'staff')),
                        password_hash TEXT NOT NULL,
                        account_status TEXT NOT NULL DEFAULT 'active' CHECK (account_status IN ('active', 'inactive', 'suspended')),
                        created_at TEXT NOT NULL,
                        last_login TEXT
                    );
                    INSERT INTO users_new (
                        user_id, full_name, email, university_id, department, role,
                        password_hash, account_status, created_at, last_login
                    )
                    SELECT
                        user_id,
                        full_name,
                        email,
                        university_id,
                        department,
                        CASE WHEN role = 'administrator' THEN 'admin' ELSE role END,
                        password_hash,
                        CASE WHEN account_status = 'disabled' THEN 'inactive' ELSE account_status END,
                        created_at,
                        last_login
                    FROM users
                    WHERE role IN ('administrator', 'admin', 'faculty', 'staff');
                    DROP TABLE users;
                    ALTER TABLE users_new RENAME TO users;
                    DELETE FROM sessions WHERE user_id NOT IN (SELECT user_id FROM users);
                    DELETE FROM password_reset_tokens WHERE user_id NOT IN (SELECT user_id FROM users);
                    PRAGMA foreign_keys = ON;
                    """
                )
            self._apply_ddl(conn, is_postgres=False)

    def _apply_ddl(self, conn: _DbSession, *, is_postgres: bool) -> None:
        ddl_statements = [
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                university_id TEXT,
                department TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('admin', 'faculty', 'staff')),
                password_hash TEXT NOT NULL,
                account_status TEXT NOT NULL DEFAULT 'active' CHECK (account_status IN ('active', 'inactive', 'suspended')),
                created_at TEXT NOT NULL,
                last_login TEXT
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)",
            "CREATE INDEX IF NOT EXISTS idx_users_role ON users(role)",
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_staff_id
                ON users(UPPER(university_id)) WHERE university_id IS NOT NULL
            """,
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_token_hash TEXT PRIMARY KEY,
                csrf_token TEXT NOT NULL,
                user_id TEXT NOT NULL,
                remember_me INTEGER NOT NULL DEFAULT 0,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                user_agent TEXT,
                ip_address TEXT,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id)",
            "CREATE INDEX IF NOT EXISTS idx_sessions_exp ON sessions(expires_at)",
            """
            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used_at TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS auth_rate_limits (
                rate_key TEXT PRIMARY KEY,
                attempts INTEGER NOT NULL DEFAULT 0,
                window_started_at TEXT NOT NULL,
                locked_until TEXT
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS auth_audit_logs (
                log_id TEXT PRIMARY KEY,
                user_id TEXT,
                action TEXT NOT NULL,
                detail TEXT,
                ip_address TEXT,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                setting_key TEXT PRIMARY KEY,
                encrypted_value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS query_history (
                query_id TEXT PRIMARY KEY,
                user_id TEXT,
                session_id TEXT NOT NULL,
                workflow_id TEXT NOT NULL,
                question TEXT NOT NULL,
                status TEXT NOT NULL,
                provider TEXT,
                sql_text TEXT,
                row_count INTEGER NOT NULL DEFAULT 0,
                execution_duration_ms REAL NOT NULL DEFAULT 0.0,
                total_duration_ms REAL NOT NULL DEFAULT 0.0,
                verification_passed INTEGER,
                answer_preview TEXT NOT NULL DEFAULT '',
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_qhist_user_created ON query_history(user_id, created_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_qhist_session ON query_history(session_id)",
        ]
        for stmt in ddl_statements:
            conn.execute(stmt)

        if is_postgres:
            # Safe idempotent column migrations for older Postgres installations
            pg_migrations = [
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS university_id TEXT",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS account_status TEXT NOT NULL DEFAULT 'active'",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS last_login TEXT",
                "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS user_agent TEXT",
                "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS ip_address TEXT",
            ]
            for stmt in pg_migrations:
                conn.execute(stmt)

        # Enforce case-insensitive email uniqueness safely if no conflicting mixed-case rows exist
        dup_check = conn.execute(
            "SELECT COUNT(*) AS total_cnt, COUNT(DISTINCT LOWER(email)) AS uniq_cnt FROM users"
        ).fetchone()
        if dup_check and int(dup_check["total_cnt"]) == int(dup_check["uniq_cnt"]):
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_lower ON users(LOWER(email))"
            )

    def get_app_setting(self, key: str) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT encrypted_value FROM app_settings WHERE setting_key = ?",
                (key,),
            ).fetchone()
            return str(row["encrypted_value"]) if row else None

    def get_app_setting_with_meta(self, key: str) -> Tuple[Optional[str], Optional[str]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT encrypted_value, updated_at FROM app_settings WHERE setting_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None, None
            return str(row["encrypted_value"]), str(row["updated_at"])

    def set_app_setting(self, key: str, value: str) -> None:
        now = _now_utc().isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (setting_key, encrypted_value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    encrypted_value = EXCLUDED.encrypted_value,
                    updated_at = EXCLUDED.updated_at
                """,
                (key, value, now),
            )

    def _row_to_public_user(self, row: sqlite3.Row) -> AuthUserPublic:
        return AuthUserPublic(
            user_id=row["user_id"],
            full_name=row["full_name"],
            email=row["email"],
            university_id=row["university_id"],
            department=row["department"],
            role=row["role"],
            account_status=row["account_status"],
            created_at=row["created_at"],
            last_login=row["last_login"],
        )

    def _audit(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: Optional[str],
        action: str,
        detail: str,
        ip_address: Optional[str] = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO auth_audit_logs (log_id, user_id, action, detail, ip_address, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                f"log_{uuid.uuid4().hex[:12]}",
                user_id,
                action,
                detail[:300],
                (ip_address or "")[:64],
                _now_utc().isoformat(),
            ),
        )

    def admin_count(self) -> int:
        self.ensure_schema()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM users WHERE LOWER(role) = 'admin'"
            ).fetchone()
            return int(row["c"]) if row else 0

    def ensure_env_initial_admin(
        self, *, email: Optional[str], password: Optional[str], full_name: str = "System Administrator"
    ) -> None:
        if not email or not password:
            return
        with self._lock:
            if self.admin_count() > 0:
                return
            try:
                self.create_user(
                    full_name=full_name,
                    email=email,
                    university_id="ADMIN-001",
                    department="Administration",
                    role="admin",
                    password=password,
                )
            except AuthError:
                pass

    def create_user(
        self,
        *,
        full_name: str,
        email: str,
        university_id: Optional[str],
        department: str,
        role: UserRole,
        password: str,
        ip_address: Optional[str] = None,
        actor_user_id: Optional[str] = None,
    ) -> AuthUserPublic:
        if role not in ALLOWED_ROLES:
            raise AuthError("Only admin, faculty, and staff roles are permitted.", status_code=403)
        norm_email = normalize_email(email)
        validate_password_strength(password)
        cleaned_name = " ".join((full_name or "").split())
        if len(cleaned_name) < 2:
            raise AuthError("Full name must be at least 2 characters.", status_code=422)
        cleaned_dept = " ".join((department or "").split())
        if len(cleaned_dept) < 2:
            raise AuthError("Please enter a valid department.", status_code=422)
        cleaned_uid = (university_id or "").strip() or None

        pw_hash = PASSWORD_HASHER.hash(password)
        user_id = f"usr_{uuid.uuid4().hex[:12]}"
        created_at = _now_utc().isoformat()

        self.ensure_schema()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT user_id FROM users WHERE LOWER(email) = LOWER(?)", (norm_email,)
            ).fetchone()
            if existing is not None:
                raise AuthError("An account with this email address already exists.", status_code=409)
            if cleaned_uid:
                dup_uid = conn.execute(
                    "SELECT user_id FROM users WHERE UPPER(university_id) = UPPER(?)", (cleaned_uid,)
                ).fetchone()
                if dup_uid is not None:
                    raise AuthError("This Staff ID is already assigned to another account.", status_code=409)
            try:
                conn.execute(
                    """
                    INSERT INTO users (
                        user_id, full_name, email, university_id, department, role,
                        password_hash, account_status, created_at, last_login
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, NULL)
                    """,
                    (
                        user_id,
                        cleaned_name,
                        norm_email,
                        cleaned_uid,
                        cleaned_dept,
                        role,
                        pw_hash,
                        created_at,
                    ),
                )
            except Exception as exc:
                if _is_unique_violation(exc):
                    raise AuthError("An account with this email or Staff ID already exists.", status_code=409) from exc
                raise

            self._audit(
                conn,
                user_id=actor_user_id or user_id,
                action="user_created",
                detail=f"Provisioned {role} account for {norm_email}" + (f" ({cleaned_uid})" if cleaned_uid else ""),
                ip_address=ip_address,
            )
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            assert row is not None
            return self._row_to_public_user(row)

    def create_initial_admin(
        self,
        *,
        full_name: str,
        email: str,
        password: str,
        ip_address: Optional[str] = None,
    ) -> AuthUserPublic:
        """Atomically provisions the first system administrator once and locks initial setup permanently."""
        norm_email = normalize_email(email)
        validate_password_strength(password)
        cleaned_name = " ".join((full_name or "").split())
        if len(cleaned_name) < 2:
            raise AuthError("Full name must be at least 2 characters.", status_code=422)

        pw_hash = PASSWORD_HASHER.hash(password)
        user_id = f"usr_{uuid.uuid4().hex[:12]}"
        created_at = _now_utc().isoformat()

        self.ensure_schema()
        with self._lock, self._connect() as conn:
            if self._is_postgres:
                conn.execute("SELECT pg_advisory_xact_lock(782341)")
            existing_admins = conn.execute(
                "SELECT COUNT(*) AS c FROM users WHERE LOWER(role) = 'admin'"
            ).fetchone()
            if existing_admins and int(existing_admins["c"]) > 0:
                raise AuthError(
                    "Initial administrator setup is already complete and permanently disabled.",
                    status_code=403,
                )
            existing_email = conn.execute(
                "SELECT user_id FROM users WHERE LOWER(email) = LOWER(?)", (norm_email,)
            ).fetchone()
            if existing_email is not None:
                raise AuthError("An account with this email address already exists.", status_code=409)

            try:
                conn.execute(
                    """
                    INSERT INTO users (
                        user_id, full_name, email, university_id, department, role,
                        password_hash, account_status, created_at, last_login
                    )
                    VALUES (?, ?, ?, NULL, 'Administration', 'admin', ?, 'active', ?, NULL)
                    """,
                    (user_id, cleaned_name, norm_email, pw_hash, created_at),
                )
            except Exception as exc:
                if _is_unique_violation(exc):
                    raise AuthError("An account with this email address already exists.", status_code=409) from exc
                raise
            self._audit(
                conn,
                user_id=user_id,
                action="initial_admin_created",
                detail=f"Initial Admin account created for {norm_email}",
                ip_address=ip_address,
            )
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            assert row is not None
            return self._row_to_public_user(row)

    def _check_rate_limit(self, conn: sqlite3.Connection, rate_key: str) -> None:
        row = conn.execute("SELECT * FROM auth_rate_limits WHERE rate_key = ?", (rate_key,)).fetchone()
        if not row:
            return
        now = _now_utc()
        locked_until = row["locked_until"]
        if locked_until:
            lock_dt = _parse_iso_dt(locked_until)
            if lock_dt > now:
                remaining = int((lock_dt - now).total_seconds()) + 1
                raise AuthError(
                    f"Too many failed login attempts. Try again in {max(1, remaining // 60)} minute(s).",
                    status_code=429,
                    headers={"Retry-After": str(remaining)},
                )
            conn.execute("DELETE FROM auth_rate_limits WHERE rate_key = ?", (rate_key,))

    def _record_failed_attempt(self, conn: sqlite3.Connection, rate_key: str) -> None:
        now = _now_utc()
        row = conn.execute("SELECT * FROM auth_rate_limits WHERE rate_key = ?", (rate_key,)).fetchone()
        if not row:
            conn.execute(
                "INSERT INTO auth_rate_limits (rate_key, attempts, window_started_at, locked_until) VALUES (?, 1, ?, NULL)",
                (rate_key, now.isoformat()),
            )
            return

        win_start = _parse_iso_dt(row["window_started_at"])
        if (now - win_start).total_seconds() > self.RATE_WINDOW_SECONDS:
            conn.execute(
                "UPDATE auth_rate_limits SET attempts = 1, window_started_at = ?, locked_until = NULL WHERE rate_key = ?",
                (now.isoformat(), rate_key),
            )
            return

        attempts = int(row["attempts"]) + 1
        locked_until = None
        if attempts >= self.MAX_LOGIN_ATTEMPTS:
            locked_until = (now + timedelta(seconds=self.LOCKOUT_SECONDS)).isoformat()
        conn.execute(
            "UPDATE auth_rate_limits SET attempts = ?, locked_until = ? WHERE rate_key = ?",
            (attempts, locked_until, rate_key),
        )

    def _clear_rate_limit(self, conn: sqlite3.Connection, rate_key: str) -> None:
        conn.execute("DELETE FROM auth_rate_limits WHERE rate_key = ?", (rate_key,))

    def authenticate(
        self,
        *,
        identifier: str,
        password: str,
        remember_me: bool = False,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Tuple[AuthUserPublic, str, str, int]:
        """Verifies Staff/Faculty/Admin credentials by Email or Staff ID using Argon2id."""
        cleaned_id = (identifier or "").strip()
        if not cleaned_id:
            raise AuthError("Invalid email/Staff ID or password.", status_code=401)

        rate_key = f"login:{ip_address or 'unknown'}:{cleaned_id.lower()}"

        self.ensure_schema()
        with self._lock, self._connect() as conn:
            self._check_rate_limit(conn, rate_key)

            row = conn.execute(
                """
                SELECT * FROM users
                WHERE LOWER(email) = LOWER(?) OR (university_id IS NOT NULL AND UPPER(university_id) = UPPER(?))
                LIMIT 1
                """,
                (cleaned_id, cleaned_id),
            ).fetchone()
            if not row:
                self._record_failed_attempt(conn, rate_key)
                self._audit(
                    conn,
                    user_id=None,
                    action="login_failed",
                    detail=f"Unknown identifier: {cleaned_id[:120]}",
                    ip_address=ip_address,
                )
                conn.commit()
                raise AuthError("Invalid email/Staff ID or password.", status_code=401)

            if row["account_status"] != "active":
                status_label = row["account_status"]
                self._audit(
                    conn,
                    user_id=row["user_id"],
                    action="login_blocked",
                    detail=f"Blocked login for {status_label} account ({row['email']})",
                    ip_address=ip_address,
                )
                conn.commit()
                raise AuthError(
                    f"This account is {status_label}. Contact a system administrator.",
                    status_code=403,
                )

            try:
                PASSWORD_HASHER.verify(row["password_hash"], password)
            except (VerifyMismatchError, InvalidHashError) as exc:
                self._record_failed_attempt(conn, rate_key)
                self._audit(
                    conn,
                    user_id=row["user_id"],
                    action="login_failed",
                    detail=f"Incorrect password for {row['email']}",
                    ip_address=ip_address,
                )
                conn.commit()
                raise AuthError("Invalid email/Staff ID or password.", status_code=401) from exc

            if PASSWORD_HASHER.check_needs_rehash(row["password_hash"]):
                new_hash = PASSWORD_HASHER.hash(password)
                conn.execute("UPDATE users SET password_hash = ? WHERE user_id = ?", (new_hash, row["user_id"]))

            self._clear_rate_limit(conn, rate_key)
            now = _now_utc()
            conn.execute("UPDATE users SET last_login = ? WHERE user_id = ?", (now.isoformat(), row["user_id"]))
            self._audit(
                conn,
                user_id=row["user_id"],
                action="login_success",
                detail=f"Signed in {row['email']} ({row['role']})",
                ip_address=ip_address,
            )

            raw_token, csrf_token, ttl = self._create_session_row(
                conn,
                user_id=row["user_id"],
                remember_me=remember_me,
                ip_address=ip_address,
                user_agent=user_agent,
            )
            updated_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (row["user_id"],)).fetchone()
            assert updated_row is not None
            return self._row_to_public_user(updated_row), raw_token, csrf_token, ttl

    def _create_session_row(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: str,
        remember_me: bool,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Tuple[str, str, int]:
        raw_token = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(24)
        ttl = self.remember_me_ttl_seconds if remember_me else self.session_ttl_seconds
        now = _now_utc()
        expires_at = (now + timedelta(seconds=ttl)).isoformat()
        conn.execute(
            """
            INSERT INTO sessions (
                session_token_hash, csrf_token, user_id, remember_me, expires_at,
                created_at, last_seen_at, user_agent, ip_address
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _hash_token(raw_token),
                csrf_token,
                user_id,
                1 if remember_me else 0,
                expires_at,
                now.isoformat(),
                now.isoformat(),
                (user_agent or "")[:240],
                (ip_address or "")[:64],
            ),
        )
        return raw_token, csrf_token, ttl

    def create_session_for_user(
        self,
        *,
        user_id: str,
        remember_me: bool = False,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Tuple[str, str, int]:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE users SET last_login = ? WHERE user_id = ?", (_now_utc().isoformat(), user_id))
            return self._create_session_row(
                conn,
                user_id=user_id,
                remember_me=remember_me,
                ip_address=ip_address,
                user_agent=user_agent,
            )

    def get_session(self, raw_token: Optional[str]) -> Optional[Tuple[AuthUserPublic, str]]:
        if not raw_token:
            return None
        self.ensure_schema()
        tok_hash = _hash_token(raw_token)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.csrf_token, s.expires_at, u.*
                FROM sessions s
                JOIN users u ON s.user_id = u.user_id
                WHERE s.session_token_hash = ?
                """,
                (tok_hash,),
            ).fetchone()
            if not row:
                return None

            exp_dt = _parse_iso_dt(row["expires_at"])
            now = _now_utc()
            if exp_dt <= now:
                conn.execute("DELETE FROM sessions WHERE session_token_hash = ?", (tok_hash,))
                return None

            if row["account_status"] != "active" or row["role"] not in ALLOWED_ROLES:
                conn.execute("DELETE FROM sessions WHERE session_token_hash = ?", (tok_hash,))
                return None

            conn.execute(
                "UPDATE sessions SET last_seen_at = ? WHERE session_token_hash = ?",
                (now.isoformat(), tok_hash),
            )
            return self._row_to_public_user(row), str(row["csrf_token"])

    def verify_csrf(self, raw_token: Optional[str], header_csrf: Optional[str]) -> bool:
        sess = self.get_session(raw_token)
        if not sess or not header_csrf:
            return False
        _, expected_csrf = sess
        return hmac.compare_digest(expected_csrf, header_csrf.strip())

    def revoke_session(self, raw_token: Optional[str]) -> None:
        if not raw_token:
            return
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_token_hash = ?", (_hash_token(raw_token),))

    def expire_session_for_tests(self, raw_token: str) -> None:
        with self._lock, self._connect() as conn:
            past = (_now_utc() - timedelta(minutes=5)).isoformat()
            conn.execute(
                "UPDATE sessions SET expires_at = ? WHERE session_token_hash = ?",
                (past, _hash_token(raw_token)),
            )

    def create_password_reset_token(
        self, *, email: str, ip_address: Optional[str] = None
    ) -> Optional[Tuple[AuthUserPublic, str, int]]:
        norm_email = normalize_email(email)
        self.ensure_schema()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE LOWER(email) = LOWER(?)", (norm_email,)).fetchone()
            if not row or row["account_status"] != "active":
                return None

            conn.execute(
                "DELETE FROM password_reset_tokens WHERE user_id = ? AND used_at IS NULL",
                (row["user_id"],),
            )
            raw_token = secrets.token_urlsafe(32)
            now = _now_utc()
            expires_at = (now + timedelta(seconds=self.reset_token_ttl_seconds)).isoformat()
            conn.execute(
                """
                INSERT INTO password_reset_tokens (token_hash, user_id, expires_at, used_at, created_at)
                VALUES (?, ?, ?, NULL, ?)
                """,
                (_hash_token(raw_token), row["user_id"], expires_at, now.isoformat()),
            )
            self._audit(
                conn,
                user_id=row["user_id"],
                action="password_reset_requested",
                detail=f"Issued password reset token for {norm_email}",
                ip_address=ip_address,
            )
            return self._row_to_public_user(row), raw_token, self.reset_token_ttl_seconds

    def consume_password_reset_token(
        self, *, raw_token: str, new_password: str, ip_address: Optional[str] = None
    ) -> AuthUserPublic:
        validate_password_strength(new_password)
        tok_hash = _hash_token((raw_token or "").strip())
        now = _now_utc()

        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT pr.token_hash, pr.user_id, pr.expires_at, pr.used_at, u.*
                FROM password_reset_tokens pr
                JOIN users u ON pr.user_id = u.user_id
                WHERE pr.token_hash = ?
                """,
                (tok_hash,),
            ).fetchone()
            if not row:
                raise AuthError("Invalid or unrecognized password reset token.", status_code=400)
            if row["used_at"] is not None:
                raise AuthError("This password reset link has already been used.", status_code=400)
            if _parse_iso_dt(row["expires_at"]) <= now:
                raise AuthError("This password reset link has expired. Please request a new one.", status_code=400)

            pw_hash = PASSWORD_HASHER.hash(new_password)
            conn.execute("UPDATE users SET password_hash = ? WHERE user_id = ?", (pw_hash, row["user_id"]))
            conn.execute(
                "UPDATE password_reset_tokens SET used_at = ? WHERE token_hash = ?",
                (now.isoformat(), tok_hash),
            )
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (row["user_id"],))
            self._audit(
                conn,
                user_id=row["user_id"],
                action="password_reset_completed",
                detail=f"Password reset completed for {row['email']}",
                ip_address=ip_address,
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (row["user_id"],)).fetchone()
            assert updated is not None
            return self._row_to_public_user(updated)

    def update_profile(
        self,
        *,
        user_id: str,
        full_name: Optional[str] = None,
        department: Optional[str] = None,
        university_id: Optional[str] = None,
    ) -> AuthUserPublic:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if not row:
                raise AuthError("User not found.", status_code=404)
            new_name = " ".join((full_name if full_name is not None else row["full_name"]).split())
            if len(new_name) < 2:
                raise AuthError("Full name must be at least 2 characters.", status_code=422)
            new_dept = " ".join((department if department is not None else row["department"]).split())
            if len(new_dept) < 2:
                raise AuthError("Department must be at least 2 characters.", status_code=422)
            new_uid = (
                (university_id.strip() or None)
                if university_id is not None
                else row["university_id"]
            )
            if new_uid:
                dup = conn.execute(
                    "SELECT user_id FROM users WHERE UPPER(university_id) = UPPER(?) AND user_id != ?",
                    (new_uid, user_id),
                ).fetchone()
                if dup is not None:
                    raise AuthError("This Staff ID is already assigned to another account.", status_code=409)
            conn.execute(
                "UPDATE users SET full_name = ?, department = ?, university_id = ? WHERE user_id = ?",
                (new_name, new_dept, new_uid, user_id),
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            assert updated is not None
            return self._row_to_public_user(updated)

    def change_password(
        self,
        *,
        user_id: str,
        current_password: str,
        new_password: str,
        current_session_token: Optional[str] = None,
    ) -> None:
        validate_password_strength(new_password)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if not row:
                raise AuthError("User not found.", status_code=404)
            try:
                PASSWORD_HASHER.verify(row["password_hash"], current_password)
            except (VerifyMismatchError, InvalidHashError) as exc:
                raise AuthError("Current password is incorrect.", status_code=401) from exc

            new_hash = PASSWORD_HASHER.hash(new_password)
            conn.execute("UPDATE users SET password_hash = ? WHERE user_id = ?", (new_hash, user_id))
            if current_session_token:
                conn.execute(
                    "DELETE FROM sessions WHERE user_id = ? AND session_token_hash != ?",
                    (user_id, _hash_token(current_session_token)),
                )
            else:
                conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            self._audit(
                conn,
                user_id=user_id,
                action="password_changed",
                detail=f"Password updated by {row['email']}",
            )

    def list_users(self) -> List[AuthUserPublic]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY created_at DESC").fetchall()
            return [self._row_to_public_user(r) for r in rows]

    def admin_update_user(
        self,
        *,
        actor_user_id: str,
        target_user_id: str,
        full_name: Optional[str] = None,
        department: Optional[str] = None,
        university_id: Optional[str] = None,
        role: Optional[UserRole] = None,
        account_status: Optional[AccountStatus] = None,
    ) -> AuthUserPublic:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (target_user_id,)).fetchone()
            if not row:
                raise AuthError("User not found.", status_code=404)

            if target_user_id == actor_user_id:
                if role is not None and role != row["role"]:
                    raise AuthError("Administrators cannot demote or change their own role.", status_code=400)
                if account_status in ("inactive", "suspended"):
                    raise AuthError("Administrators cannot deactivate or suspend their own active account.", status_code=400)

            new_role = role or row["role"]
            if new_role not in ALLOWED_ROLES:
                raise AuthError("Invalid role specified.", status_code=422)
            new_status = account_status or row["account_status"]
            if new_status not in ALLOWED_STATUSES:
                raise AuthError("Invalid account status.", status_code=422)

            new_name = " ".join((full_name if full_name is not None else row["full_name"]).split())
            new_dept = " ".join((department if department is not None else row["department"]).split())
            new_uid = (
                (university_id.strip() or None)
                if university_id is not None
                else row["university_id"]
            )
            if new_uid:
                dup = conn.execute(
                    "SELECT user_id FROM users WHERE UPPER(university_id) = UPPER(?) AND user_id != ?",
                    (new_uid, target_user_id),
                ).fetchone()
                if dup is not None:
                    raise AuthError("This Staff ID is already assigned to another account.", status_code=409)

            conn.execute(
                """
                UPDATE users
                SET full_name = ?, department = ?, university_id = ?, role = ?, account_status = ?
                WHERE user_id = ?
                """,
                (new_name, new_dept, new_uid, new_role, new_status, target_user_id),
            )
            if new_status != "active":
                conn.execute("DELETE FROM sessions WHERE user_id = ?", (target_user_id,))
            self._audit(
                conn,
                user_id=actor_user_id,
                action="admin_user_updated",
                detail=f"Updated {row['email']}: role={new_role}, status={new_status}",
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (target_user_id,)).fetchone()
            assert updated is not None
            return self._row_to_public_user(updated)

    def recover_admin_password_with_token(
        self,
        *,
        email: str,
        provided_token: str,
        expected_token: str,
        new_password: str,
        ip_address: Optional[str] = None,
    ) -> AuthUserPublic:
        """Recovers an existing Admin account password using a server-configured ADMIN_CONFIG_TOKEN."""
        norm_email = normalize_email(email)
        validate_password_strength(new_password)
        rate_key = f"admin_recovery:{ip_address or 'unknown'}"

        self.ensure_schema()
        with self._lock, self._connect() as conn:
            self._check_rate_limit(conn, rate_key)
            if not expected_token or not hmac.compare_digest(expected_token.strip(), (provided_token or "").strip()):
                self._record_failed_attempt(conn, rate_key)
                self._audit(
                    conn,
                    user_id=None,
                    action="admin_recovery_failed",
                    detail=f"Invalid recovery token for {norm_email}",
                    ip_address=ip_address,
                )
                conn.commit()
                raise AuthError("Invalid server recovery token.", status_code=403)

            row = conn.execute(
                "SELECT * FROM users WHERE LOWER(email) = LOWER(?) AND LOWER(role) = 'admin' LIMIT 1",
                (norm_email,),
            ).fetchone()
            if not row:
                raise AuthError("No administrator account found for that email address.", status_code=404)
            if row["account_status"] != "active":
                raise AuthError(
                    f"Administrator account is {row['account_status']}. Contact infrastructure support.",
                    status_code=403,
                )

            self._clear_rate_limit(conn, rate_key)
            new_hash = PASSWORD_HASHER.hash(new_password)
            conn.execute("UPDATE users SET password_hash = ? WHERE user_id = ?", (new_hash, row["user_id"]))
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (row["user_id"],))
            conn.execute("DELETE FROM auth_rate_limits WHERE rate_key LIKE ?", (f"%:{norm_email}",))
            self._audit(
                conn,
                user_id=row["user_id"],
                action="admin_recovery_reset",
                detail=f"Recovered Admin password and revoked active sessions for {norm_email}",
                ip_address=ip_address,
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (row["user_id"],)).fetchone()
            assert updated is not None
            return self._row_to_public_user(updated)

    def admin_reset_password(
        self,
        *,
        actor_user_id: str,
        target_user_id: str,
        new_password: str,
    ) -> AuthUserPublic:
        validate_password_strength(new_password)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (target_user_id,)).fetchone()
            if not row:
                raise AuthError("User not found.", status_code=404)
            new_hash = PASSWORD_HASHER.hash(new_password)
            conn.execute("UPDATE users SET password_hash = ? WHERE user_id = ?", (new_hash, target_user_id))
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (target_user_id,))
            self._audit(
                conn,
                user_id=actor_user_id,
                action="admin_password_reset",
                detail=f"Admin reset password and revoked active sessions for {row['email']}",
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (target_user_id,)).fetchone()
            assert updated is not None
            return self._row_to_public_user(updated)

    def recover_admin_password_with_token(
        self,
        *,
        email: str,
        provided_token: str,
        expected_token: str,
        new_password: str,
        ip_address: Optional[str] = None,
    ) -> AuthUserPublic:
        """Recovers an existing Admin account password using a server-configured ADMIN_CONFIG_TOKEN."""
        norm_email = normalize_email(email)
        validate_password_strength(new_password)
        rate_key = f"admin_recovery:{ip_address or 'unknown'}"

        self.ensure_schema()
        with self._lock, self._connect() as conn:
            self._check_rate_limit(conn, rate_key)
            if not expected_token or not hmac.compare_digest(expected_token.strip(), (provided_token or "").strip()):
                self._record_failed_attempt(conn, rate_key)
                self._audit(
                    conn,
                    user_id=None,
                    action="admin_recovery_failed",
                    detail=f"Invalid recovery token for {norm_email}",
                    ip_address=ip_address,
                )
                conn.commit()
                raise AuthError("Invalid server recovery token.", status_code=403)

            row = conn.execute(
                "SELECT * FROM users WHERE LOWER(email) = LOWER(?) AND LOWER(role) = 'admin' LIMIT 1",
                (norm_email,),
            ).fetchone()
            if not row:
                raise AuthError("No administrator account found for that email address.", status_code=404)
            if row["account_status"] != "active":
                raise AuthError(
                    f"Administrator account is {row['account_status']}. Contact infrastructure support.",
                    status_code=403,
                )

            self._clear_rate_limit(conn, rate_key)
            new_hash = PASSWORD_HASHER.hash(new_password)
            conn.execute("UPDATE users SET password_hash = ? WHERE user_id = ?", (new_hash, row["user_id"]))
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (row["user_id"],))
            conn.execute("DELETE FROM auth_rate_limits WHERE rate_key LIKE ?", (f"%:{norm_email}",))
            self._audit(
                conn,
                user_id=row["user_id"],
                action="admin_recovery_reset",
                detail=f"Recovered Admin password and revoked active sessions for {norm_email}",
                ip_address=ip_address,
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (row["user_id"],)).fetchone()
            assert updated is not None
            return self._row_to_public_user(updated)

    def list_active_sessions(self, *, current_raw_token: Optional[str] = None) -> List[ActiveSessionInfo]:
        now = _now_utc().isoformat()
        curr_hash = _hash_token(current_raw_token) if current_raw_token else ""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            rows = conn.execute(
                """
                SELECT s.session_token_hash, s.user_id, s.ip_address, s.user_agent,
                       s.created_at, s.last_seen_at, s.expires_at,
                       u.full_name, u.email, u.role
                FROM sessions s
                JOIN users u ON s.user_id = u.user_id
                ORDER BY s.last_seen_at DESC
                """
            ).fetchall()
            return [
                ActiveSessionInfo(
                    session_id=r["session_token_hash"][:16],
                    user_id=r["user_id"],
                    full_name=r["full_name"],
                    email=r["email"],
                    role=r["role"],
                    ip_address=r["ip_address"],
                    user_agent=r["user_agent"],
                    created_at=r["created_at"],
                    last_seen_at=r["last_seen_at"],
                    expires_at=r["expires_at"],
                    is_current=(r["session_token_hash"] == curr_hash),
                )
                for r in rows
            ]

    def revoke_session_by_id(self, *, actor_user_id: str, session_id: str) -> None:
        cleaned = (session_id or "").strip().lower()
        if len(cleaned) < 8 or not re.match(r"^[a-f0-9]+$", cleaned):
            raise AuthError("Invalid session identifier.", status_code=422)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE SUBSTR(session_token_hash, 1, ?) = ?",
                (len(cleaned), cleaned),
            )
            if cur.rowcount == 0:
                raise AuthError("Active session not found.", status_code=404)
            self._audit(
                conn,
                user_id=actor_user_id,
                action="session_revoked",
                detail=f"Admin revoked session prefix {cleaned}",
            )

    def revoke_user_sessions(self, *, actor_user_id: str, target_user_id: str) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE user_id = ?", (target_user_id,))
            self._audit(
                conn,
                user_id=actor_user_id,
                action="user_sessions_revoked",
                detail=f"Admin revoked {cur.rowcount} session(s) for user {target_user_id}",
            )
            return cur.rowcount

    def list_audit_logs(self, *, limit: int = 100) -> List[SecurityAuditLogItem]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM auth_audit_logs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                SecurityAuditLogItem(
                    log_id=r["log_id"],
                    user_id=r["user_id"],
                    action=r["action"],
                    detail=r["detail"] or "",
                    ip_address=r["ip_address"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def delete_user(self, *, actor_user_id: str, target_user_id: str) -> None:
        if actor_user_id == target_user_id:
            raise AuthError("You cannot delete your own active administrator account.", status_code=400)
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM users WHERE user_id = ?", (target_user_id,))
            if cur.rowcount == 0:
                raise AuthError("User not found.", status_code=404)
            self._audit(
                conn,
                user_id=actor_user_id,
                action="admin_user_deleted",
                detail=f"Deleted user {target_user_id}",
            )

    def save_query_history(self, response: QueryExecuteResponse, *, user_id: Optional[str]) -> None:
        provider_label: Optional[str] = None
        if response.provider_metadata:
            used = response.provider_metadata.providers_used
            provider_label = (
                " → ".join(used) if used else response.provider_metadata.primary_provider
            )
        ver_flag: Optional[int] = None
        if response.verification is not None:
            ver_flag = 1 if response.verification.passed else 0
        row_count = response.result.row_count if response.result else 0
        exec_ms = response.result.execution_duration_ms if response.result else 0.0
        payload_json = response.model_dump_json()

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_history (
                    query_id, user_id, session_id, workflow_id, question, status, provider,
                    sql_text, row_count, execution_duration_ms, total_duration_ms,
                    verification_passed, answer_preview, response_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(query_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    response_json = EXCLUDED.response_json
                """,
                (
                    response.query_id,
                    user_id,
                    response.session_id,
                    response.workflow_id,
                    response.question,
                    response.status,
                    provider_label,
                    response.sql,
                    row_count,
                    exec_ms,
                    response.total_duration_ms,
                    ver_flag,
                    response.answer[:220],
                    payload_json,
                    response.created_at,
                ),
            )

    def list_query_history(
        self,
        *,
        limit: int = 50,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> List[QueryHistoryItem]:
        clauses: List[str] = []
        params: List[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT response_json, provider FROM query_history {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        items: List[QueryHistoryItem] = []
        for r in rows:
            resp = QueryExecuteResponse.model_validate_json(r["response_json"])
            items.append(
                QueryHistoryItem(
                    query_id=resp.query_id,
                    workflow_id=resp.workflow_id,
                    session_id=resp.session_id,
                    question=resp.question,
                    status=resp.status,
                    provider=r["provider"],
                    sql=resp.sql,
                    row_count=resp.result.row_count if resp.result else 0,
                    execution_duration_ms=(
                        resp.result.execution_duration_ms if resp.result else 0.0
                    ),
                    total_duration_ms=resp.total_duration_ms,
                    verification_passed=(
                        resp.verification.passed if resp.verification else None
                    ),
                    answer_preview=resp.answer[:220],
                    created_at=resp.created_at,
                    full_response=resp,
                )
            )
        return items

    def get_query_history_detail(self, query_id: str) -> Optional[Tuple[Optional[str], QueryExecuteResponse]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, response_json FROM query_history WHERE query_id = ?",
                (query_id,),
            ).fetchone()
            if not row:
                return None
            return row["user_id"], QueryExecuteResponse.model_validate_json(row["response_json"])

    def get_user_query_stats(self, *, user_id: Optional[str] = None) -> Dict[str, Any]:
        where_sql = "WHERE user_id = ?" if user_id is not None else ""
        params: Tuple[Any, ...] = (user_id,) if user_id is not None else ()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END), 0) AS completed_queries,
                    COALESCE(SUM(CASE WHEN verification_passed = 1 THEN 1 ELSE 0 END), 0) AS verified_queries,
                    COALESCE(AVG(total_duration_ms), 0.0) AS avg_total_duration_ms
                FROM query_history
                {where_sql}
                """,
                params,
            ).fetchone()
            if not row:
                return {
                    "total_queries": 0,
                    "completed_queries": 0,
                    "verified_queries": 0,
                    "avg_total_duration_ms": 0.0,
                }
            return {
                "total_queries": int(row["total_queries"] or 0),
                "completed_queries": int(row["completed_queries"] or 0),
                "verified_queries": int(row["verified_queries"] or 0),
                "avg_total_duration_ms": round(float(row["avg_total_duration_ms"] or 0.0), 2),
            }
