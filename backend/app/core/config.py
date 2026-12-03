from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional
from dotenv import dotenv_values, load_dotenv, set_key
from pydantic import BaseModel, Field

from app.services.secret_store import EncryptedSecretStore

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
IS_VERCEL = bool((os.getenv("VERCEL") or "").strip())

load_dotenv(BACKEND_DIR / ".env")
load_dotenv(PROJECT_ROOT / ".env")

def _detect_postgres_url() -> Optional[str]:
    for env_name in ("AUTH_DATABASE_URL", "POSTGRES_URL", "DATABASE_URL"):
        raw = (os.getenv(env_name) or "").strip()
        if raw.startswith(("postgres://", "postgresql://")):
            return raw
    return None


def _detect_postgres_unpooled_url() -> Optional[str]:
    for env_name in ("AUTH_DATABASE_UNPOOLED_URL", "POSTGRES_URL_NON_POOLING", "DATABASE_URL_UNPOOLED"):
        raw = (os.getenv(env_name) or "").strip()
        if raw.startswith(("postgres://", "postgresql://")):
            return raw
    return None


_SECRET_STORE = EncryptedSecretStore(
    Path("/tmp") if IS_VERCEL else BACKEND_DIR,
    fallback_seed=_detect_postgres_url() if IS_VERCEL else None,
)


class AppConfig(BaseModel):
    app_name: str = Field(default="UNIVEX AI")
    app_version: str = Field(default="1.1.0")
    app_env: str = Field(default="development")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    database_path: str = Field(
        default=str((PROJECT_ROOT / "data" / "university_intelligence.db").resolve())
    )
    auth_database_path: str = Field(
        default=str((BACKEND_DIR / "univex_auth.db").resolve())
    )
    auth_database_url: Optional[str] = Field(default=None)
    auth_database_unpooled_url: Optional[str] = Field(default=None)
    auth_required: bool = Field(default=True)
    session_ttl_seconds: int = Field(default=43200)
    remember_me_ttl_seconds: int = Field(default=2592000)
    reset_token_ttl_seconds: int = Field(default=900)
    cookie_secure: bool = Field(default=False)
    frontend_base_url: str = Field(default="http://localhost:5173")

    smtp_host: Optional[str] = Field(default=None)
    smtp_port: int = Field(default=587)
    smtp_username: Optional[str] = Field(default=None)
    smtp_password: Optional[str] = Field(default=None)
    smtp_from_email: Optional[str] = Field(default=None)
    smtp_use_tls: bool = Field(default=True)

    initial_admin_email: Optional[str] = Field(default=None)
    initial_admin_password: Optional[str] = Field(default=None)
    initial_admin_name: str = Field(default="System Administrator")

    query_timeout_seconds: float = Field(default=5.0)
    max_query_rows: int = Field(default=500)

    # Multi-provider AI settings
    ai_provider: str = Field(default="gemini")
    enable_fallback: bool = Field(default=True)
    ai_temperature: float = Field(default=0.1)
    ai_max_output_tokens: int = Field(default=4096)
    ai_request_timeout: float = Field(default=60.0)
    ai_max_retries: int = Field(default=2)
    ai_max_concurrency: int = Field(default=4)

    gemini_api_key: Optional[str] = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")

    groq_api_key: Optional[str] = Field(default=None)
    groq_model: str = Field(default="llama-3.3-70b-versatile")

    max_sql_retries: int = Field(default=3)
    max_verification_retries: int = Field(default=2)
    max_graph_iterations: int = Field(default=35)
    admin_config_token: Optional[str] = Field(default=None)

    cors_origins: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ]
    )

    @property
    def llm_provider(self) -> str:
        return self.ai_provider

    @llm_provider.setter
    def llm_provider(self, value: str) -> None:
        self.ai_provider = value


def _resolve_db_path(raw: Optional[str]) -> str:
    default_path = (PROJECT_ROOT / "data" / "university_intelligence.db").resolve()
    if not raw:
        return str(default_path)
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    cand_backend = (BACKEND_DIR / p).resolve()
    if cand_backend.exists():
        return str(cand_backend)
    cand_project = (PROJECT_ROOT / "data" / p.name).resolve()
    if cand_project.exists() and raw.endswith(".db"):
        return str(cand_project)
    return str(cand_backend)


def _parse_bool(val: Optional[str], default: bool) -> bool:
    if val is None or not val.strip():
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def load_config() -> AppConfig:
    is_vercel = bool((os.getenv("VERCEL") or "").strip())
    vercel_hosts = [
        h.strip()
        for h in (
            os.getenv("VERCEL_PROJECT_PRODUCTION_URL"),
            os.getenv("VERCEL_BRANCH_URL"),
            os.getenv("VERCEL_URL"),
        )
        if h and h.strip()
    ]
    cors_raw = os.getenv("CORS_ORIGINS", "")
    app_env_resolved = (os.getenv("APP_ENV") or ("production" if is_vercel else "development")).strip().lower()
    if cors_raw.strip():
        cors_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
    elif is_vercel or app_env_resolved == "production":
        cors_origins = [f"https://{h}" for h in vercel_hosts]
    else:
        cors_origins = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            *[f"https://{h}" for h in vercel_hosts],
        ]
    stored = _SECRET_STORE.load()

    provider = (
        stored.get("ai_provider")
        or os.getenv("AI_PROVIDER")
        or os.getenv("LLM_PROVIDER")
        or "gemini"
    ).strip().lower()
    if provider not in ("gemini", "groq"):
        provider = "gemini"

    def _pick_secret(store_key: str, *env_keys: str) -> Optional[str]:
        if store_key in stored:
            val = (stored.get(store_key) or "").strip()
            return val or None
        for ek in env_keys:
            ev = (os.getenv(ek) or "").strip()
            if ev:
                return ev
        return None

    default_auth_db = (Path("/tmp") / "univex_auth.db") if is_vercel else (BACKEND_DIR / "univex_auth.db")
    default_frontend_url = f"https://{vercel_hosts[0]}" if vercel_hosts else "http://localhost:5173"

    return AppConfig(
        app_name=os.getenv("APP_NAME", "UNIVEX AI"),
        app_env=os.getenv("APP_ENV", "production" if is_vercel else "development"),
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        database_path=_resolve_db_path(os.getenv("DATABASE_PATH")),
        auth_database_path=str(
            Path(os.getenv("AUTH_DATABASE_PATH") or default_auth_db).resolve()
        ),
        auth_database_url=_detect_postgres_url(),
        auth_database_unpooled_url=_detect_postgres_unpooled_url(),
        auth_required=_parse_bool(os.getenv("AUTH_REQUIRED"), True),
        session_ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "43200")),
        remember_me_ttl_seconds=int(os.getenv("REMEMBER_ME_TTL_SECONDS", "2592000")),
        reset_token_ttl_seconds=int(os.getenv("RESET_TOKEN_TTL_SECONDS", "900")),
        cookie_secure=_parse_bool(os.getenv("COOKIE_SECURE"), is_vercel),
        frontend_base_url=(os.getenv("FRONTEND_BASE_URL") or default_frontend_url).strip().rstrip("/"),
        smtp_host=(stored.get("smtp_host") or os.getenv("SMTP_HOST") or "").strip() or None,
        smtp_port=int(stored.get("smtp_port") or os.getenv("SMTP_PORT", "587")),
        smtp_username=(stored.get("smtp_username") or os.getenv("SMTP_USERNAME") or "").strip() or None,
        smtp_password=_pick_secret("smtp_password", "SMTP_PASSWORD"),
        smtp_from_email=(stored.get("smtp_from_email") or os.getenv("SMTP_FROM_EMAIL") or "").strip() or None,
        smtp_use_tls=(
            bool(stored["smtp_use_tls"])
            if "smtp_use_tls" in stored
            else _parse_bool(os.getenv("SMTP_USE_TLS"), True)
        ),
        initial_admin_email=(os.getenv("UNIVEX_INITIAL_ADMIN_EMAIL") or "").strip() or None,
        initial_admin_password=(os.getenv("UNIVEX_INITIAL_ADMIN_PASSWORD") or "").strip() or None,
        initial_admin_name=(os.getenv("UNIVEX_INITIAL_ADMIN_NAME") or "System Administrator").strip(),
        query_timeout_seconds=float(
            stored.get("query_timeout_seconds") or os.getenv("QUERY_TIMEOUT_SECONDS", "5.0")
        ),
        max_query_rows=int(stored.get("max_query_rows") or os.getenv("MAX_QUERY_ROWS", "500")),
        ai_provider=provider,
        enable_fallback=(
            bool(stored["enable_fallback"])
            if "enable_fallback" in stored
            else _parse_bool(os.getenv("ENABLE_FALLBACK"), True)
        ),
        ai_temperature=float(stored.get("ai_temperature") or os.getenv("AI_TEMPERATURE", "0.1")),
        ai_max_output_tokens=int(
            stored.get("ai_max_output_tokens") or os.getenv("AI_MAX_OUTPUT_TOKENS", "4096")
        ),
        ai_request_timeout=float(
            stored.get("ai_request_timeout") or os.getenv("AI_REQUEST_TIMEOUT", "60")
        ),
        ai_max_retries=int(stored.get("ai_max_retries") or os.getenv("AI_MAX_RETRIES", "2")),
        ai_max_concurrency=int(os.getenv("AI_MAX_CONCURRENCY", "4")),
        gemini_api_key=_pick_secret("gemini_api_key", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
        gemini_model=(stored.get("gemini_model") or os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip(),
        groq_api_key=_pick_secret("groq_api_key", "GROQ_API_KEY"),
        groq_model=(stored.get("groq_model") or os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile").strip(),
        max_sql_retries=int(os.getenv("MAX_SQL_RETRIES", "3")),
        max_verification_retries=int(os.getenv("MAX_VERIFICATION_RETRIES", "2")),
        max_graph_iterations=int(os.getenv("MAX_GRAPH_ITERATIONS", "35")),
        admin_config_token=(os.getenv("ADMIN_CONFIG_TOKEN") or "").strip() or None,
        cors_origins=cors_origins,
    )


config = load_config()


def read_env_file_keys() -> Dict[str, Optional[str]]:
    """Reads non-empty API keys and provider settings from .env files on disk."""
    merged: Dict[str, str] = {}
    for p in (PROJECT_ROOT / ".env", BACKEND_DIR / ".env"):
        if p.exists():
            for k, v in dotenv_values(p).items():
                if v is not None and str(v).strip():
                    merged[k] = str(v).strip()
    return {
        "gemini_api_key": merged.get("GEMINI_API_KEY") or merged.get("GOOGLE_API_KEY"),
        "groq_api_key": merged.get("GROQ_API_KEY"),
        "ai_provider": (merged.get("AI_PROVIDER") or merged.get("LLM_PROVIDER") or "").lower() or None,
    }


def apply_secret_overrides(cfg: AppConfig, stored: Dict[str, Any]) -> None:
    """Applies persisted settings dictionary onto an AppConfig instance."""
    if not stored:
        return
    if stored.get("ai_provider") in ("gemini", "groq"):
        cfg.ai_provider = stored["ai_provider"]
    if "enable_fallback" in stored:
        cfg.enable_fallback = bool(stored["enable_fallback"])
    if stored.get("gemini_model"):
        cfg.gemini_model = str(stored["gemini_model"]).strip()
    if "gemini_api_key" in stored:
        cfg.gemini_api_key = (stored.get("gemini_api_key") or "").strip() or None
    if stored.get("groq_model"):
        cfg.groq_model = str(stored["groq_model"]).strip()
    if "groq_api_key" in stored:
        cfg.groq_api_key = (stored.get("groq_api_key") or "").strip() or None
    if stored.get("ai_temperature") is not None:
        cfg.ai_temperature = float(stored["ai_temperature"])
    if stored.get("ai_max_output_tokens") is not None:
        cfg.ai_max_output_tokens = int(stored["ai_max_output_tokens"])
    if stored.get("ai_request_timeout") is not None:
        cfg.ai_request_timeout = float(stored["ai_request_timeout"])
    if stored.get("ai_max_retries") is not None:
        cfg.ai_max_retries = int(stored["ai_max_retries"])
    if stored.get("query_timeout_seconds") is not None:
        cfg.query_timeout_seconds = float(stored["query_timeout_seconds"])
    if stored.get("max_query_rows") is not None:
        cfg.max_query_rows = int(stored["max_query_rows"])
    for key in ("smtp_host", "smtp_username", "smtp_password", "smtp_from_email"):
        if key in stored:
            setattr(cfg, key, (stored.get(key) or "").strip() or None)
    if stored.get("smtp_port") is not None:
        cfg.smtp_port = int(stored["smtp_port"])
    if "smtp_use_tls" in stored:
        cfg.smtp_use_tls = bool(stored["smtp_use_tls"])


def load_shared_secret_settings(auth_db: Any, secret_store: Optional[EncryptedSecretStore] = None) -> Dict[str, Any]:
    store = secret_store or _SECRET_STORE
    blob = auth_db.get_app_setting("secret_store_blob")
    if not blob:
        return {}
    return store.decrypt_bytes(blob.encode("utf-8"))


def persist_secret_settings(
    updates: Dict[str, Any],
    secret_store: Optional[EncryptedSecretStore] = None,
    auth_db: Any = None,
) -> None:
    """Persists runtime configuration & API keys into the Fernet-encrypted store without touching deployment env vars."""
    store = secret_store or _SECRET_STORE
    if auth_db is not None and getattr(auth_db, "_is_postgres", False):
        current = load_shared_secret_settings(auth_db, store)
        for k, v in updates.items():
            if v is None:
                current.pop(k, None)
            else:
                current[k] = v
        encrypted = store.encrypt_dict(current).decode("utf-8")
        auth_db.set_app_setting("secret_store_blob", encrypted)
        try:
            store.save(current)
        except OSError:
            pass
        return
    store.update(updates)


def persist_env_settings(updates: Dict[str, str], env_file: Optional[Path] = None) -> None:
    """Safely persists non-empty configuration updates to a specified .env file without logging secrets."""
    target = env_file or (BACKEND_DIR / ".env")
    if not target.exists():
        example = BACKEND_DIR / ".env.example"
        if example.exists():
            target.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            target.touch()
    for key, value in updates.items():
        if value is not None:
            set_key(str(target), key, str(value), quote_mode="auto")
