from __future__ import annotations

from typing import Callable, Optional

from app.core.config import (
    _SECRET_STORE,
    AppConfig,
    apply_secret_overrides,
    config as default_config,
    load_shared_secret_settings,
    read_env_file_keys,
)
from app.database.connection import ReadOnlyDatabaseConnection
from app.database.schema_manager import SchemaManager
from app.orchestration.workflow import UnivexWorkflowRunner
from app.services.api_health import AIHealthMonitor
from app.services.auth_db import AuthDatabase
from app.services.email_service import SMTPEmailService
from app.services.event_bus import TelemetryAndHistoryStore
from app.services.llm_service import ConfigurableLLMService, LLMClientProtocol


class AppContainer:
    """Application service container holding DB connection, auth DB, schema manager, AI providers, telemetry, and runner."""

    def __init__(
        self,
        *,
        app_config: Optional[AppConfig] = None,
        llm_client: Optional[LLMClientProtocol] = None,
        email_sender_override: Optional[Callable[[str, str, str, str], None]] = None,
    ) -> None:
        self.config = app_config or default_config.model_copy(deep=True)
        self.auth_db = AuthDatabase(
            self.config.auth_database_path,
            db_url=self.config.auth_database_url,
            unpooled_db_url=self.config.auth_database_unpooled_url,
            session_ttl_seconds=self.config.session_ttl_seconds,
            remember_me_ttl_seconds=self.config.remember_me_ttl_seconds,
            reset_token_ttl_seconds=self.config.reset_token_ttl_seconds,
        )
        self._last_shared_settings_ts: Optional[str] = None
        if self.config.app_env != "test" and self.auth_db._is_postgres:
            try:
                blob, ts = self.auth_db.get_app_setting_with_meta("secret_store_blob")
                if blob:
                    apply_secret_overrides(self.config, _SECRET_STORE.decrypt_bytes(blob.encode("utf-8")))
                    self._last_shared_settings_ts = ts
            except Exception:
                pass
        try:
            self.auth_db.ensure_env_initial_admin(
                email=self.config.initial_admin_email,
                password=self.config.initial_admin_password,
                full_name=self.config.initial_admin_name,
            )
        except Exception:
            pass
        self.email_service = SMTPEmailService(
            self.config, sender_override=email_sender_override
        )
        self.connection = ReadOnlyDatabaseConnection(
            self.config.database_path,
            timeout_seconds=self.config.query_timeout_seconds,
        )
        self.schema_manager = SchemaManager(self.connection)
        self.ai_health = AIHealthMonitor()
        self.llm: LLMClientProtocol = llm_client or ConfigurableLLMService(
            self.config, health_monitor=self.ai_health
        )
        self.store = TelemetryAndHistoryStore()
        self.runner = UnivexWorkflowRunner(
            config=self.config,
            llm=self.llm,
            connection=self.connection,
            schema_manager=self.schema_manager,
            store=self.store,
        )

    def sync_env_keys_if_needed(self) -> None:
        """Hot-loads newly added keys from backend/.env or shared Postgres app_settings without restart."""
        if self.config.app_env == "test" or not isinstance(self.llm, ConfigurableLLMService):
            return
        if self.auth_db._is_postgres:
            try:
                blob, ts = self.auth_db.get_app_setting_with_meta("secret_store_blob")
                if blob and ts != self._last_shared_settings_ts:
                    shared = _SECRET_STORE.decrypt_bytes(blob.encode("utf-8"))
                    self._last_shared_settings_ts = ts
                    if shared:
                        apply_secret_overrides(self.config, shared)
                        self.ai_health.reset_provider_status("gemini", configured=bool(self.config.gemini_api_key))
                        self.ai_health.reset_provider_status("groq", configured=bool(self.config.groq_api_key))
                        self.rebuild_runner()
                        self.store.reset_error_agents()
                        return
            except Exception:
                pass
        env_keys = read_env_file_keys()
        changed = False
        if not self.config.gemini_api_key and env_keys.get("gemini_api_key"):
            self.config.gemini_api_key = env_keys["gemini_api_key"]
            self.ai_health.reset_provider_status("gemini", configured=True)
            changed = True
        if not self.config.groq_api_key and env_keys.get("groq_api_key"):
            self.config.groq_api_key = env_keys["groq_api_key"]
            self.ai_health.reset_provider_status("groq", configured=True)
            changed = True
        if changed:
            self.rebuild_runner()
            self.store.reset_error_agents()

    def rebuild_runner(self) -> None:
        self.connection = ReadOnlyDatabaseConnection(
            self.config.database_path,
            timeout_seconds=self.config.query_timeout_seconds,
        )
        self.schema_manager = SchemaManager(self.connection)
        if isinstance(self.llm, ConfigurableLLMService):
            self.llm = ConfigurableLLMService(
                self.config,
                health_monitor=self.ai_health,
                providers_override=self.llm._providers_override,
            )
        self.runner = UnivexWorkflowRunner(
            config=self.config,
            llm=self.llm,
            connection=self.connection,
            schema_manager=self.schema_manager,
            store=self.store,
        )
