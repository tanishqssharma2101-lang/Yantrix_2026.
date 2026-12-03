from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Type, TypeVar

from pydantic import BaseModel

from app.core.config import AppConfig
from app.services.api_health import AIHealthMonitor
from app.services.provider_factory import (
    BaseLLMProvider,
    LLMAuthenticationError,
    LLMError,
    LLMNotConfiguredError,
    LLMResponse,
    LLMSchemaValidationError,
    ProviderFactory,
)

logger = logging.getLogger("univex.llm")
T = TypeVar("T", bound=BaseModel)


class LLMClientProtocol(Protocol):
    def is_configured(self) -> bool: ...

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        *,
        agent_id: str = "agent",
    ) -> str: ...

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Optional[Type[T]] = None,
        temperature: float = 0.1,
        *,
        agent_id: str = "agent",
    ) -> Dict[str, Any]: ...


class ConfigurableLLMService:
    """Unified LLM execution service with retries, exponential backoff, concurrency caps, fallback, and telemetry."""

    def __init__(
        self,
        app_config: AppConfig,
        *,
        health_monitor: Optional[AIHealthMonitor] = None,
        providers_override: Optional[Dict[str, BaseLLMProvider]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = app_config
        self.health = health_monitor or AIHealthMonitor()
        self._providers_override = providers_override
        self._sleep = sleep_fn
        self._semaphore = threading.BoundedSemaphore(max(1, app_config.ai_max_concurrency))

    def _resolve_chain(self, preferred_provider: Optional[str] = None) -> List[BaseLLMProvider]:
        primary_name = (preferred_provider or self.config.ai_provider or "gemini").strip().lower()
        if primary_name not in ("gemini", "groq"):
            primary_name = "gemini"
        secondary_name = "groq" if primary_name == "gemini" else "gemini"

        if self._providers_override:
            primary = self._providers_override[primary_name]
            fallback = (
                self._providers_override.get(secondary_name)
                if self.config.enable_fallback
                else None
            )
        else:
            primary, fallback = ProviderFactory.get_primary_and_fallback(
                self.config, preferred_provider=primary_name
            )

        chain = [primary]
        if fallback is not None:
            chain.append(fallback)
        return chain

    def is_configured(self) -> bool:
        chain = self._resolve_chain()
        return any(p.is_configured() for p in chain)

    def active_model_label(self) -> str:
        chain = self._resolve_chain()
        p = chain[0]
        return f"{p.provider_name}:{p.model_name}"

    def _run_with_retries_on_provider(
        self,
        provider: BaseLLMProvider,
        *,
        agent_id: str,
        call_fn: Callable[[], LLMResponse],
        is_fallback: bool = False,
        fallback_from: Optional[str] = None,
        fallback_reason: Optional[str] = None,
    ) -> LLMResponse:
        if not provider.is_configured():
            err = LLMNotConfiguredError(
                f"Provider '{provider.provider_name}' is not configured (missing API key).",
                provider=provider.provider_name,
            )
            self.health.record_failure(
                provider=provider.provider_name,
                error_category=err.category,
                error_message=str(err),
            )
            raise err

        max_attempts = max(1, self.config.ai_max_retries + 1)
        last_exc: Optional[LLMError] = None

        for attempt in range(max_attempts):
            try:
                with self._semaphore:
                    resp = call_fn()
                resp.fallback_used = is_fallback
                resp.fallback_from = fallback_from
                resp.fallback_reason = fallback_reason
                self.health.record_success(
                    provider=resp.provider,
                    model=resp.model,
                    agent_id=agent_id,
                    latency_ms=resp.latency_ms,
                    prompt_tokens=resp.token_usage.prompt_tokens,
                    completion_tokens=resp.token_usage.completion_tokens,
                    total_tokens=resp.token_usage.total_tokens,
                    is_fallback=is_fallback,
                )
                logger.info(
                    "LLM call succeeded agent=%s provider=%s model=%s latency_ms=%.2f tokens=%d fallback=%s",
                    agent_id,
                    resp.provider,
                    resp.model,
                    resp.latency_ms,
                    resp.token_usage.total_tokens,
                    is_fallback,
                )
                return resp
            except LLMAuthenticationError as exc:
                # Never retry auth failures
                self.health.record_failure(
                    provider=provider.provider_name,
                    error_category=exc.category,
                    error_message=str(exc),
                )
                logger.error("LLM auth failure agent=%s provider=%s: %s", agent_id, provider.provider_name, exc)
                raise
            except LLMSchemaValidationError as exc:
                # Retry invalid JSON/schema output on the SAME provider only
                last_exc = exc
                self.health.record_failure(
                    provider=provider.provider_name,
                    error_category=exc.category,
                    error_message=str(exc),
                )
                if attempt + 1 < max_attempts:
                    self._sleep(min(0.25 * (2**attempt), 2.0))
                    continue
                raise
            except LLMError as exc:
                last_exc = exc
                self.health.record_failure(
                    provider=provider.provider_name,
                    error_category=exc.category,
                    error_message=str(exc),
                )
                if exc.retryable and attempt + 1 < max_attempts:
                    delay = min(0.5 * (2**attempt), 8.0)
                    logger.warning(
                        "Retrying %s (%s) in %.2fs (attempt %d/%d)",
                        provider.provider_name,
                        exc.category,
                        delay,
                        attempt + 1,
                        max_attempts,
                    )
                    self._sleep(delay)
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def invoke_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        agent_id: str = "agent",
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        preferred_provider: Optional[str] = None,
        tools: Optional[List[Any]] = None,
    ) -> LLMResponse:
        eff_temp = self.config.ai_temperature if temperature is None else temperature
        eff_tokens = self.config.ai_max_output_tokens if max_output_tokens is None else max_output_tokens
        chain = self._resolve_chain(preferred_provider)

        primary = chain[0]
        try:
            return self._run_with_retries_on_provider(
                primary,
                agent_id=agent_id,
                call_fn=lambda: primary.generate_text(
                    system_prompt,
                    user_prompt,
                    temperature=eff_temp,
                    max_output_tokens=eff_tokens,
                    timeout=self.config.ai_request_timeout,
                    tools=tools,
                ),
            )
        except LLMError as primary_err:
            if (
                len(chain) > 1
                and primary_err.fallback_eligible
                and self.config.enable_fallback
                and chain[1].is_configured()
            ):
                secondary = chain[1]
                logger.warning(
                    "Falling back from %s to %s for agent=%s due to %s",
                    primary.provider_name,
                    secondary.provider_name,
                    agent_id,
                    primary_err.category,
                )
                return self._run_with_retries_on_provider(
                    secondary,
                    agent_id=agent_id,
                    is_fallback=True,
                    fallback_from=primary.provider_name,
                    fallback_reason=f"{primary.provider_name} {primary_err.category}: {primary_err}",
                    call_fn=lambda: secondary.generate_text(
                        system_prompt,
                        user_prompt,
                        temperature=eff_temp,
                        max_output_tokens=eff_tokens,
                        timeout=self.config.ai_request_timeout,
                        tools=tools,
                    ),
                )
            raise

    def invoke_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Type[T],
        *,
        agent_id: str = "agent",
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        preferred_provider: Optional[str] = None,
    ) -> LLMResponse:
        eff_temp = self.config.ai_temperature if temperature is None else temperature
        eff_tokens = self.config.ai_max_output_tokens if max_output_tokens is None else max_output_tokens
        chain = self._resolve_chain(preferred_provider)

        primary = chain[0]
        try:
            return self._run_with_retries_on_provider(
                primary,
                agent_id=agent_id,
                call_fn=lambda: primary.generate_structured(
                    system_prompt,
                    user_prompt,
                    schema_model,
                    temperature=eff_temp,
                    max_output_tokens=eff_tokens,
                    timeout=self.config.ai_request_timeout,
                ),
            )
        except LLMError as primary_err:
            if (
                len(chain) > 1
                and primary_err.fallback_eligible
                and self.config.enable_fallback
                and chain[1].is_configured()
            ):
                secondary = chain[1]
                logger.warning(
                    "Falling back from %s to %s for agent=%s due to %s",
                    primary.provider_name,
                    secondary.provider_name,
                    agent_id,
                    primary_err.category,
                )
                return self._run_with_retries_on_provider(
                    secondary,
                    agent_id=agent_id,
                    is_fallback=True,
                    fallback_from=primary.provider_name,
                    fallback_reason=f"{primary.provider_name} {primary_err.category}: {primary_err}",
                    call_fn=lambda: secondary.generate_structured(
                        system_prompt,
                        user_prompt,
                        schema_model,
                        temperature=eff_temp,
                        max_output_tokens=eff_tokens,
                        timeout=self.config.ai_request_timeout,
                    ),
                )
            raise

    def test_provider_connection(self, provider_name: Optional[str] = None) -> LLMResponse:
        name = (provider_name or self.config.ai_provider or "gemini").strip().lower()
        provider = (
            self._providers_override[name]
            if self._providers_override and name in self._providers_override
            else ProviderFactory.create_provider(name, self.config)
        )
        return self._run_with_retries_on_provider(
            provider,
            agent_id="health_check",
            call_fn=lambda: provider.check_connection(timeout=15.0),
        )

    # Backward-compatible facade methods
    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        *,
        agent_id: str = "agent",
    ) -> str:
        return self.invoke_text(
            system_prompt, user_prompt, agent_id=agent_id, temperature=temperature
        ).text

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Optional[Type[T]] = None,
        temperature: float = 0.1,
        *,
        agent_id: str = "agent",
    ) -> Dict[str, Any]:
        if schema_model is None:
            raise ValueError("schema_model is required for structured JSON output.")
        resp = self.invoke_structured(
            system_prompt,
            user_prompt,
            schema_model,
            agent_id=agent_id,
            temperature=temperature,
        )
        assert resp.parsed_json is not None
        return resp.parsed_json
