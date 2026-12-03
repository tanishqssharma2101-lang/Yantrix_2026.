from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

import groq
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from app.core.config import AppConfig

T = TypeVar("T", bound=BaseModel)


def _sanitize_provider_error(raw: Any) -> str:
    msg = str(raw or "")
    msg = re.sub(r"([?&](?:key|api_key|token)=)[^&\s'\"]+", r"\1[REDACTED]", msg, flags=re.IGNORECASE)
    msg = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1[REDACTED]", msg, flags=re.IGNORECASE)
    msg = re.sub(r"\b(?:AIza|gsk_|AQ\.)[A-Za-z0-9._\-]{8,}", "[REDACTED_KEY]", msg)
    return msg


# ---------------------------------------------------------------------------
# Normalized Error Taxonomy
# ---------------------------------------------------------------------------


class LLMError(RuntimeError):
    """Base exception for AI provider errors."""

    category: str = "provider_error"
    retryable: bool = False
    fallback_eligible: bool = False

    def __init__(self, message: str, *, provider: str = "unknown") -> None:
        super().__init__(message)
        self.provider = provider


class LLMNotConfiguredError(LLMError):
    category = "not_configured"
    retryable = False
    fallback_eligible = True


class LLMAuthenticationError(LLMError):
    category = "auth_error"
    retryable = False
    fallback_eligible = False


class LLMRateLimitError(LLMError):
    category = "rate_limit"
    retryable = True
    fallback_eligible = True


class LLMTimeoutError(LLMError):
    category = "timeout"
    retryable = True
    fallback_eligible = True


class LLMTransientError(LLMError):
    category = "transient_error"
    retryable = True
    fallback_eligible = True


class LLMModelNotFoundError(LLMError):
    category = "model_not_found"
    retryable = False
    fallback_eligible = True


class LLMSchemaValidationError(LLMError):
    category = "schema_validation_error"
    retryable = True
    fallback_eligible = False


# ---------------------------------------------------------------------------
# Normalized Provider Response Models
# ---------------------------------------------------------------------------


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    text: str = ""
    parsed_json: Optional[Dict[str, Any]] = None
    provider: str
    model: str
    latency_ms: float = 0.0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    fallback_used: bool = False
    fallback_from: Optional[str] = None
    fallback_reason: Optional[str] = None
    finish_reason: Optional[str] = None


def extract_json_object(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Invalid JSON object in model output: {text[:240]}")


# ---------------------------------------------------------------------------
# Abstract Provider Interface
# ---------------------------------------------------------------------------


class BaseLLMProvider(ABC):
    provider_name: str

    def __init__(self, *, api_key: Optional[str], model_name: str, default_timeout: float = 60.0) -> None:
        self.api_key = (api_key or "").strip() or None
        self.model_name = model_name.strip()
        self.default_timeout = default_timeout

    def is_configured(self) -> bool:
        return bool(self.api_key)

    @abstractmethod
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
        ...

    @abstractmethod
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Type[T],
        *,
        temperature: float = 0.1,
        max_output_tokens: int = 4096,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        ...

    def check_connection(self, timeout: float = 15.0) -> LLMResponse:
        """Executes a minimal health-check request to verify API credentials and model responsiveness."""
        return self.generate_text(
            "Reply with the single word OK.",
            "Health check ping. Reply OK.",
            temperature=0.0,
            max_output_tokens=16,
            timeout=timeout,
        )


# ---------------------------------------------------------------------------
# Google Gemini Provider (google-genai SDK)
# ---------------------------------------------------------------------------


class GeminiProvider(BaseLLMProvider):
    provider_name = "gemini"

    def _classify_exception(self, exc: Exception) -> LLMError:
        if isinstance(exc, LLMError):
            return exc
        msg = _sanitize_provider_error(exc)
        lower = msg.lower()
        code = getattr(exc, "code", None)

        if code in (401, 403) or any(
            tok in lower for tok in ("api key not valid", "api_key_invalid", "invalid api key", "permission_denied", "unauthorized", "unauthenticated")
        ):
            return LLMAuthenticationError(f"Gemini authentication failed: {msg}", provider="gemini")

        if code == 404 or "not_found" in lower:
            return LLMModelNotFoundError(f"Gemini model not found: {msg}", provider="gemini")

        if code == 429 or any(tok in lower for tok in ("429", "resource_exhausted", "rate limit", "quota")):
            return LLMRateLimitError(f"Gemini rate limit exceeded: {msg}", provider="gemini")

        if any(tok in lower for tok in ("timeout", "timed out", "deadline_exceeded")):
            return LLMTimeoutError(f"Gemini request timed out: {msg}", provider="gemini")

        if code in (500, 502, 503, 504) or isinstance(exc, genai_errors.ServerError) or any(
            tok in lower for tok in ("unavailable", "internal error", "connection", "503", "502", "500")
        ):
            return LLMTransientError(f"Gemini temporary service error: {msg}", provider="gemini")

        return LLMTransientError(f"Gemini API error: {msg}", provider="gemini")

    def _invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
        timeout: Optional[float],
        json_mode: bool,
        schema_model: Optional[Type[BaseModel]] = None,
        tools: Optional[List[Any]] = None,
    ) -> LLMResponse:
        if not self.is_configured():
            raise LLMNotConfiguredError(
                "Gemini API key is not configured.", provider="gemini"
            )

        t0 = time.perf_counter()
        eff_timeout_ms = int((timeout or self.default_timeout) * 1000)
        try:
            client = genai.Client(api_key=self.api_key)
            cfg_kwargs: Dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
                "http_options": genai_types.HttpOptions(timeout=eff_timeout_ms),
            }
            if json_mode:
                cfg_kwargs["response_mime_type"] = "application/json"
                if schema_model is not None:
                    cfg_kwargs["response_schema"] = schema_model
            if tools:
                cfg_kwargs["tools"] = tools

            response = client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=genai_types.GenerateContentConfig(**cfg_kwargs),
            )
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            text = getattr(response, "text", None) or ""
            if not text:
                raise LLMTransientError("Gemini returned an empty response.", provider="gemini")

            usage_meta = getattr(response, "usage_metadata", None)
            usage = TokenUsage(
                prompt_tokens=int(getattr(usage_meta, "prompt_token_count", 0) or 0),
                completion_tokens=int(getattr(usage_meta, "candidates_token_count", 0) or 0),
                total_tokens=int(getattr(usage_meta, "total_token_count", 0) or 0),
            )
            if usage.total_tokens == 0 and (usage.prompt_tokens or usage.completion_tokens):
                usage.total_tokens = usage.prompt_tokens + usage.completion_tokens

            return LLMResponse(
                text=text,
                provider="gemini",
                model=self.model_name,
                latency_ms=latency_ms,
                token_usage=usage,
            )
        except Exception as exc:
            raise self._classify_exception(exc) from exc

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
        return self._invoke(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
            json_mode=False,
            tools=tools,
        )

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Type[T],
        *,
        temperature: float = 0.1,
        max_output_tokens: int = 4096,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        schema_hint = (
            "\n\nReturn ONLY a valid JSON object matching this JSON Schema:\n"
            + json.dumps(schema_model.model_json_schema(), indent=2)
        )
        resp = self._invoke(
            system_prompt + schema_hint,
            user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
            json_mode=True,
            schema_model=schema_model,
        )
        try:
            data = extract_json_object(resp.text)
            validated = schema_model.model_validate(data)
            resp.parsed_json = validated.model_dump()
            return resp
        except Exception as exc:
            raise LLMSchemaValidationError(
                f"Gemini structured output validation failed: {exc}", provider="gemini"
            ) from exc


# ---------------------------------------------------------------------------
# Groq Provider (official groq SDK)
# ---------------------------------------------------------------------------


class GroqProvider(BaseLLMProvider):
    provider_name = "groq"

    def _classify_exception(self, exc: Exception) -> LLMError:
        if isinstance(exc, LLMError):
            return exc
        msg = _sanitize_provider_error(exc)
        if isinstance(exc, (groq.AuthenticationError, groq.PermissionDeniedError)):
            return LLMAuthenticationError(f"Groq authentication failed: {msg}", provider="groq")
        if isinstance(exc, groq.RateLimitError):
            return LLMRateLimitError(f"Groq rate limit exceeded: {msg}", provider="groq")
        if isinstance(exc, groq.APITimeoutError):
            return LLMTimeoutError(f"Groq request timed out: {msg}", provider="groq")
        if isinstance(exc, (groq.InternalServerError, groq.APIConnectionError, groq.APIStatusError)):
            status_code = getattr(exc, "status_code", None)
            if status_code in (401, 403):
                return LLMAuthenticationError(f"Groq authentication failed: {msg}", provider="groq")
            if status_code == 429:
                return LLMRateLimitError(f"Groq rate limit exceeded: {msg}", provider="groq")
            return LLMTransientError(f"Groq service error: {msg}", provider="groq")
        return LLMTransientError(f"Groq API error: {msg}", provider="groq")

    def _invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
        timeout: Optional[float],
        json_mode: bool,
        tools: Optional[List[Any]] = None,
    ) -> LLMResponse:
        if not self.is_configured():
            raise LLMNotConfiguredError(
                "Groq API key is not configured.", provider="groq"
            )

        t0 = time.perf_counter()
        eff_timeout = timeout or self.default_timeout
        try:
            client = groq.Groq(api_key=self.api_key, timeout=eff_timeout, max_retries=0)
            kwargs: Dict[str, Any] = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_output_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if tools:
                kwargs["tools"] = tools

            completion = client.chat.completions.create(**kwargs)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            choice = completion.choices[0]
            text = (choice.message.content or "") if choice and choice.message else ""
            if not text:
                raise LLMTransientError("Groq returned an empty response.", provider="groq")

            u = getattr(completion, "usage", None)
            usage = TokenUsage(
                prompt_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
                completion_tokens=int(getattr(u, "completion_tokens", 0) or 0),
                total_tokens=int(getattr(u, "total_tokens", 0) or 0),
            )
            return LLMResponse(
                text=text,
                provider="groq",
                model=self.model_name,
                latency_ms=latency_ms,
                token_usage=usage,
                finish_reason=getattr(choice, "finish_reason", None),
            )
        except Exception as exc:
            raise self._classify_exception(exc) from exc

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
        return self._invoke(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
            json_mode=False,
            tools=tools,
        )

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Type[T],
        *,
        temperature: float = 0.1,
        max_output_tokens: int = 4096,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        schema_hint = (
            "\n\nReturn ONLY a valid JSON object matching this JSON Schema:\n"
            + json.dumps(schema_model.model_json_schema(), indent=2)
        )
        resp = self._invoke(
            system_prompt + schema_hint,
            user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
            json_mode=True,
        )
        try:
            data = extract_json_object(resp.text)
            validated = schema_model.model_validate(data)
            resp.parsed_json = validated.model_dump()
            return resp
        except Exception as exc:
            raise LLMSchemaValidationError(
                f"Groq structured output validation failed: {exc}", provider="groq"
            ) from exc


# ---------------------------------------------------------------------------
# Provider Factory
# ---------------------------------------------------------------------------


class ProviderFactory:
    """Instantiates configured AI providers and resolves primary/fallback chains."""

    @staticmethod
    def create_provider(provider_name: str, config: AppConfig) -> BaseLLMProvider:
        name = (provider_name or "gemini").strip().lower()
        if name == "gemini":
            return GeminiProvider(
                api_key=config.gemini_api_key,
                model_name=config.gemini_model,
                default_timeout=config.ai_request_timeout,
            )
        if name == "groq":
            return GroqProvider(
                api_key=config.groq_api_key,
                model_name=config.groq_model,
                default_timeout=config.ai_request_timeout,
            )
        raise ValueError(f"Unsupported AI provider: '{provider_name}'. Supported: gemini, groq.")

    @classmethod
    def create_all(cls, config: AppConfig) -> Dict[str, BaseLLMProvider]:
        return {
            "gemini": cls.create_provider("gemini", config),
            "groq": cls.create_provider("groq", config),
        }

    @classmethod
    def get_primary_and_fallback(
        cls,
        config: AppConfig,
        *,
        preferred_provider: Optional[str] = None,
    ) -> Tuple[BaseLLMProvider, Optional[BaseLLMProvider]]:
        primary_name = (preferred_provider or config.ai_provider or "gemini").strip().lower()
        if primary_name not in ("gemini", "groq"):
            primary_name = "gemini"
        secondary_name = "groq" if primary_name == "gemini" else "gemini"

        primary = cls.create_provider(primary_name, config)
        fallback = cls.create_provider(secondary_name, config) if config.enable_fallback else None
        return primary, fallback
