from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.core.config import AppConfig
from app.models.schemas import AIProviderHealthItem, AIUsageSummary, utc_now_iso


def mask_secret(secret: Optional[str]) -> Optional[str]:
    if not secret or not secret.strip():
        return None
    s = secret.strip()
    if len(s) <= 8:
        return "••••••••"
    return f"{s[:4]}••••••••{s[-4:]}"


class AIHealthMonitor:
    """Thread-safe tracker for AI provider health, latency, token usage, fallback events, and safe errors."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._providers: Dict[str, Dict[str, Any]] = {
            "gemini": self._empty_provider_stats(),
            "groq": self._empty_provider_stats(),
        }
        self._agent_usage: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _empty_provider_stats() -> Dict[str, Any]:
        return {
            "status": "unknown",
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "fallback_invocations": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_latency_ms": 0.0,
            "last_latency_ms": None,
            "last_success_at": None,
            "last_error": None,
            "last_error_at": None,
        }

    def record_success(
        self,
        *,
        provider: str,
        model: str,
        agent_id: str,
        latency_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        is_fallback: bool = False,
    ) -> None:
        with self._lock:
            p = self._providers.setdefault(provider, self._empty_provider_stats())
            p["status"] = "healthy"
            p["total_requests"] += 1
            p["successful_requests"] += 1
            if is_fallback:
                p["fallback_invocations"] += 1
            p["prompt_tokens"] += int(prompt_tokens or 0)
            p["completion_tokens"] += int(completion_tokens or 0)
            p["total_tokens"] += int(total_tokens or (prompt_tokens + completion_tokens))
            p["total_latency_ms"] += float(latency_ms)
            p["last_latency_ms"] = round(float(latency_ms), 2)
            p["last_success_at"] = utc_now_iso()
            p["last_error"] = None

            ag = self._agent_usage.setdefault(
                agent_id,
                {
                    "agent_id": agent_id,
                    "requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "total_latency_ms": 0.0,
                    "last_provider": provider,
                    "last_model": model,
                },
            )
            ag["requests"] += 1
            ag["prompt_tokens"] += int(prompt_tokens or 0)
            ag["completion_tokens"] += int(completion_tokens or 0)
            ag["total_tokens"] += int(total_tokens or (prompt_tokens + completion_tokens))
            ag["total_latency_ms"] += float(latency_ms)
            ag["last_provider"] = provider
            ag["last_model"] = model

    def record_failure(
        self,
        *,
        provider: str,
        error_category: str,
        error_message: str,
        latency_ms: Optional[float] = None,
    ) -> None:
        with self._lock:
            p = self._providers.setdefault(provider, self._empty_provider_stats())
            p["total_requests"] += 1
            p["failed_requests"] += 1
            if error_category == "auth_error":
                p["status"] = "auth_error"
            elif error_category == "rate_limit":
                p["status"] = "rate_limited"
            elif error_category == "not_configured":
                p["status"] = "unconfigured"
            else:
                p["status"] = "degraded"
            if latency_ms is not None:
                p["last_latency_ms"] = round(float(latency_ms), 2)
            p["last_error"] = error_message[:300]
            p["last_error_at"] = utc_now_iso()

    def reset_provider_status(self, provider: str, *, configured: bool) -> None:
        with self._lock:
            p = self._providers.setdefault(provider, self._empty_provider_stats())
            p["status"] = "configured" if configured else "unconfigured"
            p["last_error"] = None
            p["last_error_at"] = None

    def get_providers_snapshot(self, config: AppConfig) -> List[AIProviderHealthItem]:
        with self._lock:
            items: List[AIProviderHealthItem] = []
            for pname, key, model in [
                ("gemini", config.gemini_api_key, config.gemini_model),
                ("groq", config.groq_api_key, config.groq_model),
            ]:
                configured = bool(key and key.strip())
                stats = self._providers.get(pname, self._empty_provider_stats())
                succ = stats["successful_requests"]
                avg_lat = round(stats["total_latency_ms"] / succ, 2) if succ > 0 else None
                status = stats["status"]
                if not configured:
                    status = "unconfigured"
                elif status in ("unknown", "unconfigured"):
                    status = "configured"

                items.append(
                    AIProviderHealthItem(
                        provider=pname,
                        role="primary" if config.ai_provider == pname else "secondary",
                        configured=configured,
                        available=configured and status not in ("auth_error", "unconfigured"),
                        model=model,
                        status=status,
                        masked_key=mask_secret(key),
                        last_success_at=stats["last_success_at"],
                        last_latency_ms=stats["last_latency_ms"],
                        avg_latency_ms=avg_lat,
                        last_error=stats["last_error"] if configured else None,
                        total_requests=stats["total_requests"],
                        successful_requests=succ,
                        failed_requests=stats["failed_requests"],
                        fallback_invocations=stats["fallback_invocations"],
                        total_tokens=stats["total_tokens"],
                    )
                )
            return items

    def get_usage_summary(self, config: AppConfig) -> AIUsageSummary:
        with self._lock:
            by_provider: Dict[str, Dict[str, Any]] = {}
            total_reqs = 0
            total_tokens = 0
            total_prompt = 0
            total_completion = 0
            total_fallbacks = 0

            for pname, stats in self._providers.items():
                succ = stats["successful_requests"]
                avg_lat = round(stats["total_latency_ms"] / succ, 2) if succ > 0 else 0.0
                by_provider[pname] = {
                    "model": config.gemini_model if pname == "gemini" else config.groq_model,
                    "total_requests": stats["total_requests"],
                    "successful_requests": succ,
                    "failed_requests": stats["failed_requests"],
                    "fallback_invocations": stats["fallback_invocations"],
                    "prompt_tokens": stats["prompt_tokens"],
                    "completion_tokens": stats["completion_tokens"],
                    "total_tokens": stats["total_tokens"],
                    "avg_latency_ms": avg_lat,
                    "last_latency_ms": stats["last_latency_ms"],
                }
                total_reqs += stats["total_requests"]
                total_tokens += stats["total_tokens"]
                total_prompt += stats["prompt_tokens"]
                total_completion += stats["completion_tokens"]
                total_fallbacks += stats["fallback_invocations"]

            by_agent = {
                aid: {
                    **vals,
                    "avg_latency_ms": round(vals["total_latency_ms"] / vals["requests"], 2)
                    if vals["requests"] > 0
                    else 0.0,
                }
                for aid, vals in self._agent_usage.items()
            }

            return AIUsageSummary(
                primary_provider=config.ai_provider,
                fallback_enabled=config.enable_fallback,
                total_requests=total_reqs,
                total_prompt_tokens=total_prompt,
                total_completion_tokens=total_completion,
                total_tokens=total_tokens,
                total_fallbacks=total_fallbacks,
                by_provider=by_provider,
                by_agent=by_agent,
            )
