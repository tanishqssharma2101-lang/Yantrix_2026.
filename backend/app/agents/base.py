from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def call_structured_with_telemetry(
    llm: Any,
    *,
    agent_id: str,
    system_prompt: str,
    user_prompt: str,
    schema_model: Type[T],
    temperature: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Invokes the configured LLM service and returns (parsed_dict, provider_telemetry)."""
    if hasattr(llm, "invoke_structured"):
        resp = llm.invoke_structured(
            system_prompt,
            user_prompt,
            schema_model,
            agent_id=agent_id,
            temperature=temperature,
        )
        meta = {
            "provider": resp.provider,
            "model": resp.model,
            "prompt_tokens": resp.token_usage.prompt_tokens,
            "completion_tokens": resp.token_usage.completion_tokens,
            "total_tokens": resp.token_usage.total_tokens,
            "latency_ms": resp.latency_ms,
            "fallback_used": resp.fallback_used,
            "fallback_from": resp.fallback_from,
            "fallback_reason": resp.fallback_reason,
        }
        assert resp.parsed_json is not None
        return resp.parsed_json, meta

    parsed = llm.generate_json(
        system_prompt,
        user_prompt,
        schema_model=schema_model,
        temperature=0.1 if temperature is None else temperature,
    )
    return parsed, {
        "provider": "custom",
        "model": "test-adapter",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "latency_ms": 0.0,
        "fallback_used": False,
        "fallback_from": None,
        "fallback_reason": None,
    }
