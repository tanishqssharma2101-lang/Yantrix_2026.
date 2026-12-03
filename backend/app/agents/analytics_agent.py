from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.agents.base import call_structured_with_telemetry
from app.analytics.insights import DataAnalyticsEngine
from app.models.schemas import QueryResultData
from app.services.llm_service import LLMClientProtocol


class LLMAnalyticsInsights(BaseModel):
    insights: List[str] = Field(default_factory=list)


class AnalyticsInsightAgent:
    """Agent 7: Deterministic statistical analysis + optional LLM interpretation over verified rows."""

    agent_id = "analytics_insight"

    def __init__(
        self, engine: DataAnalyticsEngine, llm: Optional[LLMClientProtocol] = None
    ) -> None:
        self.engine = engine
        self.llm = llm

    def run(self, *, result: QueryResultData, question: str = "") -> Dict[str, Any]:
        t0 = time.perf_counter()
        summary = self.engine.analyze(result)
        llm_meta = None

        if self.llm is not None and self.llm.is_configured() and result.row_count > 0:
            try:
                system_prompt = (
                    "You are the Analytics & Insight Agent of UNIVEX AI.\n"
                    "Given the computed statistical summary and a sample of retrieved database rows,\n"
                    "provide 2 concise, data-grounded analytical observations (patterns, spreads, or comparisons).\n"
                    "NEVER invent numbers not present in the summary or rows. Return JSON: {\"insights\": [\"...\"]}."
                )
                user_prompt = (
                    f"QUESTION: {question}\n"
                    f"COMPUTED STATS: {summary.model_dump_json()}\n"
                    f"SAMPLE ROWS (up to 10): {json.dumps(result.rows[:10], default=str)}"
                )
                parsed, llm_meta = call_structured_with_telemetry(
                    self.llm,
                    agent_id=self.agent_id,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema_model=LLMAnalyticsInsights,
                    temperature=0.1,
                )
                extra = LLMAnalyticsInsights.model_validate(parsed)
                for pt in extra.insights[:2]:
                    if pt and pt not in summary.summary_points:
                        summary.summary_points.append(pt)
            except Exception:
                # Deterministic statistical engine still succeeds if optional LLM interpretation fails
                llm_meta = None

        duration = (time.perf_counter() - t0) * 1000
        return {
            "analytics": summary,
            "llm_meta": llm_meta,
            "duration_ms": duration,
        }
