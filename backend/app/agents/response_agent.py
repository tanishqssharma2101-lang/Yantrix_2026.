from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.agents.base import call_structured_with_telemetry
from app.models.schemas import (
    AnalyticsSummary,
    ChartSeriesItem,
    ChartSpec,
    QueryPlan,
    QueryResultData,
    VerificationReport,
)
from app.services.llm_service import LLMClientProtocol

CHART_COLORS = [
    "#38bdf8",  # sky-400
    "#818cf8",  # indigo-400
    "#34d399",  # emerald-400
    "#fbbf24",  # amber-400
    "#f472b6",  # pink-400
    "#a78bfa",  # violet-400
]


class KeyMetricItem(BaseModel):
    label: str
    value: str
    detail: str = ""


class ResponseNarrativeOutput(BaseModel):
    answer: str = Field(description="Direct, accurate markdown answer grounded strictly in the retrieved rows and analytics.")
    key_metrics: List[KeyMetricItem] = Field(default_factory=list, description="Up to 4 high-signal KPI stats derived strictly from returned rows.")
    key_findings: List[str] = Field(default_factory=list)
    analysis: str = Field(default="", description="Detailed comparative/pattern analysis for analytical or comparative queries; concise or empty for simple lookups.")
    data_summary: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    chart_type: str = Field(default="bar", description="One of: bar, line, pie, donut, scatter, area, none")
    chart_title: str = ""
    chart_subtitle: str = ""
    x_key: Optional[str] = None
    y_keys: List[str] = Field(default_factory=list)
    x_label: str = ""
    y_label: str = ""
    follow_up_suggestions: List[str] = Field(default_factory=list)


def _humanize_col(col: str) -> str:
    return col.replace("_", " ").title()


def build_chart_from_result(
    *,
    result: Optional[QueryResultData],
    chart_type: str,
    title: str,
    subtitle: str,
    requested_x: Optional[str],
    requested_y: List[str],
    x_label: str = "",
    y_label: str = "",
) -> ChartSpec:
    if not result or not result.rows or chart_type == "none":
        return ChartSpec(chart_type="none")

    columns = result.columns
    rows = result.rows
    if len(columns) < 2 or len(rows) < 2:
        if len(rows) == 1 and len(columns) >= 2:
            numeric_cols = [
                c
                for c in columns
                if isinstance(rows[0].get(c), (int, float)) and not isinstance(rows[0].get(c), bool)
            ]
            if len(numeric_cols) >= 2:
                reshaped = [{"metric": _humanize_col(c), "value": rows[0][c]} for c in numeric_cols]
                return ChartSpec(
                    chart_type="bar",
                    title=title or "Metric Comparison",
                    subtitle=subtitle,
                    x_key="metric",
                    x_label=x_label or "Metric",
                    y_label=y_label or "Value",
                    y_keys=[ChartSeriesItem(key="value", label="Value", color=CHART_COLORS[0])],
                    data=reshaped,
                )
        return ChartSpec(chart_type="none")

    numeric_cols = [
        c
        for c in columns
        if all(
            rows[i].get(c) is None
            or (isinstance(rows[i].get(c), (int, float)) and not isinstance(rows[i].get(c), bool))
            for i in range(len(rows))
        )
        and any(rows[i].get(c) is not None for i in range(len(rows)))
        and not c.lower().endswith("_id")
    ]
    non_numeric_cols = [c for c in columns if c not in numeric_cols]

    valid_type = (
        chart_type
        if chart_type in ("bar", "line", "pie", "donut", "scatter", "area")
        else "bar"
    )

    if valid_type == "scatter":
        if len(numeric_cols) < 2:
            valid_type = "bar"
        else:
            x_key = requested_x if requested_x in numeric_cols else numeric_cols[0]
            y_cols = [c for c in requested_y if c in numeric_cols and c != x_key]
            if not y_cols:
                y_cols = [c for c in numeric_cols if c != x_key][:2]
            if not y_cols:
                return ChartSpec(chart_type="none")
            series = [
                ChartSeriesItem(
                    key=col,
                    label=_humanize_col(col),
                    color=CHART_COLORS[idx % len(CHART_COLORS)],
                )
                for idx, col in enumerate(y_cols)
            ]
            chart_rows = rows[:60]
            return ChartSpec(
                chart_type="scatter",
                title=title or f"{_humanize_col(y_cols[0])} vs {_humanize_col(x_key)}",
                subtitle=subtitle or f"Showing {len(chart_rows)} data point(s) from database execution",
                x_key=x_key,
                x_label=x_label or _humanize_col(x_key),
                y_label=y_label or _humanize_col(y_cols[0]),
                y_keys=series,
                data=chart_rows,
            )

    x_key = requested_x if requested_x in columns else (non_numeric_cols[0] if non_numeric_cols else columns[0])
    y_cols = [c for c in requested_y if c in numeric_cols and c != x_key]
    if not y_cols:
        y_cols = [c for c in numeric_cols if c != x_key][:4]

    if not y_cols:
        return ChartSpec(chart_type="none")

    if valid_type in ("pie", "donut") and len(rows) > 9:
        valid_type = "bar"

    series = [
        ChartSeriesItem(
            key=col,
            label=_humanize_col(col),
            color=CHART_COLORS[idx % len(CHART_COLORS)],
        )
        for idx, col in enumerate(y_cols)
    ]

    chart_rows = rows[:30]
    default_y_label = _humanize_col(y_cols[0]) if len(y_cols) == 1 else "Value"
    return ChartSpec(
        chart_type=valid_type,  # type: ignore[arg-type]
        title=title or "Query Result Visualization",
        subtitle=subtitle or f"Showing {len(chart_rows)} record(s) from database execution",
        x_key=x_key,
        x_label=x_label or _humanize_col(x_key),
        y_label=y_label or default_y_label,
        y_keys=series,
        data=chart_rows,
    )


class ResponseVisualizationAgent:
    """Agent 9: Generates grounded explanations, charts, and follow-up suggestions."""

    agent_id = "response_visualization"

    def __init__(self, llm: LLMClientProtocol) -> None:
        self.llm = llm

    def run(
        self,
        *,
        question: str,
        resolved_question: Optional[str] = None,
        complexity: str = "simple",
        status: str,
        query_plan: Optional[QueryPlan] = None,
        sql: Optional[str] = None,
        result: Optional[QueryResultData] = None,
        analytics: Optional[AnalyticsSummary] = None,
        verification: Optional[VerificationReport] = None,
        schema_context: str = "",
        error_message: Optional[str] = None,
        clarification_text: Optional[str] = None,
        user_role: str = "admin",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        is_faculty = (user_role or "admin").lower() == "faculty"

        if status == "clarification_needed":
            suggestions = [
                "Show all tables and record counts",
                "Compare average internal, exam, and assignment marks across departments",
            ]
            if not is_faculty:
                suggestions.append("Show total fee collections by department")
            return {
                "answer": clarification_text or "Could you please clarify your question?",
                "key_metrics": [],
                "key_findings": [],
                "analysis": "",
                "data_summary": [],
                "limitations": [],
                "chart": ChartSpec(chart_type="none"),
                "follow_up_suggestions": suggestions,
                "duration_ms": (time.perf_counter() - t0) * 1000,
            }

        if status == "insufficient_data":
            reason = (
                query_plan.unanswerable_reason
                if query_plan and query_plan.unanswerable_reason
                else "No matching tables or columns exist for that request."
            )
            domains = (
                "students, courses, enrollments, assessments (internal marks, exam marks, assignment scores), and attendance."
                if is_faculty
                else "students, courses, enrollments, assessments (internal marks, exam marks, assignment scores), attendance, and fee payments."
            )
            return {
                "answer": (
                    "**The requested information is not available in the current university database.**\n\n"
                    f"{reason}\n\n"
                    f"Available domains in the live schema include {domains}"
                ),
                "key_metrics": [],
                "key_findings": [],
                "analysis": "",
                "data_summary": [],
                "limitations": [reason],
                "chart": ChartSpec(chart_type="none"),
                "follow_up_suggestions": [
                    "Show all tables and record counts",
                    "Compare average assessment scores by department",
                    "Analyse attendance across courses",
                ],
                "duration_ms": (time.perf_counter() - t0) * 1000,
            }

        if status == "failed" or result is None:
            return {
                "answer": (
                    f"**Unable to Complete Query**\n\n{error_message or 'Query execution failed after validation/repair attempts.'}"
                ),
                "key_metrics": [],
                "key_findings": [],
                "analysis": "",
                "data_summary": [],
                "limitations": [],
                "chart": ChartSpec(chart_type="none"),
                "follow_up_suggestions": [
                    "Show all tables and record counts",
                    "Compare student counts across departments",
                ],
                "duration_ms": (time.perf_counter() - t0) * 1000,
            }

        preferred_chart = query_plan.preferred_chart if query_plan else "bar"
        if preferred_chart == "table":
            preferred_chart = "none"

        effective_q = (resolved_question or question).strip() or question

        # Limit rows sent to external LLM to at most 25 rows
        sample_rows = result.rows[:25]
        system_prompt = (
            "You are the Response & Visualization Agent for UNIVEX AI.\n"
            "Synthesize an executive-grade, strictly database-grounded answer from the verified query results and statistical summary.\n\n"
            "Rules:\n"
            "1. DIRECT ANSWER ('answer'): Open immediately with a direct, accurate answer to the user's question in crisp Markdown.\n"
            "   - If QUESTION COMPLEXITY is 'simple' (e.g. a single count or simple list), keep 'answer' concise and direct without bloat, and leave 'analysis' empty or a single sentence.\n"
            "   - If QUESTION COMPLEXITY is 'comparative' or 'analytical', provide clear comparative takeaways in 'answer' and a thoughtful, purely data-backed comparative breakdown in 'analysis' (highlighting highest vs lowest, meaningful gaps, and multi-metric differences without ever fabricating external causes).\n"
            "2. KEY STATISTICS ('key_metrics'): Provide 2 to 4 concise KPI metric objects {label, value, detail} directly taken from the rows/stats (empty if 0 rows).\n"
            "3. KEY FINDINGS ('key_findings'): Concise bullet findings citing exact values from the rows.\n"
            "4. LIMITATIONS ('limitations'): Note truncation, 0 rows, NULL values, or verification caveats if any exist; otherwise empty.\n"
            "5. VISUALIZATION: Choose best chart_type ('bar', 'line', 'pie', 'donut', 'scatter', 'area', or 'none'), clear chart_title, chart_subtitle, exact x_key and y_keys from RETURNED COLUMNS, and readable x_label / y_label.\n"
            "6. FOLLOW-UPS: Provide 3 contextual follow-up questions building naturally on these exact findings.\n"
            "NEVER invent numbers, names, causes, currency symbols (do NOT assume '$' unless currency is explicitly in the data), or records absent from ROWS and ANALYTICS SUMMARY."
        )
        user_prompt = (
            f"USER QUESTION: {question}\n"
            f"RESOLVED QUESTION: {effective_q}\n"
            f"QUESTION COMPLEXITY: {complexity}\n"
            f"PREFERRED CHART HINT: {preferred_chart}\n"
            f"EXECUTED SQL:\n{sql or '(none)'}\n\n"
            f"RETURNED COLUMNS: {result.columns}\n"
            f"TOTAL ROWS RETURNED: {result.row_count} (truncated={result.truncated})\n"
            f"ROWS (up to 25):\n{json.dumps(sample_rows, default=str)}\n\n"
            f"ANALYTICS SUMMARY:\n{analytics.model_dump_json() if analytics else '{}'}\n\n"
            f"VERIFICATION REPORT:\n{verification.model_dump_json() if verification else '{}'}"
        )

        narrative_dict, llm_meta = call_structured_with_telemetry(
            self.llm,
            agent_id=self.agent_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_model=ResponseNarrativeOutput,
            temperature=0.1,
        )
        narrative = ResponseNarrativeOutput.model_validate(narrative_dict)

        chart = build_chart_from_result(
            result=result,
            chart_type=narrative.chart_type,
            title=narrative.chart_title,
            subtitle=narrative.chart_subtitle,
            requested_x=narrative.x_key,
            requested_y=narrative.y_keys,
            x_label=narrative.x_label,
            y_label=narrative.y_label,
        )

        return {
            "answer": narrative.answer,
            "key_metrics": [m.model_dump() for m in narrative.key_metrics[:4]],
            "key_findings": narrative.key_findings,
            "analysis": narrative.analysis.strip(),
            "data_summary": narrative.data_summary,
            "limitations": narrative.limitations,
            "chart": chart,
            "follow_up_suggestions": narrative.follow_up_suggestions[:4],
            "llm_meta": llm_meta,
            "duration_ms": (time.perf_counter() - t0) * 1000,
        }
