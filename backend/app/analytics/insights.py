from __future__ import annotations

import statistics
from typing import Any, Dict, List

from app.models.schemas import AnalyticsSummary, QueryResultData


class DataAnalyticsEngine:
    """Computes strictly data-grounded statistics, comparisons, and anomalies from retrieved rows."""

    def analyze(self, result: QueryResultData) -> AnalyticsSummary:
        if not result.rows or not result.columns:
            return AnalyticsSummary(
                summary_points=["Query returned 0 matching records."],
                numeric_stats={},
                comparisons=[],
                anomalies=[],
            )

        numeric_cols: Dict[str, List[float]] = {}
        categorical_cols: Dict[str, List[str]] = {}
        null_warnings: List[str] = []

        for col in result.columns:
            raw_vals = [row.get(col) for row in result.rows]
            null_cnt = sum(1 for v in raw_vals if v is None)
            if null_cnt > 0:
                null_warnings.append(f"Column '{col}' contains {null_cnt} NULL value(s).")
            vals = [v for v in raw_vals if v is not None]
            if not vals:
                continue
            # Exclude boolean since bool is subclass of int in Python
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                numeric_cols[col] = [float(v) for v in vals]
            else:
                categorical_cols[col] = [str(v) for v in vals]

        numeric_stats: Dict[str, Dict[str, float]] = {}
        anomalies: List[str] = list(null_warnings)
        summary_points: List[str] = [f"Retrieved {result.row_count} record(s) across {len(result.columns)} column(s)."]

        # Duplicate row check
        seen_signatures = {tuple(sorted((k, str(v)) for k, v in r.items())) for r in result.rows}
        dup_count = result.row_count - len(seen_signatures)
        if dup_count > 0:
            anomalies.append(f"Detected {dup_count} exact duplicate row(s) in result set.")

        for col, nums in numeric_cols.items():
            mn = min(nums)
            mx = max(nums)
            mean_val = statistics.mean(nums)
            med_val = statistics.median(nums)
            total_val = sum(nums)
            stdev_val = statistics.stdev(nums) if len(nums) >= 2 else 0.0

            numeric_stats[col] = {
                "count": float(len(nums)),
                "sum": round(total_val, 4),
                "mean": round(mean_val, 4),
                "median": round(med_val, 4),
                "min": round(mn, 4),
                "max": round(mx, 4),
                "stdev": round(stdev_val, 4),
            }

            if len(nums) > 1:
                summary_points.append(
                    f"{col}: min {round(mn, 2)}, max {round(mx, 2)}, average {round(mean_val, 2)}, total {round(total_val, 2)}."
                )

            # Anomaly detection (> 2 sigma) for non-ID-like columns
            if len(nums) >= 5 and stdev_val > 0 and not col.lower().endswith("_id"):
                outliers = [v for v in nums if abs(v - mean_val) > 2.0 * stdev_val]
                if outliers:
                    anomalies.append(
                        f"Column '{col}' contains {len(outliers)} statistical outlier(s) (>2σ from mean {round(mean_val, 2)})."
                    )

        comparisons: List[Dict[str, Any]] = []
        # Rank & compare highest vs lowest across ALL non-ID numeric metrics (up to 4)
        metric_candidates = [
            c for c in numeric_cols.keys() if not c.lower().endswith("_id")
        ]
        if categorical_cols and metric_candidates and len(result.rows) >= 2:
            cat_col = next(iter(categorical_cols.keys()))
            for metric_col in metric_candidates[:4]:
                sortable = [
                    (str(r.get(cat_col)), float(r.get(metric_col)))
                    for r in result.rows
                    if r.get(cat_col) is not None and isinstance(r.get(metric_col), (int, float))
                ]
                if len(sortable) >= 2:
                    sortable.sort(key=lambda x: x[1], reverse=True)
                    top_label, top_val = sortable[0]
                    second_label, second_val = sortable[1]
                    bottom_label, bottom_val = sortable[-1]
                    diff_top2 = round(top_val - second_val, 4)
                    spread = round(top_val - bottom_val, 4)
                    pct_gap = (
                        round((diff_top2 / second_val) * 100.0, 2) if second_val != 0 else None
                    )
                    comparisons.append(
                        {
                            "dimension": cat_col,
                            "metric": metric_col,
                            "highest": {"label": top_label, "value": round(top_val, 4)},
                            "runner_up": {"label": second_label, "value": round(second_val, 4)},
                            "lowest": {"label": bottom_label, "value": round(bottom_val, 4)},
                            "spread": spread,
                            "top_two_diff": diff_top2,
                            "top_two_pct_diff": pct_gap,
                        }
                    )
                    summary_points.append(
                        f"Highest {metric_col} by {cat_col}: {top_label} ({round(top_val, 2)}), followed by {second_label} ({round(second_val, 2)}); lowest: {bottom_label} ({round(bottom_val, 2)}), spread: {round(spread, 2)}."
                    )

        return AnalyticsSummary(
            summary_points=summary_points,
            numeric_stats=numeric_stats,
            comparisons=comparisons,
            anomalies=anomalies,
        )
