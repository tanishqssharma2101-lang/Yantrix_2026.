from __future__ import annotations

import threading
from typing import Dict, List, Optional, Set

from app.database.connection import ReadOnlyDatabaseConnection
from app.database.inspector import DatabaseInspector
from app.models.schemas import DatabaseSchemaResponse, DatabaseStatusResponse


class SchemaManager:
    """Thread-safe schema cache and LLM-ready metadata formatter."""

    def __init__(self, connection: ReadOnlyDatabaseConnection) -> None:
        self.connection = connection
        self.inspector = DatabaseInspector(connection)
        self._lock = threading.RLock()
        self._cached_schema: Optional[DatabaseSchemaResponse] = None

    def get_status(self) -> DatabaseStatusResponse:
        return self.inspector.get_status()

    def get_schema(self, *, force_refresh: bool = False) -> DatabaseSchemaResponse:
        with self._lock:
            if self._cached_schema is None or force_refresh:
                self._cached_schema = self.inspector.inspect_schema()
            return self._cached_schema

    def refresh(self) -> DatabaseSchemaResponse:
        return self.get_schema(force_refresh=True)

    def get_table_columns_map(self, schema: Optional[DatabaseSchemaResponse] = None) -> Dict[str, Set[str]]:
        s = schema or self.get_schema()
        return {t.name.lower(): {c.name.lower() for c in t.columns} for t in s.tables}

    def get_prompt_context(self, schema: Optional[DatabaseSchemaResponse] = None) -> str:
        s = schema or self.get_schema()
        table_rows_map = {t.name.lower(): t.row_count for t in s.tables}
        lines: List[str] = [
            f"Database: {s.database_name} (SQLite read-only, {s.total_tables} tables, {s.total_records} total rows)",
            "",
            "Tables & Columns:",
        ]
        for table in s.tables:
            lines.append(f"- {table.name} ({table.row_count} rows):")
            for col in table.columns:
                flags: List[str] = []
                if col.primary_key:
                    flags.append("PK")
                if not col.nullable and not col.primary_key:
                    flags.append("NOT NULL")
                if col.semantic_kind:
                    flags.append(col.semantic_kind)
                flag_str = f" [{', '.join(flags)}]" if flags else ""
                meta_parts: List[str] = []
                if col.distinct_count is not None:
                    meta_parts.append(f"distinct={col.distinct_count}")
                if col.null_count > 0:
                    meta_parts.append(f"nulls={col.null_count} ({col.null_percentage}%)")
                if col.sample_values and col.distinct_count is not None and col.distinct_count <= 20:
                    meta_parts.append(f"values={col.sample_values}")
                elif col.sample_values:
                    meta_parts.append(f"samples={col.sample_values[:3]}")
                if col.numeric_summary:
                    ns = col.numeric_summary
                    meta_parts.append(f"range=[{ns['min']}..{ns['max']}], avg={ns['avg']}")
                if col.date_summary:
                    ds = col.date_summary
                    meta_parts.append(f"date_range=[{ds['min']}..{ds['max']}]")
                meta_str = f" ({'; '.join(meta_parts)})" if meta_parts else ""
                lines.append(f"    • {col.name}: {col.data_type}{flag_str}{meta_str}")

        many_to_one_children: List[str] = []
        if s.relationships:
            lines.append("")
            lines.append("Foreign Key Relationships & Cardinality:")
            for rel in s.relationships:
                from_cnt = table_rows_map.get(rel.from_table.lower(), 0)
                to_cnt = table_rows_map.get(rel.to_table.lower(), 0)
                ratio = round(from_cnt / to_cnt, 1) if to_cnt > 0 else 1.0
                card = "1:1 / ~1 row per parent" if ratio <= 1.15 else f"1:N (~{ratio}x rows per {rel.to_table} row)"
                if ratio > 1.2 and rel.from_table not in many_to_one_children:
                    many_to_one_children.append(rel.from_table)
                lines.append(
                    f"  - {rel.from_table}.{rel.from_column} -> {rel.to_table}.{rel.to_column} [{card}]"
                )

        if len(many_to_one_children) >= 2:
            lines.append("")
            lines.append(
                "Join Fan-Out Prevention Rule: Tables "
                f"({', '.join(many_to_one_children)}) have multiple rows per parent record. "
                "NEVER join two 1:N child tables directly in one flat SELECT before aggregating; "
                "pre-aggregate each child table in a CTE (GROUP BY student_id or course_id) before joining, "
                "and use COUNT(DISTINCT student_id) when counting entities across child rows."
            )

        return "\n".join(lines)
