from __future__ import annotations

import time
from typing import Any, Dict

from app.database.schema_manager import SchemaManager


class SchemaIntelligenceAgent:
    """Agent 2: Dynamically discovers SQLite tables, columns, PKs, FKs, and relationships."""

    agent_id = "schema_intelligence"

    def __init__(self, schema_manager: SchemaManager) -> None:
        self.schema_manager = schema_manager

    def run(self, force_refresh: bool = False, user_role: str = "admin") -> Dict[str, Any]:
        t0 = time.perf_counter()
        schema = self.schema_manager.get_schema(force_refresh=force_refresh)
        prompt_schema = schema
        if (user_role or "admin").lower() == "faculty":
            visible_tables = [t for t in schema.tables if t.name.lower() != "fee_payments"]
            visible_rels = [
                r
                for r in schema.relationships
                if r.from_table.lower() != "fee_payments" and r.to_table.lower() != "fee_payments"
            ]
            prompt_schema = schema.model_copy(
                update={
                    "tables": visible_tables,
                    "relationships": visible_rels,
                    "total_tables": len(visible_tables),
                    "total_records": sum(t.row_count for t in visible_tables),
                }
            )
        context = self.schema_manager.get_prompt_context(prompt_schema)
        duration = (time.perf_counter() - t0) * 1000
        return {
            "schema": schema,
            "visible_table_count": prompt_schema.total_tables,
            "visible_relationship_count": len(prompt_schema.relationships),
            "schema_context": context,
            "duration_ms": duration,
        }
