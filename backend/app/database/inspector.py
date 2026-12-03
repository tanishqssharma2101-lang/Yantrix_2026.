from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.database.connection import DatabaseUnavailableError, ReadOnlyDatabaseConnection
from app.models.schemas import (
    ColumnInfo,
    DatabaseSchemaResponse,
    DatabaseStatusResponse,
    ForeignKeyInfo,
    RelationshipEdge,
    TableMetadata,
    utc_now_iso,
)


def _quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


class DatabaseInspector:
    """Dynamically discovers SQLite tables, columns, keys, relationships, and sample distributions."""

    def __init__(self, connection: ReadOnlyDatabaseConnection) -> None:
        self.connection = connection

    def get_status(self) -> DatabaseStatusResponse:
        db_name = Path(self.connection.db_path).name
        exists = self.connection.file_exists()
        size = self.connection.file_size_bytes()

        if not exists:
            return DatabaseStatusResponse(
                connected=False,
                read_only=True,
                database_name=db_name,
                database_path=self.connection.db_path,
                file_exists=False,
                file_size_bytes=None,
                integrity_ok=None,
                total_tables=0,
                total_records=0,
                error=f"Database file not found at {self.connection.db_path}",
            )

        try:
            with self.connection.connect(allow_introspection_pragmas=True) as conn:
                cur = conn.cursor()
                integrity = cur.execute("PRAGMA integrity_check").fetchone()
                integrity_ok = bool(integrity and str(integrity[0]).lower() == "ok")
                table_rows = cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
                total_records = 0
                for row in table_rows:
                    tname = row["name"]
                    cnt = cur.execute(f"SELECT COUNT(*) AS c FROM {_quote_ident(tname)}").fetchone()
                    total_records += int(cnt["c"]) if cnt else 0

            return DatabaseStatusResponse(
                connected=True,
                read_only=True,
                database_name=db_name,
                database_path=self.connection.db_path,
                file_exists=True,
                file_size_bytes=size,
                integrity_ok=integrity_ok,
                total_tables=len(table_rows),
                total_records=total_records,
            )
        except Exception as exc:
            return DatabaseStatusResponse(
                connected=False,
                read_only=True,
                database_name=db_name,
                database_path=self.connection.db_path,
                file_exists=exists,
                file_size_bytes=size,
                integrity_ok=False,
                error=str(exc),
            )

    def inspect_schema(self) -> DatabaseSchemaResponse:
        db_name = Path(self.connection.db_path).name
        if not self.connection.file_exists():
            raise DatabaseUnavailableError(
                f"Database file not found at {self.connection.db_path}"
            )

        tables: List[TableMetadata] = []
        relationships: List[RelationshipEdge] = []
        total_records = 0

        with self.connection.connect(allow_introspection_pragmas=True) as conn:
            cur = conn.cursor()
            table_rows = cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()

            for trow in table_rows:
                table_name = str(trow["name"])
                qt = _quote_ident(table_name)

                row_count_res = cur.execute(f"SELECT COUNT(*) AS c FROM {qt}").fetchone()
                row_count = int(row_count_res["c"]) if row_count_res else 0
                total_records += row_count

                pragma_cols = cur.execute(f"PRAGMA table_info({qt})").fetchall()
                pragma_fks = cur.execute(f"PRAGMA foreign_key_list({qt})").fetchall()
                fk_cols = {str(fk["from"]).lower() for fk in pragma_fks}

                primary_keys: List[str] = []
                columns: List[ColumnInfo] = []

                for col in pragma_cols:
                    col_name = str(col["name"])
                    data_type = str(col["type"] or "TEXT").upper()
                    is_pk = bool(col["pk"])
                    nullable = not bool(col["notnull"]) and not is_pk
                    if is_pk:
                        primary_keys.append(col_name)

                    qc = _quote_ident(col_name)
                    distinct_res = cur.execute(
                        f"SELECT COUNT(DISTINCT {qc}) AS d, (COUNT(*) - COUNT({qc})) AS nulls FROM {qt}"
                    ).fetchone()
                    distinct_count = int(distinct_res["d"]) if distinct_res else 0
                    null_count = int(distinct_res["nulls"]) if distinct_res else 0
                    null_pct = round((null_count / row_count) * 100.0, 2) if row_count > 0 else 0.0

                    sample_values: List[Any] = []
                    if distinct_count <= 20:
                        s_rows = cur.execute(
                            f"SELECT DISTINCT {qc} AS v FROM {qt} WHERE {qc} IS NOT NULL ORDER BY {qc} LIMIT 12"
                        ).fetchall()
                        sample_values = [r["v"] for r in s_rows]
                    else:
                        s_rows = cur.execute(
                            f"SELECT {qc} AS v FROM {qt} WHERE {qc} IS NOT NULL LIMIT 5"
                        ).fetchall()
                        sample_values = [r["v"] for r in s_rows]

                    numeric_summary = None
                    date_summary: Optional[Dict[str, Optional[str]]] = None
                    is_numeric_type = any(
                        tok in data_type for tok in ("INT", "REAL", "NUM", "DEC", "FLOAT", "DOUBLE")
                    )
                    if is_numeric_type:
                        n_row = cur.execute(
                            f"SELECT MIN({qc}) AS mn, MAX({qc}) AS mx, AVG({qc}) AS av FROM {qt}"
                        ).fetchone()
                        if n_row and n_row["mn"] is not None:
                            numeric_summary = {
                                "min": round(float(n_row["mn"]), 4),
                                "max": round(float(n_row["mx"]), 4),
                                "avg": round(float(n_row["av"]), 4),
                            }

                    col_lower = col_name.lower()
                    is_iso_date_sample = bool(
                        sample_values
                        and all(
                            isinstance(sv, str) and re.match(r"^\d{4}-\d{2}-\d{2}", sv)
                            for sv in sample_values[:3]
                        )
                    )
                    is_date_col = (
                        any(tok in data_type for tok in ("DATE", "TIME"))
                        or "date" in col_lower
                        or is_iso_date_sample
                    )
                    if is_date_col:
                        d_row = cur.execute(
                            f"SELECT MIN({qc}) AS mn, MAX({qc}) AS mx FROM {qt} WHERE {qc} IS NOT NULL"
                        ).fetchone()
                        if d_row and d_row["mn"] is not None:
                            date_summary = {"min": str(d_row["mn"]), "max": str(d_row["mx"])}

                    if is_pk or col_lower in fk_cols or col_lower.endswith("_id"):
                        semantic_kind = "identifier"
                    elif is_date_col:
                        semantic_kind = "date"
                    elif is_numeric_type and ("year" in col_lower or "semester" in col_lower):
                        semantic_kind = "temporal_or_ordinal"
                    elif is_numeric_type:
                        semantic_kind = "numeric"
                    elif "email" in col_lower:
                        semantic_kind = "contact"
                    elif distinct_count <= 30:
                        semantic_kind = "categorical"
                    else:
                        semantic_kind = "text"

                    columns.append(
                        ColumnInfo(
                            name=col_name,
                            data_type=data_type,
                            nullable=nullable,
                            primary_key=is_pk,
                            default_value=col["dflt_value"],
                            sample_values=sample_values,
                            distinct_count=distinct_count,
                            null_count=null_count,
                            null_percentage=null_pct,
                            semantic_kind=semantic_kind,
                            numeric_summary=numeric_summary,
                            date_summary=date_summary,
                        )
                    )

                foreign_keys: List[ForeignKeyInfo] = []
                for fk in pragma_fks:
                    fk_info = ForeignKeyInfo(
                        column=str(fk["from"]),
                        references_table=str(fk["table"]),
                        references_column=str(fk["to"]),
                        on_update=str(fk["on_update"]),
                        on_delete=str(fk["on_delete"]),
                    )
                    foreign_keys.append(fk_info)
                    relationships.append(
                        RelationshipEdge(
                            from_table=table_name,
                            from_column=fk_info.column,
                            to_table=fk_info.references_table,
                            to_column=fk_info.references_column,
                            relationship_type="many_to_one",
                        )
                    )

                tables.append(
                    TableMetadata(
                        name=table_name,
                        row_count=row_count,
                        primary_keys=primary_keys,
                        columns=columns,
                        foreign_keys=foreign_keys,
                    )
                )

        return DatabaseSchemaResponse(
            database_name=db_name,
            database_path=self.connection.db_path,
            connected=True,
            read_only=True,
            total_tables=len(tables),
            total_records=total_records,
            tables=tables,
            relationships=relationships,
            discovered_at=utc_now_iso(),
        )
