from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

import sqlglot
from sqlglot import exp

from app.models.schemas import DatabaseSchemaResponse, SQLValidationResult

FORBIDDEN_KEYWORDS_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|ANALYZE)\b",
    re.IGNORECASE,
)

FORBIDDEN_NODE_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Pragma,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Merge,
)


class SQLValidator:
    """Validates SQL using SQLGlot AST inspection and live schema metadata."""

    def __init__(self, max_rows: int = 500) -> None:
        self.max_rows = max_rows

    def validate(
        self,
        sql: str,
        schema: DatabaseSchemaResponse,
        *,
        user_role: str = "admin",
    ) -> SQLValidationResult:
        cleaned = (sql or "").strip()
        if not cleaned:
            return SQLValidationResult(
                is_valid=False,
                errors=["SQL query is empty."],
                statement_type="EMPTY",
            )

        # Strip optional markdown code fences if an LLM returned them
        if cleaned.startswith("```"):
            lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()

        # Remove single trailing semicolon safely before parsing
        cleaned_no_semi = cleaned.rstrip().rstrip(";").strip()
        if not cleaned_no_semi:
            return SQLValidationResult(
                is_valid=False,
                errors=["SQL query is empty."],
                statement_type="EMPTY",
            )

        try:
            parsed = sqlglot.parse(cleaned_no_semi, read="sqlite")
        except Exception as exc:
            return SQLValidationResult(
                is_valid=False,
                errors=[f"SQL syntax error: {exc}"],
                statement_type="SYNTAX_ERROR",
            )

        if len(parsed) != 1 or parsed[0] is None:
            return SQLValidationResult(
                is_valid=False,
                errors=["Only a single SQL SELECT statement is allowed (multiple statements rejected)."],
                statement_type="MULTI_STATEMENT",
            )

        root = parsed[0]
        stmt_type = type(root).__name__.upper()

        if not isinstance(root, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
            return SQLValidationResult(
                is_valid=False,
                errors=[f"Only read-only SELECT queries are permitted; got {stmt_type}."],
                statement_type=stmt_type,
            )

        errors: List[str] = []
        warnings: List[str] = []

        # Walk entire AST for forbidden operations
        for node in root.walk():
            if isinstance(node, FORBIDDEN_NODE_TYPES):
                errors.append(f"Forbidden SQL operation detected: {type(node).__name__.upper()}")

        # Defense in depth against raw keyword injection outside string literals
        # Check non-literal SQL tokens via sqlglot's tokenized/normalized form without comments
        no_comments = re.sub(r"--[^\n]*|/\*.*?\*/", " ", cleaned_no_semi, flags=re.DOTALL)
        no_strings = re.sub(r"'(?:''|[^'])*'", "''", no_comments)
        kw_match = FORBIDDEN_KEYWORDS_PATTERN.search(no_strings)
        if kw_match:
            errors.append(f"Forbidden SQL keyword detected: {kw_match.group(1).upper()}")

        # Build live table/column maps
        table_cols: Dict[str, Set[str]] = {
            t.name.lower(): {c.name.lower() for c in t.columns} for t in schema.tables
        }

        # Collect CTE names so they are not treated as missing base tables
        cte_names: Set[str] = set()
        for cte in root.find_all(exp.CTE):
            alias = cte.alias_or_name
            if alias:
                cte_names.add(alias.lower())

        referenced_tables: List[str] = []
        alias_to_table: Dict[str, str] = {}

        for tbl in root.find_all(exp.Table):
            if tbl.db:
                errors.append("Explicit schema qualifiers (such as 'main.') are not permitted.")
            tname = (tbl.name or "").lower()
            if not tname:
                continue
            if tname in cte_names:
                alias = (tbl.alias or tname).lower()
                alias_to_table[alias] = f"__cte__:{tname}"
                continue
            if tname not in table_cols:
                errors.append(f"Unknown table referenced: '{tbl.name}'.")
            else:
                if tbl.name not in referenced_tables:
                    referenced_tables.append(tbl.name)
                alias = (tbl.alias or tname).lower()
                alias_to_table[alias] = tname
                alias_to_table[tname] = tname

        if not referenced_tables and not cte_names:
            errors.append("Query must reference at least one valid database table.")

        role_lower = (user_role or "admin").lower()
        ref_lower = {t.lower() for t in referenced_tables}
        if role_lower == "faculty" and "fee_payments" in ref_lower:
            errors.append(
                "Access denied: financial records ('fee_payments') require Admin or Staff operational permissions."
            )

        # Validate qualified column references (table_or_alias.column)
        for col in root.find_all(exp.Column):
            col_name = (col.name or "").lower()
            tbl_ref = (col.table or "").lower()
            if not col_name or col_name == "*":
                continue
            if tbl_ref:
                resolved = alias_to_table.get(tbl_ref)
                if resolved is None:
                    # Could be outer query reference or unknown alias
                    if tbl_ref in table_cols:
                        resolved = tbl_ref
                    else:
                        errors.append(f"Unknown table or alias '{col.table}' in '{col.table}.{col.name}'.")
                        continue
                if not resolved.startswith("__cte__:") and col_name not in table_cols.get(resolved, set()):
                    errors.append(
                        f"Column '{col.name}' does not exist in table '{resolved}'."
                    )

        # Reject unconditioned CROSS JOIN / bare JOIN between raw base tables without a WHERE clause
        for join_node in root.find_all(exp.Join):
            has_on = join_node.args.get("on") is not None
            has_using = bool(join_node.args.get("using"))
            join_kind = (join_node.args.get("kind") or "").upper()
            target_tbl = join_node.this
            is_base_table = (
                isinstance(target_tbl, exp.Table)
                and (target_tbl.name or "").lower() not in cte_names
            )
            parent_select = join_node.find_ancestor(exp.Select)
            has_where = parent_select is not None and parent_select.args.get("where") is not None
            if is_base_table and not has_on and not has_using and join_kind != "NATURAL" and not has_where:
                errors.append(
                    "Cartesian/unconditioned JOIN detected between base tables. Specify an explicit JOIN ... ON clause."
                )

        # Enforce row limit on top-level Select or set-operation (Union/Intersect/Except)
        normalized_root = root.copy()
        if isinstance(normalized_root, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
            limit_node = normalized_root.args.get("limit")
            if limit_node is None:
                normalized_root.set("limit", exp.Limit(expression=exp.Literal.number(self.max_rows)))
                warnings.append(f"Applied automatic safety limit of {self.max_rows} rows.")
            else:
                try:
                    limit_val = int(limit_node.expression.name)
                    if limit_val > self.max_rows:
                        normalized_root.set(
                            "limit", exp.Limit(expression=exp.Literal.number(self.max_rows))
                        )
                        warnings.append(
                            f"Reduced requested LIMIT {limit_val} to safety cap {self.max_rows}."
                        )
                except Exception:
                    pass

        normalized_sql = normalized_root.sql(dialect="sqlite")

        return SQLValidationResult(
            is_valid=len(errors) == 0,
            normalized_sql=normalized_sql,
            errors=errors,
            warnings=warnings,
            referenced_tables=referenced_tables,
            statement_type="SELECT" if isinstance(root, exp.Select) else stmt_type,
        )
