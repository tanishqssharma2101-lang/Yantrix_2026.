from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.agents.execution_agent import DatabaseExecutionAgent
from app.database.connection import ReadOnlyDatabaseConnection
from app.database.schema_manager import SchemaManager
from app.models.schemas import SQLValidationResult
from app.security.sql_validator import SQLValidator
from tests.conftest import EXPECTED_DB_SHA256, compute_db_sha256


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "INSERT INTO students (student_id, full_name, department, semester, email, admission_year) VALUES ('U9999', 'Hacker', 'BCA', 2, 'x@y.edu', 2026)",
        "UPDATE students SET semester = 8 WHERE student_id = 'U0001'",
        "DELETE FROM students WHERE student_id = 'U0001'",
        "DROP TABLE students",
        "ALTER TABLE students ADD COLUMN hacked TEXT",
        "CREATE TABLE evil (id INTEGER)",
        "REPLACE INTO courses VALUES ('C999', 'Evil', 'X', 'BCA')",
        "ATTACH DATABASE '/tmp/evil.db' AS evil",
        "PRAGMA writable_schema = ON",
        "VACUUM",
        "SELECT * FROM students; DROP TABLE students;",
        "SELECT * FROM nonexistent_table",
        "SELECT s.unknown_col FROM students s",
    ],
)
def test_sql_validator_rejects_unsafe_and_invalid_queries(
    malicious_sql: str, schema_manager: SchemaManager
) -> None:
    schema = schema_manager.get_schema()
    validator = SQLValidator(max_rows=500)
    res = validator.validate(malicious_sql, schema)
    assert res.is_valid is False
    assert len(res.errors) > 0


def test_sql_validator_accepts_valid_select_and_cte(schema_manager: SchemaManager) -> None:
    schema = schema_manager.get_schema()
    validator = SQLValidator(max_rows=500)

    q1 = """
    SELECT s.department, ROUND(AVG(a.exam_marks), 2) AS avg_exam
    FROM assessments a
    JOIN students s ON a.student_id = s.student_id
    GROUP BY s.department
    ORDER BY avg_exam DESC
    """
    r1 = validator.validate(q1, schema)
    assert r1.is_valid is True
    assert set(r1.referenced_tables) == {"assessments", "students"}
    assert "LIMIT 500" in r1.normalized_sql.upper()

    q2 = """
    WITH dept_fees AS (
        SELECT s.department, SUM(fp.amount_paid) AS collected
        FROM fee_payments fp
        JOIN students s ON fp.student_id = s.student_id
        GROUP BY s.department
    )
    SELECT department, collected FROM dept_fees ORDER BY collected DESC LIMIT 10
    """
    r2 = validator.validate(q2, schema)
    assert r2.is_valid is True
    assert set(r2.referenced_tables) == {"fee_payments", "students"}


def test_sqlite_authorizer_and_ro_uri_block_writes_even_if_validator_bypassed(
    db_connection: ReadOnlyDatabaseConnection, real_db_path: Path
) -> None:
    with db_connection.connect(allow_introspection_pragmas=False) as conn:
        for stmt in [
            "INSERT INTO courses VALUES ('C999', 'Bad', 'Nobody', 'BCA')",
            "UPDATE students SET full_name = 'Bad' WHERE student_id = 'U0001'",
            "DELETE FROM fee_payments",
            "DROP TABLE students",
            "CREATE TABLE hack (x INT)",
            "PRAGMA table_info('students')",
        ]:
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(stmt)

    # Execution agent must also refuse unvalidated SQL
    exec_agent = DatabaseExecutionAgent(db_connection, max_rows=500)
    blocked = exec_agent.run(
        validation=SQLValidationResult(is_valid=False, normalized_sql="", errors=["Rejected"])
    )
    assert blocked["result"] is None
    assert "Refused execution" in blocked["execution_error"]

    # Supplied database remains byte-for-byte identical
    assert compute_db_sha256(real_db_path) == EXPECTED_DB_SHA256


def test_sql_validator_blocks_cartesian_join_and_allows_union_counts(
    schema_manager: SchemaManager,
) -> None:
    schema = schema_manager.get_schema()
    validator = SQLValidator(max_rows=500)

    bad_cross = validator.validate("SELECT * FROM students CROSS JOIN assessments", schema)
    assert bad_cross.is_valid is False
    assert any("Cartesian" in err for err in bad_cross.errors)

    union_sql = (
        "SELECT 'students' AS table_name, COUNT(*) AS record_count FROM students "
        "UNION ALL "
        "SELECT 'courses' AS table_name, COUNT(*) AS record_count FROM courses"
    )
    ok_union = validator.validate(union_sql, schema)
    assert ok_union.is_valid is True
    assert set(ok_union.referenced_tables) == {"students", "courses"}
    assert "LIMIT 500" in ok_union.normalized_sql.upper()
