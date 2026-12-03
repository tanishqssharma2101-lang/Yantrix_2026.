from __future__ import annotations

from pathlib import Path

import pytest

from app.database.connection import DatabaseUnavailableError, ReadOnlyDatabaseConnection
from app.database.schema_manager import SchemaManager
from tests.conftest import EXPECTED_DB_SHA256, compute_db_sha256


def test_real_database_connectivity_and_integrity(schema_manager: SchemaManager, real_db_path: Path) -> None:
    status = schema_manager.get_status()
    assert status.connected is True
    assert status.read_only is True
    assert status.file_exists is True
    assert status.integrity_ok is True
    assert status.total_tables == 6
    assert status.total_records == 2759
    assert compute_db_sha256(real_db_path) == EXPECTED_DB_SHA256


def test_dynamic_schema_and_relationship_discovery(schema_manager: SchemaManager) -> None:
    schema = schema_manager.get_schema(force_refresh=True)
    table_map = {t.name: t for t in schema.tables}

    assert set(table_map.keys()) == {
        "assessments",
        "attendance",
        "courses",
        "enrollments",
        "fee_payments",
        "students",
    }
    assert table_map["students"].row_count == 250
    assert table_map["courses"].row_count == 9
    assert table_map["enrollments"].row_count == 750
    assert table_map["assessments"].row_count == 750
    assert table_map["attendance"].row_count == 750
    assert table_map["fee_payments"].row_count == 250

    assert table_map["students"].primary_keys == ["student_id"]
    assert table_map["courses"].primary_keys == ["course_id"]
    assert len(schema.relationships) == 7

    fk_pairs = {(r.from_table, r.from_column, r.to_table, r.to_column) for r in schema.relationships}
    assert ("enrollments", "student_id", "students", "student_id") in fk_pairs
    assert ("enrollments", "course_id", "courses", "course_id") in fk_pairs
    assert ("assessments", "student_id", "students", "student_id") in fk_pairs
    assert ("attendance", "course_id", "courses", "course_id") in fk_pairs
    assert ("fee_payments", "student_id", "students", "student_id") in fk_pairs

    prompt_ctx = schema_manager.get_prompt_context(schema)
    assert "BCA" in prompt_ctx
    assert "BSc Data Science" in prompt_ctx
    assert "MCA" in prompt_ctx


def test_missing_database_never_creates_fake_db(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent.db"
    conn = ReadOnlyDatabaseConnection(str(missing))
    mgr = SchemaManager(conn)
    status = mgr.get_status()
    assert status.connected is False
    assert status.file_exists is False
    assert not missing.exists()

    with pytest.raises(DatabaseUnavailableError):
        mgr.get_schema()
    assert not missing.exists()
