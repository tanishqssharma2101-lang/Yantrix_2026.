from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import AppConfig
from app.database.connection import ReadOnlyDatabaseConnection
from app.database.schema_manager import SchemaManager

REAL_DB_PATH = PROJECT_ROOT / "data" / "university_intelligence.db"
EXPECTED_DB_SHA256 = "973eeba29968f5a02136abdb1ed5f4f6e20f722f7708018fda361c787bb27a32"


@pytest.fixture(scope="session")
def real_db_path() -> Path:
    assert REAL_DB_PATH.exists(), f"Missing supplied DB at {REAL_DB_PATH}"
    return REAL_DB_PATH


@pytest.fixture
def test_config(real_db_path: Path, tmp_path: Path) -> AppConfig:
    return AppConfig(
        app_env="test",
        database_path=str(real_db_path),
        auth_database_path=str(tmp_path / "test_auth.db"),
        auth_required=True,
        query_timeout_seconds=5.0,
        max_query_rows=500,
        max_sql_retries=3,
        max_verification_retries=2,
        max_graph_iterations=35,
    )


@pytest.fixture
def db_connection(test_config: AppConfig) -> ReadOnlyDatabaseConnection:
    return ReadOnlyDatabaseConnection(
        test_config.database_path, timeout_seconds=test_config.query_timeout_seconds
    )


@pytest.fixture
def schema_manager(db_connection: ReadOnlyDatabaseConnection) -> SchemaManager:
    return SchemaManager(db_connection)


def compute_db_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
