# UNIVEX AI Data Directory

## Supplied Database

- **File**: `university_intelligence.db`
- **Format**: SQLite 3
- **Permissions**: Read-only (`0444`), accessed exclusively via SQLite `mode=ro` URI and `sqlite3.Connection.set_authorizer`
- **Integrity SHA-256**: `973eeba29968f5a02136abdb1ed5f4f6e20f722f7708018fda361c787bb27a32`

## Policy

1. Never modify, write to, or replace the supplied database.
2. All runtime queries must be read-only `SELECT` / `WITH ... SELECT` statements validated by SQLGlot and SQLite authorizer.
3. All schema metadata and metrics are discovered dynamically from the live database via SQLite introspection (`sqlite_master`, `PRAGMA table_info`, `PRAGMA foreign_key_list`).
