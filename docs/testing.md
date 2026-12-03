# UNIVEX AI — Testing & QA Strategy

## Test Categories (`backend/tests/`)

1. **Database Connectivity & Integrity**: Read-only URI connection, `PRAGMA integrity_check`, missing DB handling without creating fake DBs.
2. **Dynamic Schema & Relationship Discovery**: Table list, columns, PKs, FKs, relationship graph, row counts, schema refresh.
3. **SQL Validation & Read-Only Enforcement**: Reject `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `ATTACH`, `PRAGMA`, stacked statements, unknown tables/columns; verify `sqlite3.set_authorizer` blocks writes even if validation were bypassed; verify DB SHA-256 remains unchanged.
4. **Query Planning, SQL Generation & Multi-Table Execution**: Joins across `students`, `courses`, `enrollments`, `assessments`, `attendance`, `fee_payments`; aggregations (`AVG`, `SUM`, `COUNT`, `GROUP BY`).
5. **Error Recovery & Retry Loop**: Simulated invalid SQL -> validation rejection -> SQL correction -> successful execution.
6. **Analytics & Verification**: Descriptive stats, comparisons, anomaly flags, verification rejection of mismatched claims.
7. **Chart Data Generation**: Bar/line/pie chart payloads strictly backed by executed result rows.
8. **Conversational Follow-ups & Ambiguity Handling**: Context retention across turns and clarification prompt on ambiguous questions.
9. **FastAPI REST & WebSocket Integration**: All `/api/*` endpoints and `/ws/agent-activity` live events.
10. **Frontend Build Validation**: `npm run build` and TypeScript/Vite bundling checks.
