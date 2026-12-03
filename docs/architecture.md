# UNIVEX AI — System Architecture

## Overview

**UNIVEX AI (Autonomous University Intelligence System)** transforms natural language questions into verified, data-backed university insights over a read-only SQLite database using a 9-agent LangGraph pipeline.

## High-Level Component Architecture

```
+-------------------------------------------------------------------+
|                   React + Vite + Tailwind Frontend                |
|  Overview | AI Query | Agent Intel | DB Explorer | Analytics |    |
|  History  | Settings                                              |
+------------------------+-----------------------+------------------+
                         | REST (HTTP/JSON)      | WebSocket
                         v                       v
+-------------------------------------------------------------------+
|                        FastAPI Backend                            |
|  /api/health  /api/database/*  /api/dashboard/overview            |
|  /api/query/* /api/agents/*    /api/workflow/*  /ws/agent-activity|
+------------------------+------------------------------------------+
                         |
                         v
+-------------------------------------------------------------------+
|                LangGraph Multi-Agent Orchestrator                 |
|  1. Supervisor -> 2. Schema Intelligence -> 3. Query Planning ->  |
|  4. SQL Generation -> 5. SQL Validation -> 6. DB Execution ->     |
|  7. Analytics -> 8. Verification -> 9. Response & Visualization   |
+--------+-----------------------------+----------------------------+
         |                             |
         v                             v
+-------------------------+   +-------------------------------------+
|   LLM Provider Layer    |   |      SQL Safety & DB Layer          |
|  - Gemini API (primary) |   |  - SQLGlot AST parser & validator   |
|  - OpenAI-compatible    |   |  - Read-only SQLite URI (?mode=ro)  |
|  - Server-side key mgmt |   |  - sqlite3 authorizer (SELECT only) |
+-------------------------+   |  - Row limit & execution timeout    |
                              +------------------+------------------+
                                                 |
                                                 v
                              +-------------------------------------+
                              |   data/university_intelligence.db   |
                              |        (Read-Only SQLite DB)        |
                              +-------------------------------------+
```

## Security & Integrity Principles

1. **Zero Hardcoded Answers**: Every metric, table overview, and query answer originates from live SQLite introspection or validated read-only SQL execution.
2. **Defense-in-Depth SQL Safety**:
   - Layer 1: SQLGlot AST parsing rejects non-SELECT statements, multi-statement queries, DDL/DML, pragmas, and invalid table/column references against live schema metadata.
   - Layer 2: SQLite URI `?mode=ro` prevents filesystem writes.
   - Layer 3: `sqlite3.Connection.set_authorizer` allows only `SQLITE_SELECT`, `SQLITE_READ`, and `SQLITE_FUNCTION` (plus safe expression ops), denying `INSERT`, `UPDATE`, `DELETE`, `CREATE`, `DROP`, `ALTER`, `ATTACH`, `DETACH`, `PRAGMA`, and `REINDEX` for user queries.
   - Layer 4: Progress handler timeout (`set_progress_handler`) and automatic `LIMIT` bounding protect against expensive queries.
3. **API Key Isolation**: LLM API keys live strictly in backend environment/runtime settings and are never returned in plaintext to the frontend (Settings displays masked status only).
4. **Traceable Intelligence**: Every response attaches `workflow_id`, `query_id`, generated SQL, row count, execution duration, verification report, and agent timeline events.
