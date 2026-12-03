# UNIVEX AI — LangGraph Workflow & Conditional Recovery

## Primary Execution Graph

```mermaid
flowchart TD
    U[User Question + Session Context] --> SUP[1. Supervisor Agent]
    SUP -->|needs clarification or unsupported| RESP[9. Response Agent]
    SUP -->|proceed| SCH[2. Schema Intelligence Agent]
    SCH --> PLN[3. Query Planning Agent]
    PLN -->|infeasible / out-of-scope| RESP
    PLN -->|plan ready| SQL[4. SQL Generation Agent]
    SQL --> VAL[5. SQL Validation Agent]
    VAL -->|invalid & retries left| SQL
    VAL -->|max retries exceeded| RESP
    VAL -->|approved| EXE[6. Database Execution Agent]
    EXE -->|DB error & retries left| SQL
    EXE -->|fatal error| RESP
    EXE -->|rows retrieved| ANA[7. Analytics & Insight Agent]
    ANA --> VER[8. Verification Agent]
    VER -->|revision needed & retries left| PLN
    VER -->|verified / limitation noted| RESP
    RESP --> OUT[Dashboard Response + History + WS Events]
```

## Guardrails & Loop Prevention

- `max_sql_retries = 3` (Validation or Execution repair loop)
- `max_verification_retries = 2` (Re-plan / re-query loop)
- `max_iterations = 15` (Hard LangGraph iteration ceiling)
- `query_timeout_seconds = 5.0` (SQLite `set_progress_handler` abort)
- `max_rows = 500` (Automatic result row cap)
- Conversational follow-ups carry prior turns (`question`, `sql`, `tables_used`, `summary`) in session memory so requests like *"Compare the two largest categories"* or *"Show that comparison as a chart"* resolve cleanly without losing context.
