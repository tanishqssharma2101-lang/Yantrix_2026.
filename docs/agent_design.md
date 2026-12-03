# UNIVEX AI — Multi-Agent Design

UNIVEX AI implements 9 distinct agents collaborating via shared LangGraph state (`UnivexGraphState`), emitting real-time lifecycle events over WebSockets (`WS /ws/agent-activity`).

| # | Agent | Module | Primary Responsibility |
| --- | --- | --- | --- |
| 1 | **Supervisor Agent** | `agents/supervisor.py` | Classifies intent, detects ambiguity/follow-up context, routes execution, enforces retry/iteration limits, tracks workflow completion. |
| 2 | **Database Schema Intelligence Agent** | `agents/schema_agent.py` | Invokes `SchemaManager` to introspect tables, columns, PKs, FKs, relationship graph, and categorical samples without assumptions. |
| 3 | **Query Planning Agent** | `agents/planning_agent.py` | Produces a structured `QueryPlan` (required tables, join paths, filters, aggregations, group-bys, sort/limit, feasibility check). |
| 4 | **SQL Generation Agent** | `agents/sql_agent.py` | Dynamically synthesizes SQLite `SELECT`/`WITH` SQL from `QueryPlan` and live schema metadata; revises SQL on validation/execution/verification feedback. |
| 5 | **SQL Validation Agent** | `agents/validation_agent.py` | Uses SQLGlot AST inspection + schema symbol verification + read-only policy checks to approve or reject SQL with actionable error feedback. |
| 6 | **Database Execution Agent** | `agents/execution_agent.py` | Runs validated SQL only through read-only SQLite connection with `set_authorizer`, progress timeout, and row cap; captures duration and typed rows. |
| 7 | **Analytics and Insight Agent** | `agents/analytics_agent.py` | Computes descriptive statistics, category comparisons, percentages, distributions, and anomaly checks strictly from retrieved rows. |
| 8 | **Verification Agent** | `agents/verification_agent.py` | Audits SQL + retrieved rows + computed analytics against the original user question; checks completeness, math consistency, and unsupported claims. |
| 9 | **Response and Visualization Agent** | `agents/response_agent.py` | Produces clear markdown explanation, structured table, Recharts-compatible chart spec derived strictly from retrieved rows, SQL explanation, and follow-up suggestions. |
