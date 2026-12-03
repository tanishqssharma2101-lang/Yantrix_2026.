# UNIVEX AI — Autonomous University Intelligence System

Built for **YANTRIX 2026 — The Agentic AI Challenge** at Alliance University, Bangalore.

UNIVEX AI is a 9-agent autonomous university intelligence platform powered by **LangGraph**, **FastAPI**, **Google Gemini & Groq APIs**, **SQLGlot**, **SQLite (Read-Only)**, and **React + Vite + Tailwind CSS + Recharts + Framer Motion**.

---

## Architecture Overview

```
User Question (React Workspace)
   │
   ▼  POST /api/query/execute + WS /ws/agent-activity
Supervisor Agent ──▶ Schema Intelligence Agent (Live SQLite Introspection)
   │                        │
   ▼                        ▼
Query Planning Agent ──▶ SQL Generation Agent ──▶ SQL Validation Agent (SQLGlot AST)
   ▲                                                    │ (retry on invalid SQL)
   │ (revision if verification flags mismatch)          ▼
Verification Agent ◀── Analytics & Insight Agent ◀── Database Execution Agent
   │                                                  (SQLite ?mode=ro + set_authorizer)
   ▼
Response & Visualization Agent ──▶ Structured Answer + Recharts + SQL Inspector + History
```

### Multi-Agent Responsibilities
1. **Supervisor Agent**: Evaluates user intent, detects ambiguity, and manages workflow routing.
2. **Database Schema Intelligence Agent**: Dynamically discovers tables, columns, primary keys, foreign keys, and distributions from SQLite (`sqlite_master`, `PRAGMA table_info`, `PRAGMA foreign_key_list`).
3. **Query Planning Agent**: Translates natural language into structured `QueryPlan` objects (tables, joins, filters, aggregations, chart hints, feasibility).
4. **SQL Generation Agent**: Dynamically synthesizes SQLite `SELECT` / `WITH ... SELECT` queries from live schema metadata.
5. **SQL Validation Agent**: Deterministic SQLGlot AST parser rejecting all DML/DDL (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `TRUNCATE`, `ATTACH`, `PRAGMA`), stacked statements, and unknown tables/columns.
6. **Database Execution Agent**: Executes only validated queries via a read-only SQLite URI (`?mode=ro`) with `set_authorizer`, progress-handler timeout, and row cap.
7. **Analytics & Insight Agent**: Computes deterministic statistics, comparisons, and 2σ outlier detection, enriched with grounded LLM observations.
8. **Verification Agent**: Audits SQL results, row counts, and question alignment before final presentation.
9. **Response & Visualization Agent**: Formats direct answers, key findings, tables, Recharts visualizations, SQL explanations, limitations, and follow-up suggestions.

---

## Setup & Environment Configuration

### 1. Configure Backend Environment Variables

```bash
cd backend
cp .env.example .env
```

Edit `backend/.env` and set your AI provider credentials:

```env
AI_PROVIDER=gemini
ENABLE_FALLBACK=true

GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash

# Optional secondary fallback provider
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

DATABASE_PATH=../data/university_intelligence.db
QUERY_TIMEOUT_SECONDS=5.0
MAX_QUERY_ROWS=500
```

> **Security Note**: API keys are stored strictly on the backend (`backend/.env` is gitignored) and are never sent to the browser or stored in `localStorage`. You can also configure or test keys securely from the **AI Configuration** page in the UI.

### 2. Start the Backend Server

```bash
cd backend
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Start the Frontend Dashboard

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173/` in your browser.

---

## Hackathon Demonstration Questions

Try these live queries in **AI Query Workspace** against `data/university_intelligence.db`:

1. **Department Enrollment**: *"How many students are enrolled in each department?"*
2. **Course Popularity**: *"Which courses have the highest student enrollment and who teaches them?"*
3. **Fee Collections**: *"Show total fees, amount paid, and pending balance by department."*
4. **Pending Payments**: *"Which students have Partial fee payments, ordered by highest remaining balance?"*
5. **Attendance Analysis**: *"Compare average attendance percentage across all courses."*
6. **Academic Performance**: *"Give me insights about student internal, exam, and assignment performance across departments."*
7. **Conversational Follow-up**:
   - Turn 1: *"Show me a summary of student counts and average exam marks by department."*
   - Turn 2: *"Compare the two highest-scoring departments."*
   - Turn 3: *"Show that comparison as a bar chart."*
8. **Honesty / Out-of-Scope Test**: *"What are the average faculty salaries?"* (System inspects schema and reports missing salary data honestly without fabricating records.)

---

## Testing & Validation

```bash
# Run all backend unit, security, workflow, and API integration tests
backend/.venv/bin/pytest -v backend/tests

# Validate frontend production bundle
cd frontend && npm run build
```

## Additional Documentation

- [System Architecture](docs/architecture.md)
- [Database Design](docs/database_design.md)
- [Agent Design](docs/agent_design.md)
- [Workflow Orchestration](docs/workflow.md)
- [Testing Strategy](docs/testing.md)
