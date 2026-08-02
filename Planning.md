# StockSage — Multi-Agent Stock Analysis System
### Full Development Plan (Phases, Architecture, Tech Stack, Best Practices)

**What it is:** A multi-agent system where a user asks natural-language questions about stock data ("give me the top 5 defense stocks by ROE"), and a team of agents understands the query, converts it to SQL, executes it reliably, explains the reasoning transparently, gets human approval, and summarizes the result.

**Why it matters (resume/interview):** Demonstrates multi-agent orchestration (LangGraph), text-to-SQL, human-in-the-loop, explainability, safety validation, evaluation, and full-stack deployment with CI/CD. This makes the "multi-agent system with LangGraph" resume claim genuinely true and defensible.

---

## SYSTEM ARCHITECTURE (Flowchart)

```
                          ┌─────────────────┐
     User NL Query  ───►  │  AGENT 1        │
                          │  Query          │
                          │  Understanding  │
                          └────────┬────────┘
                                   │
                        needs_clarification?
                          ┌────────┴────────┐
                     YES  │                 │  NO
                          ▼                 ▼
                  ┌──────────────┐   ┌─────────────────┐
                  │ Ask human    │   │  AGENT 2        │
                  │ clarify Q    │   │  Text-to-SQL    │
                  └──────┬───────┘   │  + Explainability│
                         │           └────────┬────────┘
                         └──back to Agent 1    │
                                               ▼
                                    ┌──────────────────────┐
                                    │ 1. LLM: Thought (shown)│
                                    │ 2. LLM: generate SQL   │
                                    │ 3. VALIDATE SQL (safety)│
                                    │ 4. Execute on SQLite   │
                                    │ 5. If error → self-fix │
                                    │ 6. Generate explanation│
                                    └──────────┬────────────┘
                                               │
                                        Human approval?
                                    ┌──────────┴──────────┐
                               NO   │                     │  YES
                                    ▼                     ▼
                          ┌──────────────┐      ┌─────────────────┐
                          │ Take human   │      │  AGENT 3        │
                          │ feedback     │      │  Summarizer     │
                          └──────┬───────┘      └────────┬────────┘
                                 │                       │
                          back to Agent 2                ▼
                                               ┌─────────────────┐
                                               │  Final Summary  │
                                               │  to User        │
                                               └─────────────────┘

  [Observability layer: LangSmith traces every agent step, LLM call, SQL, decision]
```

---

## TECH STACK

| Layer | Technology | Why |
|---|---|---|
| Orchestration | **LangGraph** | Industry-standard for stateful multi-agent; explicit control flow, conditional edges, checkpointing |
| LLM (dev) | **Ollama (qwen2.5:3b)** | Free, local, fast iteration |
| LLM (prod) | **Gemini free API** | Free tier, easy to deploy (no local model on server) |
| Database | **SQLite** | Serverless, perfect for structured stock data; reliable query execution |
| Data prep | **pandas** | CSV → SQLite conversion, data cleaning |
| Backend API | **FastAPI** | Wraps the graph as a REST API; you already know it |
| Frontend | **Next.js (React) + TypeScript** | Real full-stack app; production-standard; full control over UX and live agent-reasoning display |
| Container | **Docker** | Reproducible deployment, CI/CD-friendly |
| CI/CD | **GitHub Actions** | Automated test → build → deploy |
| Deployment | **Oracle Cloud free tier** | Free compute instance |
| Observability | **LangSmith** | Traces every agent step — the differentiator |

---

## STATE SCHEMA (State Management)

```python
from typing import TypedDict, Optional

class AgentState(TypedDict):
    user_query: str              # raw NL query
    table_schema: str            # DB schema (given to LLM for SQL gen)
    structured_intent: dict      # Agent 1 parsed intent
    needs_clarification: bool    # is query clear?
    clarification_question: str  # what to ask if unclear
    thought: str                 # LLM reasoning (shown to user)
    generated_sql: str           # the SQL query (shown to user)
    sql_valid: bool              # passed validation?
    results: str                 # executed query results
    explanation: str             # why these results
    approved: bool               # human approval
    human_feedback: str          # feedback if not approved
    summary: str                 # Agent 3 final summary
    error: Optional[str]         # SQL error for self-correction
```

---

## PHASE-BY-PHASE DEVELOPMENT

### PHASE 0 — Setup & Data (Foundation)
- Create project, venv, install deps (langgraph, langchain-ollama, pandas, fastapi, streamlit)
- Load CSV with pandas, clean it (handle missing values, fix column names/types)
- **Convert CSV → SQLite** (`df.to_sql`)
- Extract and store the table schema (needed for SQL generation)
- **Validation here:** verify data types, no corrupt rows, schema is correct
- ✅ *Deliverable:* working SQLite DB + confirmed schema

### PHASE 1 — Core Multi-Agent Skeleton (the heart)
- Define `AgentState` (state management foundation)
- Build the 3 agent nodes as functions (start simple — get them passing state)
- Wire the StateGraph with basic edges (START → A1 → A2 → A3 → END)
- Run end-to-end with a hardcoded query to confirm the pipeline works
- **Best practice:** each agent = ONE responsibility; return only changed fields
- ✅ *Deliverable:* runnable 3-agent pipeline (even if agents are basic)

### PHASE 2 — Agent 1: Query Understanding + Clarification Loop
- LLM parses NL query → structured intent
- Detect ambiguity → set needs_clarification
- **Conditional edge:** if unclear → ask human → loop back; else → Agent 2
- **Validation:** check the parsed intent has required fields
- ✅ *Deliverable:* Agent 1 that asks for clarification when needed

### PHASE 3 — Agent 2: Text-to-SQL + Explainability + Safety
- LLM generates: **Thought** (shown to user) + **SQL** (shown to user)
- **SQL VALIDATION (critical safety):**
  - Allow ONLY SELECT statements (reject DROP/DELETE/UPDATE/INSERT)
  - Parse & verify before executing (block SQL injection)
  - Read-only DB connection
- Execute validated SQL on SQLite
- **Self-correction loop:** if SQL errors → feed error back to LLM → regenerate (max N retries)
- Generate explanation (why these results — the SQL is the audit trail)
- **Human approval:** show results + SQL + explanation → approve? If no → take feedback → loop back
- ✅ *Deliverable:* reliable, safe, explainable text-to-SQL agent with human-in-the-loop

### PHASE 4 — Agent 3: Summarizer
- Take approved results → clean natural-language summary
- **Validation:** ensure summary reflects actual results (no hallucinated numbers)
- ✅ *Deliverable:* polished final output

### PHASE 5 — State Persistence & Caching
- **Checkpointing:** add LangGraph checkpointer (MemorySaver/SQLite) for durability + resumable human-in-the-loop
- **Caching:**
  - Cache LLM responses (avoid repeated identical calls — dev cost savings)
  - Cache SQL results for repeated queries
- **Where:** checkpointing at human-in-the-loop pauses; caching on expensive/repeated LLM + query ops
- ✅ *Deliverable:* durable, efficient system

### PHASE 6 — Observability & Evaluation (the differentiator)
- **LangSmith tracing:** log every agent step, LLM call, generated SQL, decision, latency, cost
- **Evaluation harness (evals/ folder):**
  - Golden dataset: sample queries + expected SQL/results
  - Metrics: SQL correctness %, result accuracy, clarification appropriateness, latency, cost per query
  - LLM-as-judge for summary quality
- **Where traces go:** every node emits a trace; evals run against the golden set in CI
- ✅ *Deliverable:* observable, measurable system (most freshers skip this — big edge)

### PHASE 7 — Backend API (FastAPI)
- Wrap the compiled graph in FastAPI
- Endpoints: `POST /query` (run pipeline), `POST /approve` (human approval), `GET /health`
- **Validation:** input validation (Pydantic models), error handling
- ✅ *Deliverable:* REST API serving the multi-agent system

### PHASE 8 — Frontend (Next.js + React + TypeScript)
- Set up Next.js project (TypeScript), connect to FastAPI backend (handle CORS)
- Chat-style UI: user types query
- **Show the agent's thinking live** (the Thought — stream it for real-time effect), the generated SQL, results, explanation
- Approval flow: buttons (satisfied? yes/no) + feedback input
- Final summary display, clean styling (Tailwind CSS recommended)
- Manage state (React hooks) for the multi-step conversation flow
- ✅ *Deliverable:* production-style full-stack UI showing the full transparent agent flow

### PHASE 9 — Containerization & CI/CD
- **Dockerfile(s):** containerize the FastAPI backend and the Next.js frontend (multi-container or separate services)
- **GitHub Actions pipeline:**
  - On push: lint → run tests → run evals → build Docker image → deploy to Oracle
- **Validation in CI:** tests must pass, evals must meet threshold before deploy
- ✅ *Deliverable:* automated CI/CD

### PHASE 10 — Deployment (Oracle Cloud free tier)
- Deploy Docker container on Oracle compute instance
- Configure networking/security rules, environment variables (Gemini API key)
- Use Gemini API for the deployed model
- **Validation:** smoke test the live endpoint
- ✅ *Deliverable:* live, public, demoable system

### PHASE 11 — Polish & Documentation
- README: architecture diagram, how it works, how to run, demo video/GIF
- Clean code, comments, MIT license
- ✅ *Deliverable:* portfolio-ready flagship project

---

## WHERE VALIDATION GOES (summary)
| Location | Validation |
|---|---|
| Phase 0 (data) | Data types, missing values, schema correctness |
| Agent 1 | Parsed intent has required fields; query clarity check |
| Agent 2 (SQL) | **SELECT-only, injection-safe, read-only** (critical) |
| Agent 2 (execution) | SQL error → self-correction loop |
| Agent 3 | Summary matches actual results (no hallucination) |
| API | Pydantic input validation, error handling |
| CI/CD | Tests + evals must pass before deploy |

## WHERE EVALUATION / TRACES GO (summary)
| What | Where |
|---|---|
| Step traces (each agent, LLM call, SQL, decision) | LangSmith, every node |
| SQL correctness, result accuracy | evals/ golden dataset |
| Summary quality | LLM-as-judge |
| Latency & cost per query | LangSmith + eval metrics |
| Eval gate | GitHub Actions CI (block deploy if below threshold) |

---

## INDUSTRY BEST PRACTICES APPLIED
1. **Start simple, layer complexity** — core skeleton first, features after
2. **Separation of concerns** — each agent owns one job
3. **Deterministic where possible** — SQL/DB does data ops, LLM does judgment (no LLM math)
4. **Explicit typed state** — clear inter-agent communication
5. **Safety-first** — SQL validation, read-only, injection prevention
6. **Self-correction** — error feedback loops (SQL retry)
7. **Human-in-the-loop** — approval before presenting (Responsible AI)
8. **Observability from day one** — LangSmith tracing
9. **Evaluation-driven** — golden dataset, metrics, CI gate
10. **Caching & persistence** — checkpointing + LLM/result caching for cost/durability
11. **CI/CD + containerization** — reproducible, automated deployment

---

## INTERVIEW STORIES THIS BUILD GIVES YOU
- **"What problem did you face?"** → State-passing bugs (fixed with typed schema); unreliable LLM SQL (fixed with validation + self-correction loop); LLM math hallucination (fixed by moving data ops to SQL).
- **"How did you ensure reliability?"** → SELECT-only validation, self-correcting SQL, human-in-the-loop, evals in CI.
- **"How do agents communicate?"** → Typed shared state via LangGraph.
- **"How would you evaluate it?"** → Golden dataset, SQL correctness %, LLM-as-judge, latency/cost tracking.
- **"How is it explainable?"** → The generated SQL IS the audit trail; agent shows its reasoning (ReAct thought).
- **"Why Next.js over a quick demo tool?"** → Wanted a real full-stack app with a proper React frontend integrated with FastAPI, full control over UX (live streaming of agent reasoning), reflecting how production apps are actually built — not an auto-generated demo.

---



---

## BUILDING WITH CLAUDE CODE — HOW TO USE THIS DOC

You'll build this with Claude Code, pointing it at this plan. To make the project genuinely YOURS (defensible in interviews), follow these rules:

**DO:**
- Point Claude Code at this doc phase by phase: "Let's do Phase 1 — build the core 3-agent skeleton per the plan."
- After each phase, **read the code Claude wrote and make sure you understand it.** Ask Claude "explain why this works" until you can defend every part.
- **Build phase by phase, not all at once** — understand each layer before moving on.
- When you hit a bug (you will — especially state-passing, SQL validation, self-correction loops), **note what happened and how it was fixed** — these become your authentic interview stories.
- Ask Claude Code to explain the WHY of each decision, not just generate code.

**DON'T:**
- Don't have Claude Code build the whole thing in one shot and move on — you won't understand it, and you won't be able to defend it (the exact trap to avoid).
- Don't skip the "understand it" step. The goal isn't a working app; it's a working app YOU can explain.

**The test:** after each phase, could you rebuild that piece and explain it in an interview without looking? If not, study it more before advancing.

**Interview-critical phases to understand deeply:**
- Phase 1 (state management — how agents communicate)
- Phase 3 (text-to-SQL, SQL validation/safety, self-correction — your best stories)
- Phase 6 (evaluation — your differentiator)

## REALISTIC TIMELINE
- **Today (Sunday):** Phases 0-1 (setup, data→SQLite, core 3-agent skeleton working locally)
- **This week (evenings):** Phases 2-4 (the three agents fully working)
- **Next week:** Phases 5-7 (persistence, evals, API)
- **Following week:** Phase 8 (Next.js frontend — takes longer than a demo tool, build after core is solid)
- **Following:** Phases 9-11 (Docker, CI/CD, deploy, polish)

**Rule:** Get each phase working and understood before the next. Understanding > completion. This is what makes it genuinely YOURS and defensible.