# Phase 1 Design — Core 3-Agent LangGraph Skeleton

**Date:** 2026-08-02
**Project:** StockSage Multi-Agent Stock Analysis System
**Scope:** AgentState definition, 3 stub agent nodes, StateGraph wiring, end-to-end run with hardcoded query

---

## Goal

Build the backbone of the multi-agent pipeline. Three stub agents pass a shared typed state through a LangGraph `StateGraph` in sequence. No real LLM calls yet — the goal is confirming state flows correctly end-to-end before adding complexity.

---

## LLM

- **Provider:** Groq (free tier)
- **Model for Phase 2+:** `llama-3.3-70b-versatile`
- **Phase 1:** No LLM calls — stubs only

---

## File Structure

```
agents/
  __init__.py
  state.py                  # AgentState TypedDict
  query_understanding.py    # Agent 1 stub
  text_to_sql.py            # Agent 2 stub
  summarizer.py             # Agent 3 stub
  graph.py                  # StateGraph wiring + run_pipeline()
scripts/
  run_pipeline.py           # CLI entry point to test end-to-end
tests/
  test_agents.py            # unit tests for each agent node
```

---

## AgentState Schema

```python
from typing import TypedDict, Optional

class AgentState(TypedDict):
    # Input
    user_query: str               # raw NL question from user
    table_schema: str             # DB schema description for LLM

    # Agent 1 output
    structured_intent: dict       # parsed intent: {metric, filter, limit, time_period}
    needs_clarification: bool     # is the query ambiguous?
    clarification_question: str   # what to ask if unclear

    # Agent 2 output
    thought: str                  # ReAct reasoning shown to user
    generated_sql: str            # the SQL query
    sql_valid: bool               # passed safety validation?
    results: str                  # query execution results
    explanation: str              # why these results answer the question
    approved: bool                # human approved the results?
    human_feedback: str           # feedback if not approved
    error: Optional[str]          # SQL error for self-correction loop

    # Agent 3 output
    summary: str                  # final natural language answer
```

---

## Agent Responsibilities

### Agent 1 — Query Understanding (`query_understanding.py`)
- **Input:** `user_query`, `table_schema`
- **Output:** `structured_intent`, `needs_clarification`, `clarification_question`
- **Phase 1 stub:** returns hardcoded intent `{metric: "roe_ttm", filter: None, limit: 5, time_period: "current"}`

### Agent 2 — Text-to-SQL + ReAct (`text_to_sql.py`)
- **Input:** `structured_intent`, `table_schema`
- **Output:** `thought`, `generated_sql`, `sql_valid`, `results`, `explanation`
- **Phase 1 stub:** returns hardcoded thought, SQL, and result string
- **Phase 3 full:** ReAct pattern — Thought → generate SQL → validate → execute → self-correct on error → explain

### Agent 3 — Summarizer (`summarizer.py`)
- **Input:** `results`, `explanation`, `generated_sql`
- **Output:** `summary`
- **Phase 1 stub:** returns hardcoded summary string

---

## Graph Wiring

Linear flow for Phase 1 — no conditional edges yet:

```
START → agent_query_understanding → agent_text_to_sql → agent_summarizer → END
```

Conditional edges (clarification loop, human approval) added in Phase 2 and 3.

`graph.py` exposes:
```python
def run_pipeline(query: str) -> AgentState:
    ...
```

---

## ReAct Pattern (Phase 3 preview)

Agent 2 will implement ReAct (Reason + Act):

```
Thought:     "User wants top 5 by ROE. Query stocks table, order by roe_ttm DESC, limit 5."
Action:      Generate SQL → SELECT symbol, sector, roe_ttm FROM stocks ORDER BY roe_ttm DESC LIMIT 5
Observation: SQL executed, 5 rows returned
Answer:      Explanation of results
```

The `thought` field surfaces this reasoning to the user in the frontend — making the system explainable and transparent.

---

## End-to-End Test

`scripts/run_pipeline.py` runs with hardcoded query `"Give me the top 5 stocks by ROE"` and prints:
- structured intent
- thought + generated SQL
- results
- final summary

---

## Deliverable Checklist

- [ ] `agents/state.py` — AgentState defined
- [ ] `agents/query_understanding.py` — stub agent returning hardcoded intent
- [ ] `agents/text_to_sql.py` — stub agent returning hardcoded SQL + results
- [ ] `agents/summarizer.py` — stub agent returning hardcoded summary
- [ ] `agents/graph.py` — StateGraph wired, `run_pipeline()` exposed
- [ ] `scripts/run_pipeline.py` — prints full state end-to-end
- [ ] `tests/test_agents.py` — unit tests for all 3 agents + graph
- [ ] All tests green
- [ ] `venv/bin/python scripts/run_pipeline.py` prints clean output

---

## Learning Outcomes (after Phase 1)

After building this phase you will be able to answer:
- "What is LangGraph and why did you use it?"
- "How do your agents communicate with each other?"
- "What is AgentState and why is it typed?"
- "What is the ReAct pattern and where does it appear in your system?"
- "Why did you build stub agents first before adding LLM calls?"
