# Phase 2 Design — Agent 1 Real LLM Implementation

**Date:** 2026-08-02
**Project:** StockSage Multi-Agent Stock Analysis System
**Scope:** Replace Agent 1 stub with real Groq LLM call using Pydantic structured output, add clarification loop with conditional LangGraph edge.

---

## Goal

Replace the hardcoded `query_understanding_node` stub with a real LLM call that parses any natural language stock query into structured intent. If the query is ambiguous, the graph routes to a clarification node that asks the user one focused question, then re-runs Agent 1 with the enriched query.

---

## LLM

- **Provider:** Groq
- **Model:** `llama-3.3-70b-versatile`
- **Temperature:** `0` — deterministic output for structured extraction tasks
- **Output method:** `llm.with_structured_output(QueryIntent)` — forces valid typed response, no JSON parsing fragility

---

## Pydantic Output Schema

```python
from pydantic import BaseModel, Field
from typing import Optional

class QueryIntent(BaseModel):
    metric: str = Field(description="DB column to rank/filter by e.g. roe_ttm, beta, pe_ttm")
    filter: Optional[str] = Field(description="SQL WHERE clause fragment e.g. sector='Technology', or None")
    limit: int = Field(description="Number of results to return, default 5")
    time_period: str = Field(description="'current' for TTM, or year string '2021'-'2025'")
    needs_clarification: bool = Field(description="True if query is ambiguous or missing key info")
    clarification_question: str = Field(description="Specific question to ask user if needs_clarification is True, else empty string")
```

---

## Prompt Design

Two-message format (system + human) — industry standard, not one big concatenated string:

**System message:**
```
You are a stock analysis assistant. Your job is to parse the user's natural language 
query into structured intent based on the available database schema.

Rules:
- metric must be an exact column name from the schema
- if the query mentions a sector/industry, put it in filter as: sector = 'SectorName'
- if the query is vague (e.g. "good stocks", "defense stocks" without a metric), set needs_clarification=True
- time_period is "current" unless the user specifies a year (2021-2025)
- limit defaults to 5 unless the user specifies a number
- if needs_clarification is False, clarification_question must be an empty string
```

**Human message:**
```
Database schema:
{table_schema}

User query: {user_query}
```

---

## Updated Graph Flow

```
START
  │
  ▼
query_understanding  ──── needs_clarification=True  ──► ask_clarification
  │                                                          │
  │                                                          └──► query_understanding (re-run)
  │
  └── needs_clarification=False ──► text_to_sql ──► summarizer ──► END
```

### Conditional edge router:
```python
def route_after_query_understanding(state: AgentState) -> str:
    return "ask_clarification" if state["needs_clarification"] else "text_to_sql"
```

### `ask_clarification` node (CLI for Phase 2, API for Phase 8):
```python
def ask_clarification_node(state: AgentState) -> dict:
    print(f"\nClarification needed: {state['clarification_question']}")
    user_answer = input("Your answer: ").strip()
    return {
        "user_query": f"{state['user_query']} | clarification: {user_answer}",
        "needs_clarification": False,
    }
```

---

## File Changes

| File | Change |
|---|---|
| `agents/query_understanding.py` | Full replacement — real LLM + Pydantic structured output |
| `agents/graph.py` | Add `ask_clarification` node + conditional edge replacing simple edge |
| `agents/state.py` | No change |
| `tests/test_agents.py` | Update Agent 1 tests — mock LLM for unit tests, integration test with real LLM |

---

## Testing Strategy

- **Unit tests:** mock the LLM using `unittest.mock.patch` so tests are fast, free, and deterministic
- **Integration test:** one real LLM call with a clear query — confirms the full chain works with actual Groq API
- **Clarification test:** mock LLM returning `needs_clarification=True`, confirm graph routes correctly

---

## Best Practices Applied

1. `temperature=0` for structured extraction — no creativity needed, maximum consistency
2. Pydantic `Field(description=...)` — descriptions become part of the LLM's schema, improving output quality
3. System + Human message separation — cleaner prompt, easier to iterate
4. Mock LLM in unit tests — fast, free, deterministic; real LLM only in integration tests
5. Clarification injects into `user_query` with `| clarification:` delimiter — Agent 1 re-run sees full context

---

## Deliverable Checklist

- [ ] `agents/query_understanding.py` — real LLM with Pydantic structured output
- [ ] `agents/graph.py` — conditional edge + `ask_clarification` node
- [ ] All existing tests still pass
- [ ] New unit tests for Agent 1 (mocked LLM)
- [ ] Integration test confirming real Groq call works
- [ ] `venv/bin/python scripts/run_pipeline.py` runs end-to-end with real query parsing
