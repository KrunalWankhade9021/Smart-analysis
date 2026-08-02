# Phase 2: Agent 1 Real LLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the hardcoded Agent 1 stub with a real Groq LLM call that uses Pydantic structured output to parse any NL stock query into typed intent, and add a clarification loop via a new conditional edge in the LangGraph graph.

**Architecture:** Agent 1 calls `llm.with_structured_output(QueryIntent)` with a system+human prompt. If `needs_clarification=True`, the graph routes to `ask_clarification_node` which collects user input and loops back to Agent 1. Unit tests mock the LLM; one integration test uses the real Groq API.

**Tech Stack:** Python 3.14, LangGraph 1.2.10, langchain-groq, pydantic v2, python-dotenv, pytest, unittest.mock

## Global Constraints

- Model: `llama-3.3-70b-versatile` via Groq
- Temperature: `0` for all structured extraction LLM calls
- LLM output must use `llm.with_structured_output(QueryIntent)` — no `json.loads()` parsing
- Prompt uses separate `SystemMessage` and `HumanMessage` — never one concatenated string
- Unit tests must mock the LLM — no real API calls in unit tests
- `agents/state.py` must not be modified
- All commands run from `/home/krunal/StcokAgent` using `venv/bin/python` and `venv/bin/pytest`
- Commit messages are descriptive, no `feat:` / `chore:` prefixes

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `agents/models.py` | Create | `QueryIntent` Pydantic model |
| `agents/query_understanding.py` | Replace | Real LLM call replacing stub |
| `agents/graph.py` | Modify | Add `ask_clarification_node` + conditional edge |
| `tests/test_agents.py` | Modify | Update Agent 1 tests with mocked LLM + integration test |

---

### Task 1: QueryIntent Pydantic model

**Files:**
- Create: `agents/models.py`
- Test: `tests/test_agents.py`

**Interfaces:**
- Produces: `QueryIntent` — imported by `agents/query_understanding.py` and tests

- [ ] **Step 1: Write failing test**

Append to `tests/test_agents.py`:

```python
from agents.models import QueryIntent


def test_query_intent_valid_construction():
    intent = QueryIntent(
        metric="roe_ttm",
        filter=None,
        limit=5,
        time_period="current",
        needs_clarification=False,
        clarification_question="",
    )
    assert intent.metric == "roe_ttm"
    assert intent.limit == 5
    assert intent.needs_clarification is False


def test_query_intent_with_filter():
    intent = QueryIntent(
        metric="beta",
        filter="sector = 'Technology'",
        limit=10,
        time_period="current",
        needs_clarification=False,
        clarification_question="",
    )
    assert intent.filter == "sector = 'Technology'"


def test_query_intent_clarification_mode():
    intent = QueryIntent(
        metric="",
        filter=None,
        limit=5,
        time_period="current",
        needs_clarification=True,
        clarification_question="What metric would you like to rank by — ROE, P/E, or Beta?",
    )
    assert intent.needs_clarification is True
    assert len(intent.clarification_question) > 0
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_agents.py::test_query_intent_valid_construction -v
```

Expected: `ImportError: cannot import name 'QueryIntent' from 'agents.models'`

- [ ] **Step 3: Create agents/models.py**

```python
from typing import Optional
from pydantic import BaseModel, Field


class QueryIntent(BaseModel):
    metric: str = Field(
        description="Exact DB column name to rank or filter by. Examples: roe_ttm, beta, pe_ttm, roce_ttm, roa_ttm, market_cap, pbv_ttm"
    )
    filter: Optional[str] = Field(
        default=None,
        description="SQL WHERE clause fragment to apply. Examples: \"sector = 'Technology'\", \"beta < 1.0\". None if no filter."
    )
    limit: int = Field(
        default=5,
        description="Number of results to return. Default 5 unless user specifies otherwise."
    )
    time_period: str = Field(
        default="current",
        description="'current' for TTM metrics, or a year string '2021', '2022', '2023', '2024', '2025' for historical."
    )
    needs_clarification: bool = Field(
        description="True if the query is ambiguous, vague, or missing a key metric. False if intent is clear."
    )
    clarification_question: str = Field(
        description="A specific, focused question to ask the user if needs_clarification is True. Empty string if needs_clarification is False."
    )
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
venv/bin/python -m pytest tests/test_agents.py::test_query_intent_valid_construction tests/test_agents.py::test_query_intent_with_filter tests/test_agents.py::test_query_intent_clarification_mode -v
```

Expected: 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add agents/models.py tests/test_agents.py
git commit -m "Add QueryIntent Pydantic model for structured LLM output"
```

---

### Task 2: Agent 1 real LLM implementation

**Files:**
- Modify: `agents/query_understanding.py` (full replacement)
- Modify: `tests/test_agents.py`

**Interfaces:**
- Consumes: `QueryIntent` from `agents/models.py`; `AgentState` from `agents/state.py`
- Produces: `query_understanding_node(state: AgentState) -> dict` — same signature as Phase 1, same return keys

- [ ] **Step 1: Write failing unit tests (mocked LLM)**

Append to `tests/test_agents.py`:

```python
from unittest.mock import patch, MagicMock
from agents.query_understanding import query_understanding_node


def _base_state(**overrides) -> AgentState:
    base: AgentState = {
        "user_query": "Give me top 5 stocks by ROE",
        "table_schema": "Table 'stocks': columns = symbol, sector, roe_ttm, beta\nNote: ROE values are in decimal form (0.22 = 22%)",
        "structured_intent": {},
        "needs_clarification": False,
        "clarification_question": "",
        "thought": "",
        "generated_sql": "",
        "sql_valid": False,
        "results": "",
        "explanation": "",
        "approved": False,
        "human_feedback": "",
        "error": None,
        "summary": "",
    }
    base.update(overrides)
    return base


def test_query_understanding_clear_query_no_clarification():
    mock_intent = QueryIntent(
        metric="roe_ttm",
        filter=None,
        limit=5,
        time_period="current",
        needs_clarification=False,
        clarification_question="",
    )
    with patch("agents.query_understanding.ChatGroq") as mock_groq_cls:
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.return_value = mock_intent
        mock_groq_cls.return_value = mock_llm

        result = query_understanding_node(_base_state())

    assert result["needs_clarification"] is False
    assert result["structured_intent"]["metric"] == "roe_ttm"
    assert result["structured_intent"]["limit"] == 5
    assert result["clarification_question"] == ""


def test_query_understanding_ambiguous_query_needs_clarification():
    mock_intent = QueryIntent(
        metric="",
        filter=None,
        limit=5,
        time_period="current",
        needs_clarification=True,
        clarification_question="What metric would you like to rank by — ROE, P/E, or Beta?",
    )
    with patch("agents.query_understanding.ChatGroq") as mock_groq_cls:
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.return_value = mock_intent
        mock_groq_cls.return_value = mock_llm

        result = query_understanding_node(_base_state(user_query="show me good stocks"))

    assert result["needs_clarification"] is True
    assert len(result["clarification_question"]) > 0


def test_query_understanding_returns_only_its_fields():
    mock_intent = QueryIntent(
        metric="beta",
        filter="sector = 'Technology'",
        limit=10,
        time_period="current",
        needs_clarification=False,
        clarification_question="",
    )
    with patch("agents.query_understanding.ChatGroq") as mock_groq_cls:
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.return_value = mock_intent
        mock_groq_cls.return_value = mock_llm

        result = query_understanding_node(_base_state())

    assert set(result.keys()) == {"structured_intent", "needs_clarification", "clarification_question"}


def test_query_understanding_structured_intent_has_all_fields():
    mock_intent = QueryIntent(
        metric="roe_ttm",
        filter=None,
        limit=5,
        time_period="current",
        needs_clarification=False,
        clarification_question="",
    )
    with patch("agents.query_understanding.ChatGroq") as mock_groq_cls:
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.return_value = mock_intent
        mock_groq_cls.return_value = mock_llm

        result = query_understanding_node(_base_state())

    intent = result["structured_intent"]
    assert "metric" in intent
    assert "filter" in intent
    assert "limit" in intent
    assert "time_period" in intent
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
venv/bin/python -m pytest tests/test_agents.py::test_query_understanding_clear_query_no_clarification -v
```

Expected: `ImportError` or test failure — real implementation not yet written

- [ ] **Step 3: Replace agents/query_understanding.py with real LLM implementation**

```python
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AgentState
from agents.models import QueryIntent

load_dotenv()

SYSTEM_PROMPT = """You are a stock analysis assistant. Your job is to parse the user's \
natural language query into structured intent based on the available database schema.

Rules:
- metric must be an exact column name from the schema (e.g. roe_ttm, beta, pe_ttm, roce_ttm, roa_ttm, market_cap, pbv_ttm)
- if the query mentions a sector or industry, put it in filter as: sector = 'SectorName'
- if the query mentions a numeric condition (e.g. beta < 1), put it in filter as: beta < 1.0
- time_period is "current" unless the user specifies a year between 2021 and 2025
- limit defaults to 5 unless the user specifies a different number
- if the query is vague (e.g. "good stocks", "safe stocks") or missing a clear metric, set needs_clarification=True and write a specific, focused clarification question
- if needs_clarification is False, clarification_question must be an empty string"""


def _build_llm() -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )


def query_understanding_node(state: AgentState) -> dict:
    llm = _build_llm()
    structured_llm = llm.with_structured_output(QueryIntent)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Database schema:\n{state['table_schema']}\n\n"
            f"User query: {state['user_query']}"
        )),
    ]

    result: QueryIntent = structured_llm.invoke(messages)

    return {
        "structured_intent": {
            "metric": result.metric,
            "filter": result.filter,
            "limit": result.limit,
            "time_period": result.time_period,
        },
        "needs_clarification": result.needs_clarification,
        "clarification_question": result.clarification_question,
    }
```

- [ ] **Step 4: Run unit tests to confirm they pass**

```bash
venv/bin/python -m pytest tests/test_agents.py::test_query_understanding_clear_query_no_clarification tests/test_agents.py::test_query_understanding_ambiguous_query_needs_clarification tests/test_agents.py::test_query_understanding_returns_only_its_fields tests/test_agents.py::test_query_understanding_structured_intent_has_all_fields -v
```

Expected: 4 tests PASS

- [ ] **Step 5: Run ALL tests to confirm nothing is broken**

```bash
venv/bin/python -m pytest tests/test_agents.py -v
```

Expected: all previous tests still PASS (Phase 1 graph tests will still work because Agent 1 is mocked by the graph using the same interface)

- [ ] **Step 6: Commit**

```bash
git add agents/query_understanding.py tests/test_agents.py
git commit -m "Replace Agent 1 stub with real Groq LLM using Pydantic structured output"
```

---

### Task 3: Clarification node + conditional edge in graph

**Files:**
- Modify: `agents/graph.py`
- Modify: `tests/test_agents.py`

**Interfaces:**
- Consumes: `query_understanding_node`, `AgentState`
- Produces:
  - `ask_clarification_node(state: AgentState) -> dict`
  - Updated `build_graph()` with conditional edge
  - `run_pipeline(query: str) -> AgentState` — unchanged signature

- [ ] **Step 1: Write failing tests**

Append to `tests/test_agents.py`:

```python
from agents.graph import ask_clarification_node, build_graph


def test_ask_clarification_node_updates_query():
    state = _base_state(
        clarification_question="What metric would you like — ROE, P/E, or Beta?",
        needs_clarification=True,
    )
    with patch("builtins.input", return_value="ROE please"):
        result = ask_clarification_node(state)

    assert "clarification: ROE please" in result["user_query"]
    assert result["needs_clarification"] is False


def test_ask_clarification_node_returns_only_its_fields():
    state = _base_state(
        clarification_question="What metric?",
        needs_clarification=True,
    )
    with patch("builtins.input", return_value="ROE"):
        result = ask_clarification_node(state)

    assert set(result.keys()) == {"user_query", "needs_clarification"}


def test_graph_routes_to_clarification_when_needed():
    mock_intent_ambiguous = QueryIntent(
        metric="", filter=None, limit=5, time_period="current",
        needs_clarification=True,
        clarification_question="What metric would you like to rank by?",
    )
    mock_intent_clear = QueryIntent(
        metric="roe_ttm", filter=None, limit=5, time_period="current",
        needs_clarification=False,
        clarification_question="",
    )
    call_count = {"n": 0}

    def mock_invoke(messages):
        call_count["n"] += 1
        return mock_intent_ambiguous if call_count["n"] == 1 else mock_intent_clear

    with patch("agents.query_understanding.ChatGroq") as mock_groq_cls, \
         patch("builtins.input", return_value="ROE"):
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.side_effect = mock_invoke
        mock_groq_cls.return_value = mock_llm

        from agents.graph import run_pipeline
        result = run_pipeline("show me good stocks")

    assert call_count["n"] == 2
    assert result["structured_intent"]["metric"] == "roe_ttm"
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
venv/bin/python -m pytest tests/test_agents.py::test_ask_clarification_node_updates_query -v
```

Expected: `ImportError: cannot import name 'ask_clarification_node'`

- [ ] **Step 3: Update agents/graph.py with clarification node and conditional edge**

```python
import sqlite3
from langgraph.graph import StateGraph, START, END

from agents.state import AgentState
from agents.query_understanding import query_understanding_node
from agents.text_to_sql import text_to_sql_node
from agents.summarizer import summarizer_node


def _get_table_schema() -> str:
    conn = sqlite3.connect("data/stocksage.db")
    stocks_cols = [r[1] for r in conn.execute("PRAGMA table_info(stocks)").fetchall()]
    metrics_cols = [r[1] for r in conn.execute("PRAGMA table_info(stock_metrics)").fetchall()]
    conn.close()
    return (
        f"Table 'stocks': columns = {', '.join(stocks_cols)}\n"
        f"Table 'stock_metrics': columns = {', '.join(metrics_cols)}\n"
        f"Note: ROE/ROCE/ROA values are in decimal form (0.22 = 22%)\n"
        f"Note: stock_metrics has one row per symbol per year (2021-2025)"
    )


def ask_clarification_node(state: AgentState) -> dict:
    print(f"\nAgent needs clarification: {state['clarification_question']}")
    user_answer = input("Your answer: ").strip()
    return {
        "user_query": f"{state['user_query']} | clarification: {user_answer}",
        "needs_clarification": False,
    }


def _route_after_query_understanding(state: AgentState) -> str:
    return "ask_clarification" if state["needs_clarification"] else "text_to_sql"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("query_understanding", query_understanding_node)
    graph.add_node("ask_clarification", ask_clarification_node)
    graph.add_node("text_to_sql", text_to_sql_node)
    graph.add_node("summarizer", summarizer_node)

    graph.add_edge(START, "query_understanding")
    graph.add_conditional_edges(
        "query_understanding",
        _route_after_query_understanding,
        {
            "ask_clarification": "ask_clarification",
            "text_to_sql": "text_to_sql",
        },
    )
    graph.add_edge("ask_clarification", "query_understanding")
    graph.add_edge("text_to_sql", "summarizer")
    graph.add_edge("summarizer", END)

    return graph.compile()


def run_pipeline(query: str) -> AgentState:
    app = build_graph()
    initial_state: AgentState = {
        "user_query": query,
        "table_schema": _get_table_schema(),
        "structured_intent": {},
        "needs_clarification": False,
        "clarification_question": "",
        "thought": "",
        "generated_sql": "",
        "sql_valid": False,
        "results": "",
        "explanation": "",
        "approved": False,
        "human_feedback": "",
        "error": None,
        "summary": "",
    }
    return app.invoke(initial_state)
```

- [ ] **Step 4: Run all tests**

```bash
venv/bin/python -m pytest tests/test_agents.py -v
```

Expected: all tests PASS

- [ ] **Step 5: Commit**

```bash
git add agents/graph.py tests/test_agents.py
git commit -m "Add clarification node and conditional edge to LangGraph pipeline"
```

---

### Task 4: Integration test with real Groq API

**Files:**
- Modify: `tests/test_agents.py`

**Interfaces:**
- Consumes: real Groq API via `GROQ_API_KEY` in `.env`
- Produces: confirmed end-to-end LLM parsing works on a real query

- [ ] **Step 1: Add integration test**

Append to `tests/test_agents.py`:

```python
import pytest


@pytest.mark.integration
def test_query_understanding_real_llm_clear_query():
    """Calls real Groq API — requires GROQ_API_KEY in .env"""
    import os
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not set")

    result = query_understanding_node(_base_state(
        user_query="Show me top 10 technology stocks by ROE"
    ))

    assert result["needs_clarification"] is False
    assert result["structured_intent"]["metric"] == "roe_ttm"
    assert result["structured_intent"]["limit"] == 10
    assert result["structured_intent"]["filter"] is not None
    assert "Technology" in result["structured_intent"]["filter"]


@pytest.mark.integration
def test_query_understanding_real_llm_ambiguous_query():
    """Calls real Groq API — requires GROQ_API_KEY in .env"""
    import os
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not set")

    result = query_understanding_node(_base_state(
        user_query="show me good stocks"
    ))

    assert result["needs_clarification"] is True
    assert len(result["clarification_question"]) > 0
```

- [ ] **Step 2: Run unit tests only (fast, no API)**

```bash
venv/bin/python -m pytest tests/test_agents.py -v -m "not integration"
```

Expected: all unit tests PASS

- [ ] **Step 3: Run integration tests (real API call)**

```bash
venv/bin/python -m pytest tests/test_agents.py -v -m integration
```

Expected: 2 integration tests PASS (takes 2-5 seconds for API call)

- [ ] **Step 4: Run full pipeline end-to-end with a real query**

```bash
venv/bin/python scripts/run_pipeline.py
```

Expected: Agent 1 now shows real LLM-parsed intent instead of hardcoded stub. Agents 2 and 3 still show stub output (will be replaced in Phase 3).

- [ ] **Step 5: Commit**

```bash
git add tests/test_agents.py
git commit -m "Add integration tests for Agent 1 real Groq LLM call"
```

---

## Phase 2 Done Checklist

- [ ] `agents/models.py` — `QueryIntent` Pydantic model created
- [ ] `agents/query_understanding.py` — real LLM replacing stub
- [ ] `agents/graph.py` — clarification node + conditional edge
- [ ] `venv/bin/python -m pytest tests/test_agents.py -m "not integration" -v` — all unit tests green
- [ ] `venv/bin/python -m pytest tests/test_agents.py -m integration -v` — integration tests green
- [ ] `venv/bin/python scripts/run_pipeline.py` — Agent 1 output shows real parsed intent
