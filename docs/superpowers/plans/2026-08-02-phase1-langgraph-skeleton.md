# Phase 1: LangGraph 3-Agent Skeleton Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a working 3-agent LangGraph pipeline with stub agents and typed shared state that runs end-to-end with a hardcoded query.

**Architecture:** `AgentState` (TypedDict) flows through a `StateGraph` connecting 3 stub agent nodes linearly — query understanding → text-to-sql → summarizer. Each agent reads from state and writes only its own fields back. No LLM calls in Phase 1 — stubs only to validate state passing.

**Tech Stack:** Python 3.14, LangGraph 1.2.10, langchain-groq, python-dotenv, pytest

## Global Constraints

- All agent node functions must accept `AgentState` and return `dict` (only changed fields)
- `AgentState` lives in `agents/state.py` — imported by all other agents, never redefined
- No LLM calls in Phase 1 — hardcoded stub returns only
- Use `venv/bin/python` and `venv/bin/pytest` for all commands
- Run all tests from project root `/home/krunal/StcokAgent`
- LangGraph version: 1.2.10

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `agents/__init__.py` | Create | Package marker |
| `agents/state.py` | Create | `AgentState` TypedDict definition |
| `agents/query_understanding.py` | Create | Agent 1 stub node |
| `agents/text_to_sql.py` | Create | Agent 2 stub node |
| `agents/summarizer.py` | Create | Agent 3 stub node |
| `agents/graph.py` | Create | StateGraph wiring + `run_pipeline()` |
| `scripts/run_pipeline.py` | Create | CLI entry point — prints full state |
| `tests/test_agents.py` | Create | Unit tests for all 3 agents + graph |

---

### Task 1: AgentState definition

**Files:**
- Create: `agents/__init__.py`
- Create: `agents/state.py`
- Test: `tests/test_agents.py`

**Interfaces:**
- Produces: `AgentState` TypedDict — imported by all subsequent tasks

- [ ] **Step 1: Write failing test**

Create `tests/test_agents.py`:

```python
from agents.state import AgentState


def test_agent_state_is_typed_dict():
    state: AgentState = {
        "user_query": "top 5 stocks by ROE",
        "table_schema": "stocks(symbol, sector, roe_ttm)",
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
    assert state["user_query"] == "top 5 stocks by ROE"
    assert state["error"] is None


def test_agent_state_has_all_required_keys():
    required_keys = {
        "user_query", "table_schema", "structured_intent",
        "needs_clarification", "clarification_question",
        "thought", "generated_sql", "sql_valid",
        "results", "explanation", "approved",
        "human_feedback", "error", "summary",
    }
    import inspect
    from agents.state import AgentState
    annotations = AgentState.__annotations__
    assert required_keys == set(annotations.keys())
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
venv/bin/python -m pytest tests/test_agents.py -v
```

Expected: `ModuleNotFoundError: No module named 'agents.state'`

- [ ] **Step 3: Create agents package and state.py**

```bash
touch agents/__init__.py
```

Create `agents/state.py`:

```python
from typing import TypedDict, Optional


class AgentState(TypedDict):
    # Input
    user_query: str
    table_schema: str

    # Agent 1 output
    structured_intent: dict
    needs_clarification: bool
    clarification_question: str

    # Agent 2 output
    thought: str
    generated_sql: str
    sql_valid: bool
    results: str
    explanation: str
    approved: bool
    human_feedback: str
    error: Optional[str]

    # Agent 3 output
    summary: str
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
venv/bin/python -m pytest tests/test_agents.py -v
```

Expected: 2 tests PASS

- [ ] **Step 5: Commit**

```bash
git add agents/__init__.py agents/state.py tests/test_agents.py
git commit -m "feat: add AgentState TypedDict definition"
```

---

### Task 2: Agent 1 — Query Understanding stub

**Files:**
- Create: `agents/query_understanding.py`
- Modify: `tests/test_agents.py`

**Interfaces:**
- Consumes: `AgentState` from `agents/state.py`
- Produces: `query_understanding_node(state: AgentState) -> dict`
  - Returns dict with keys: `structured_intent`, `needs_clarification`, `clarification_question`

- [ ] **Step 1: Write failing test**

Append to `tests/test_agents.py`:

```python
from agents.query_understanding import query_understanding_node


def test_query_understanding_returns_required_keys():
    state: AgentState = {
        "user_query": "Give me top 5 stocks by ROE",
        "table_schema": "stocks(symbol, sector, roe_ttm)",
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
    result = query_understanding_node(state)
    assert "structured_intent" in result
    assert "needs_clarification" in result
    assert "clarification_question" in result


def test_query_understanding_returns_dict_not_full_state():
    state: AgentState = {
        "user_query": "Give me top 5 stocks by ROE",
        "table_schema": "stocks(symbol, sector, roe_ttm)",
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
    result = query_understanding_node(state)
    # agent must return ONLY its own fields, not the full state
    assert len(result) == 3


def test_query_understanding_structured_intent_has_required_fields():
    state: AgentState = {
        "user_query": "Give me top 5 stocks by ROE",
        "table_schema": "stocks(symbol, sector, roe_ttm)",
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
    result = query_understanding_node(state)
    intent = result["structured_intent"]
    assert "metric" in intent
    assert "limit" in intent
    assert "filter" in intent
    assert "time_period" in intent
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
venv/bin/python -m pytest tests/test_agents.py::test_query_understanding_returns_required_keys -v
```

Expected: `ImportError: cannot import name 'query_understanding_node'`

- [ ] **Step 3: Implement Agent 1 stub**

Create `agents/query_understanding.py`:

```python
from agents.state import AgentState


def query_understanding_node(state: AgentState) -> dict:
    return {
        "structured_intent": {
            "metric": "roe_ttm",
            "filter": None,
            "limit": 5,
            "time_period": "current",
        },
        "needs_clarification": False,
        "clarification_question": "",
    }
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
venv/bin/python -m pytest tests/test_agents.py -v
```

Expected: 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add agents/query_understanding.py tests/test_agents.py
git commit -m "feat: add Agent 1 query understanding stub"
```

---

### Task 3: Agent 2 — Text-to-SQL stub

**Files:**
- Create: `agents/text_to_sql.py`
- Modify: `tests/test_agents.py`

**Interfaces:**
- Consumes: `AgentState` from `agents/state.py`
- Produces: `text_to_sql_node(state: AgentState) -> dict`
  - Returns dict with keys: `thought`, `generated_sql`, `sql_valid`, `results`, `explanation`, `error`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_agents.py`:

```python
from agents.text_to_sql import text_to_sql_node


def test_text_to_sql_returns_required_keys():
    state: AgentState = {
        "user_query": "Give me top 5 stocks by ROE",
        "table_schema": "stocks(symbol, sector, roe_ttm)",
        "structured_intent": {"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"},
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
    result = text_to_sql_node(state)
    assert "thought" in result
    assert "generated_sql" in result
    assert "sql_valid" in result
    assert "results" in result
    assert "explanation" in result
    assert "error" in result


def test_text_to_sql_sql_is_select_statement():
    state: AgentState = {
        "user_query": "Give me top 5 stocks by ROE",
        "table_schema": "stocks(symbol, sector, roe_ttm)",
        "structured_intent": {"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"},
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
    result = text_to_sql_node(state)
    assert result["generated_sql"].strip().upper().startswith("SELECT")


def test_text_to_sql_thought_is_non_empty():
    state: AgentState = {
        "user_query": "Give me top 5 stocks by ROE",
        "table_schema": "stocks(symbol, sector, roe_ttm)",
        "structured_intent": {"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"},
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
    result = text_to_sql_node(state)
    assert len(result["thought"]) > 0
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
venv/bin/python -m pytest tests/test_agents.py::test_text_to_sql_returns_required_keys -v
```

Expected: `ImportError: cannot import name 'text_to_sql_node'`

- [ ] **Step 3: Implement Agent 2 stub**

Create `agents/text_to_sql.py`:

```python
from agents.state import AgentState


def text_to_sql_node(state: AgentState) -> dict:
    return {
        "thought": (
            "The user wants the top 5 stocks by ROE (Return on Equity). "
            "I need to query the stocks table, order by roe_ttm descending, and limit to 5 results."
        ),
        "generated_sql": (
            "SELECT symbol, sector, roe_ttm "
            "FROM stocks "
            "ORDER BY roe_ttm DESC "
            "LIMIT 5"
        ),
        "sql_valid": True,
        "results": (
            "symbol=INDIGO, sector=Industrials, roe_ttm=1.53\n"
            "symbol=HINDZINC, sector=Basic Materials, roe_ttm=0.95\n"
            "symbol=SCHNEIDER, sector=Industrials, roe_ttm=0.65\n"
            "symbol=ASHOKA, sector=Industrials, roe_ttm=0.55\n"
            "symbol=DIXON, sector=Technology, roe_ttm=0.46"
        ),
        "explanation": (
            "These are the top 5 stocks ranked by trailing twelve month ROE. "
            "INDIGO leads with an ROE of 1.53 (153%), meaning it generates $1.53 profit "
            "for every $1 of shareholder equity."
        ),
        "error": None,
    }
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
venv/bin/python -m pytest tests/test_agents.py -v
```

Expected: 8 tests PASS

- [ ] **Step 5: Commit**

```bash
git add agents/text_to_sql.py tests/test_agents.py
git commit -m "feat: add Agent 2 text-to-sql stub with ReAct thought field"
```

---

### Task 4: Agent 3 — Summarizer stub

**Files:**
- Create: `agents/summarizer.py`
- Modify: `tests/test_agents.py`

**Interfaces:**
- Consumes: `AgentState` from `agents/state.py`
- Produces: `summarizer_node(state: AgentState) -> dict`
  - Returns dict with keys: `summary`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_agents.py`:

```python
from agents.summarizer import summarizer_node


def test_summarizer_returns_summary_key():
    state: AgentState = {
        "user_query": "Give me top 5 stocks by ROE",
        "table_schema": "stocks(symbol, sector, roe_ttm)",
        "structured_intent": {"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"},
        "needs_clarification": False,
        "clarification_question": "",
        "thought": "I need to find top 5 stocks by ROE.",
        "generated_sql": "SELECT symbol, sector, roe_ttm FROM stocks ORDER BY roe_ttm DESC LIMIT 5",
        "sql_valid": True,
        "results": "symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
        "explanation": "INDIGO leads with ROE of 1.53",
        "approved": True,
        "human_feedback": "",
        "error": None,
        "summary": "",
    }
    result = summarizer_node(state)
    assert "summary" in result


def test_summarizer_summary_is_non_empty():
    state: AgentState = {
        "user_query": "Give me top 5 stocks by ROE",
        "table_schema": "stocks(symbol, sector, roe_ttm)",
        "structured_intent": {"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"},
        "needs_clarification": False,
        "clarification_question": "",
        "thought": "I need to find top 5 stocks by ROE.",
        "generated_sql": "SELECT symbol, sector, roe_ttm FROM stocks ORDER BY roe_ttm DESC LIMIT 5",
        "sql_valid": True,
        "results": "symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
        "explanation": "INDIGO leads with ROE of 1.53",
        "approved": True,
        "human_feedback": "",
        "error": None,
        "summary": "",
    }
    result = summarizer_node(state)
    assert len(result["summary"]) > 0


def test_summarizer_returns_only_summary_key():
    state: AgentState = {
        "user_query": "Give me top 5 stocks by ROE",
        "table_schema": "stocks(symbol, sector, roe_ttm)",
        "structured_intent": {"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"},
        "needs_clarification": False,
        "clarification_question": "",
        "thought": "I need to find top 5 stocks by ROE.",
        "generated_sql": "SELECT symbol, sector, roe_ttm FROM stocks ORDER BY roe_ttm DESC LIMIT 5",
        "sql_valid": True,
        "results": "symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
        "explanation": "INDIGO leads with ROE of 1.53",
        "approved": True,
        "human_feedback": "",
        "error": None,
        "summary": "",
    }
    result = summarizer_node(state)
    assert list(result.keys()) == ["summary"]
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
venv/bin/python -m pytest tests/test_agents.py::test_summarizer_returns_summary_key -v
```

Expected: `ImportError: cannot import name 'summarizer_node'`

- [ ] **Step 3: Implement Agent 3 stub**

Create `agents/summarizer.py`:

```python
from agents.state import AgentState


def summarizer_node(state: AgentState) -> dict:
    return {
        "summary": (
            "Based on the analysis of your stock database, here are the top 5 stocks "
            "by Return on Equity (ROE):\n\n"
            "1. INDIGO (Industrials) — ROE: 153%\n"
            "2. HINDZINC (Basic Materials) — ROE: 95%\n"
            "3. SCHNEIDER (Industrials) — ROE: 65%\n"
            "4. ASHOKA (Industrials) — ROE: 55%\n"
            "5. DIXON (Technology) — ROE: 46%\n\n"
            "INDIGO leads the list with an exceptional ROE of 153%, indicating highly "
            "efficient use of shareholder capital."
        )
    }
```

- [ ] **Step 4: Run all tests to confirm they pass**

```bash
venv/bin/python -m pytest tests/test_agents.py -v
```

Expected: 11 tests PASS

- [ ] **Step 5: Commit**

```bash
git add agents/summarizer.py tests/test_agents.py
git commit -m "feat: add Agent 3 summarizer stub"
```

---

### Task 5: StateGraph wiring + end-to-end run

**Files:**
- Create: `agents/graph.py`
- Create: `scripts/run_pipeline.py`
- Modify: `tests/test_agents.py`

**Interfaces:**
- Consumes: `query_understanding_node`, `text_to_sql_node`, `summarizer_node`, `AgentState`
- Produces: `run_pipeline(query: str) -> AgentState`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_agents.py`:

```python
from agents.graph import run_pipeline


def test_run_pipeline_returns_agent_state():
    result = run_pipeline("Give me top 5 stocks by ROE")
    assert isinstance(result, dict)


def test_run_pipeline_has_summary():
    result = run_pipeline("Give me top 5 stocks by ROE")
    assert "summary" in result
    assert len(result["summary"]) > 0


def test_run_pipeline_has_generated_sql():
    result = run_pipeline("Give me top 5 stocks by ROE")
    assert "generated_sql" in result
    assert result["generated_sql"].strip().upper().startswith("SELECT")


def test_run_pipeline_has_thought():
    result = run_pipeline("Give me top 5 stocks by ROE")
    assert "thought" in result
    assert len(result["thought"]) > 0


def test_run_pipeline_has_structured_intent():
    result = run_pipeline("Give me top 5 stocks by ROE")
    assert "structured_intent" in result
    assert result["structured_intent"]["metric"] == "roe_ttm"
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
venv/bin/python -m pytest tests/test_agents.py::test_run_pipeline_returns_agent_state -v
```

Expected: `ImportError: cannot import name 'run_pipeline'`

- [ ] **Step 3: Implement graph.py**

Create `agents/graph.py`:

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


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("query_understanding", query_understanding_node)
    graph.add_node("text_to_sql", text_to_sql_node)
    graph.add_node("summarizer", summarizer_node)

    graph.add_edge(START, "query_understanding")
    graph.add_edge("query_understanding", "text_to_sql")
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
    result = app.invoke(initial_state)
    return result
```

- [ ] **Step 4: Run all tests to confirm they pass**

```bash
venv/bin/python -m pytest tests/test_agents.py -v
```

Expected: 16 tests PASS

- [ ] **Step 5: Create run_pipeline.py CLI script**

Create `scripts/run_pipeline.py`:

```python
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.graph import run_pipeline

query = "Give me the top 5 stocks by ROE"
print(f"\n{'='*60}")
print(f"Query: {query}")
print(f"{'='*60}\n")

result = run_pipeline(query)

print(f"[Agent 1 — Query Understanding]")
print(f"  Intent: {result['structured_intent']}")
print(f"  Needs clarification: {result['needs_clarification']}\n")

print(f"[Agent 2 — Text-to-SQL]")
print(f"  Thought: {result['thought']}\n")
print(f"  SQL: {result['generated_sql']}\n")
print(f"  Results:\n{result['results']}\n")
print(f"  Explanation: {result['explanation']}\n")

print(f"[Agent 3 — Summarizer]")
print(f"  Summary:\n{result['summary']}\n")
print(f"{'='*60}")
print("Pipeline complete!")
```

- [ ] **Step 6: Run the CLI script end-to-end**

```bash
venv/bin/python scripts/run_pipeline.py
```

Expected: clean output showing all 3 agents' outputs in sequence

- [ ] **Step 7: Commit**

```bash
git add agents/graph.py scripts/run_pipeline.py tests/test_agents.py
git commit -m "feat: wire StateGraph and add run_pipeline end-to-end entry point"
```

---

## Phase 1 Done Checklist

- [ ] `venv/bin/python -m pytest tests/test_agents.py -v` — 16 tests green
- [ ] `venv/bin/python scripts/run_pipeline.py` — prints all 3 agent outputs cleanly
- [ ] All 5 files in `agents/` committed
- [ ] No LLM calls anywhere — stubs only
