# Phase 3: Agent 2 Real LLM Text-to-SQL Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the `text_to_sql_node` stub with a real Groq LLM that generates SQL from structured intent, validates safety, executes on SQLite, and retries once on failure.

**Architecture:** `text_to_sql_node` reads `structured_intent` from `AgentState`, calls Groq LLM with schema + intent to get a JSON response (`thought`, `sql`, `explanation`), checks that SQL starts with SELECT, executes on `data/stocksage.db`, and on failure retries once with the error message. A new `SQLOutput` Pydantic model enforces the LLM output shape.

**Tech Stack:** LangChain Groq (`llama-3.3-70b-versatile`), Pydantic v2, SQLite3, pytest, python-dotenv

## Global Constraints

- Model: `llama-3.3-70b-versatile`, temperature=0, `method="json_mode"`
- DB path: `data/stocksage.db` (relative to project root, i.e. where you run pytest from)
- Max retries: 1 (two total LLM calls maximum per query)
- Non-SELECT SQL is always rejected immediately, never retried
- `GROQ_API_KEY` loaded from `.env` via `python-dotenv`, never committed
- All unit tests mock the LLM — zero real API calls in unit tests
- Integration tests marked `@pytest.mark.integration`
- Commit messages: plain English, no `feat:`/`chore:` prefixes, no co-author lines

## File Map

- **Modify:** `agents/models.py` — add `SQLOutput` Pydantic model alongside existing `QueryIntent`
- **Modify:** `agents/text_to_sql.py` — replace stub with real LLM implementation
- **Modify:** `tests/test_agents.py` — replace stub tests with real unit + integration tests for Agent 2

---

### Task 1: Add `SQLOutput` Pydantic model

**Files:**
- Modify: `agents/models.py`
- Test: `tests/test_agents.py`

**Interfaces:**
- Produces: `SQLOutput` class with fields `thought: str`, `sql: str`, `explanation: str`

- [ ] **Step 1: Write the failing test**

Add this test to `tests/test_agents.py` (after the existing `QueryIntent` tests):

```python
from agents.models import QueryIntent, SQLOutput

def test_sql_output_valid_construction():
    output = SQLOutput(
        thought="I need to query the stocks table ordered by roe_ttm descending.",
        sql="SELECT symbol, sector, roe_ttm FROM stocks ORDER BY roe_ttm DESC LIMIT 5",
        explanation="Returns top 5 stocks by trailing twelve month ROE.",
    )
    assert output.thought != ""
    assert output.sql.strip().upper().startswith("SELECT")
    assert output.explanation != ""


def test_sql_output_all_fields_are_strings():
    output = SQLOutput(
        thought="reasoning here",
        sql="SELECT symbol FROM stocks LIMIT 1",
        explanation="explanation here",
    )
    assert isinstance(output.thought, str)
    assert isinstance(output.sql, str)
    assert isinstance(output.explanation, str)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
venv/bin/pytest tests/test_agents.py::test_sql_output_valid_construction -v
```

Expected: `ImportError` — `SQLOutput` not defined yet.

- [ ] **Step 3: Add `SQLOutput` to `agents/models.py`**

Append after the `QueryIntent` class (keep existing code untouched):

```python
class SQLOutput(BaseModel):
    thought: str = Field(description="Step-by-step reasoning before writing the SQL query")
    sql: str = Field(description="A valid SQLite SELECT statement only. Never use DROP, DELETE, UPDATE, or INSERT.")
    explanation: str = Field(description="Plain English explanation of what the SQL retrieves and why")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
venv/bin/pytest tests/test_agents.py::test_sql_output_valid_construction tests/test_agents.py::test_sql_output_all_fields_are_strings -v
```

Expected: both PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/models.py tests/test_agents.py
git commit -m "Add SQLOutput Pydantic model for Agent 2 LLM structured output"
```

---

### Task 2: SQL safety validator

**Files:**
- Modify: `agents/text_to_sql.py`
- Test: `tests/test_agents.py`

**Interfaces:**
- Produces: `_is_safe_sql(sql: str) -> bool` — returns True only if SQL starts with SELECT

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_agents.py`:

```python
from agents.text_to_sql import _is_safe_sql

def test_is_safe_sql_accepts_select():
    assert _is_safe_sql("SELECT symbol FROM stocks LIMIT 5") is True


def test_is_safe_sql_accepts_select_with_leading_whitespace():
    assert _is_safe_sql("  SELECT symbol FROM stocks") is True


def test_is_safe_sql_rejects_drop():
    assert _is_safe_sql("DROP TABLE stocks") is False


def test_is_safe_sql_rejects_delete():
    assert _is_safe_sql("DELETE FROM stocks WHERE 1=1") is False


def test_is_safe_sql_rejects_insert():
    assert _is_safe_sql("INSERT INTO stocks VALUES (1)") is False


def test_is_safe_sql_rejects_update():
    assert _is_safe_sql("UPDATE stocks SET roe_ttm = 0") is False
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
venv/bin/pytest tests/test_agents.py::test_is_safe_sql_accepts_select -v
```

Expected: `ImportError` — `_is_safe_sql` not defined yet.

- [ ] **Step 3: Replace the stub in `agents/text_to_sql.py` with the safety validator**

Replace the entire file content with:

```python
import os
import sqlite3
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AgentState
from agents.models import SQLOutput

load_dotenv()


def _is_safe_sql(sql: str) -> bool:
    first_word = sql.strip().split()[0].upper()
    return first_word == "SELECT"


def text_to_sql_node(state: AgentState) -> dict:
    # placeholder — will be implemented in Task 3
    return {
        "thought": "",
        "generated_sql": "",
        "sql_valid": False,
        "results": "",
        "explanation": "",
        "error": "not implemented yet",
    }
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
venv/bin/pytest tests/test_agents.py::test_is_safe_sql_accepts_select tests/test_agents.py::test_is_safe_sql_rejects_drop tests/test_agents.py::test_is_safe_sql_rejects_delete tests/test_agents.py::test_is_safe_sql_rejects_insert tests/test_agents.py::test_is_safe_sql_rejects_update tests/test_agents.py::test_is_safe_sql_accepts_select_with_leading_whitespace -v
```

Expected: all 6 PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/text_to_sql.py tests/test_agents.py
git commit -m "Add SQL safety validator that rejects non-SELECT statements"
```

---

### Task 3: Real LLM implementation with execution and retry

**Files:**
- Modify: `agents/text_to_sql.py`
- Test: `tests/test_agents.py`

**Interfaces:**
- Consumes: `state["structured_intent"]` dict with keys `metric` (str), `filter` (Optional[str]), `limit` (int), `time_period` (str)
- Consumes: `state["table_schema"]` str — passed through from AgentState
- Produces: `text_to_sql_node(state: AgentState) -> dict` with keys `thought`, `generated_sql`, `sql_valid`, `results`, `explanation`, `error`

- [ ] **Step 1: Write the failing unit tests**

First, ensure `import sqlite3` is at the top of `tests/test_agents.py` (add it after the existing imports if not present).

Add to `tests/test_agents.py`. These use a helper `_patch_sql_llm` similar to the existing `_patch_llm` for Agent 1:

```python
from agents.text_to_sql import text_to_sql_node, _is_safe_sql
from agents.models import SQLOutput

def _make_sql_output(sql="SELECT symbol, sector, roe_ttm FROM stocks ORDER BY roe_ttm DESC LIMIT 5") -> SQLOutput:
    return SQLOutput(
        thought="I need to rank stocks by roe_ttm from the stocks table.",
        sql=sql,
        explanation="Returns top 5 stocks by ROE.",
    )


def _patch_sql_llm(output: SQLOutput):
    """Patches ChatGroq in text_to_sql to return a fixed SQLOutput."""
    mock_groq = MagicMock()
    mock_groq.with_structured_output.return_value.invoke.return_value = output
    return patch("agents.text_to_sql.ChatGroq", return_value=mock_groq)


def test_text_to_sql_returns_required_keys():
    with _patch_sql_llm(_make_sql_output()):
        result = text_to_sql_node(_make_state(
            structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
        ))
    assert set(result.keys()) == {"thought", "generated_sql", "sql_valid", "results", "explanation", "error"}


def test_text_to_sql_sql_starts_with_select():
    with _patch_sql_llm(_make_sql_output()):
        result = text_to_sql_node(_make_state(
            structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
        ))
    assert result["generated_sql"].strip().upper().startswith("SELECT")


def test_text_to_sql_thought_is_non_empty():
    with _patch_sql_llm(_make_sql_output()):
        result = text_to_sql_node(_make_state(
            structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
        ))
    assert len(result["thought"]) > 0


def test_text_to_sql_sql_valid_is_true_on_success():
    with _patch_sql_llm(_make_sql_output()):
        result = text_to_sql_node(_make_state(
            structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
        ))
    assert result["sql_valid"] is True
    assert result["error"] is None


def test_text_to_sql_results_is_non_empty():
    with _patch_sql_llm(_make_sql_output()):
        result = text_to_sql_node(_make_state(
            structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
        ))
    assert len(result["results"]) > 0


def test_text_to_sql_rejects_non_select_sql():
    drop_output = _make_sql_output(sql="DROP TABLE stocks")
    with _patch_sql_llm(drop_output):
        result = text_to_sql_node(_make_state(
            structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
        ))
    assert result["sql_valid"] is False
    assert result["error"] is not None
    assert result["results"] == ""


def test_text_to_sql_retries_on_db_error():
    good_output = _make_sql_output()
    call_count = {"n": 0}

    def side_effect(messages):
        call_count["n"] += 1
        return good_output

    mock_groq = MagicMock()
    mock_groq.with_structured_output.return_value.invoke.side_effect = side_effect

    with patch("agents.text_to_sql.ChatGroq", return_value=mock_groq), \
         patch("agents.text_to_sql.sqlite3.connect") as mock_connect:
        mock_cursor = MagicMock()
        mock_cursor.fetchall.side_effect = [
            sqlite3.OperationalError("no such column: roe_ttm"),
            [("INDIGO", "Industrials", 1.53)],
        ]
        mock_cursor.description = [("symbol",), ("sector",), ("roe_ttm",)]
        mock_conn = MagicMock()
        mock_conn.execute.return_value = mock_cursor
        mock_connect.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)

        result = text_to_sql_node(_make_state(
            structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
        ))

    assert call_count["n"] == 2


def test_text_to_sql_sets_error_after_two_failures():
    bad_output = _make_sql_output(sql="SELECT nonexistent_col FROM stocks LIMIT 5")

    mock_groq = MagicMock()
    mock_groq.with_structured_output.return_value.invoke.return_value = bad_output

    with patch("agents.text_to_sql.ChatGroq", return_value=mock_groq), \
         patch("agents.text_to_sql.sqlite3.connect") as mock_connect:
        mock_cursor = MagicMock()
        mock_cursor.fetchall.side_effect = sqlite3.OperationalError("no such column: nonexistent_col")
        mock_cursor.description = []
        mock_conn = MagicMock()
        mock_conn.execute.return_value = mock_cursor
        mock_connect.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)

        result = text_to_sql_node(_make_state(
            structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
        ))

    assert result["sql_valid"] is False
    assert result["error"] is not None
    assert result["results"] == ""
```

Also add the integration test at the bottom of the file:

```python
@pytest.mark.integration
def test_text_to_sql_real_llm_top5_roe():
    """Calls real Groq API and real SQLite — requires GROQ_API_KEY in .env"""
    import os
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not set")

    result = text_to_sql_node(_make_state(
        structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
    ))

    assert result["sql_valid"] is True
    assert result["error"] is None
    assert "roe_ttm" in result["generated_sql"].lower()
    assert len(result["results"].strip().splitlines()) == 5
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
venv/bin/pytest tests/test_agents.py::test_text_to_sql_returns_required_keys -v
```

Expected: FAIL — current stub returns `"not implemented yet"` in error and wrong values.

- [ ] **Step 3: Implement `text_to_sql_node` in `agents/text_to_sql.py`**

Replace the entire file with:

```python
import os
import sqlite3
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AgentState
from agents.models import SQLOutput

load_dotenv()

SYSTEM_PROMPT = (
    "You are a SQL expert for a stock analysis database. "
    "Given a structured intent (metric, filter, limit, time_period), generate a valid SQLite SELECT statement.\n\n"
    "Database schema:\n"
    "Table 'stocks': columns = symbol, industry, sector, alpha, beta, current_price, net_profit, "
    "market_cap, roe_ttm, roce_ttm, roa_ttm, pe_ttm, pbv_ttm, roe_5y_avg, roce_5y_avg\n"
    "Table 'stock_metrics': columns = symbol, year, roa, roce, roe, pbv, pe, de\n"
    "Note: ROE/ROCE/ROA values are in decimal form (0.22 = 22%)\n"
    "Note: stock_metrics has one row per symbol per year (2021-2025)\n\n"
    "Rules:\n"
    "- If time_period is 'current', query the 'stocks' table using TTM columns (roe_ttm, roce_ttm, etc.)\n"
    "- If time_period is a year like '2023', query 'stock_metrics' table filtered by year = 2023 "
    "using columns roe, roce, roa, pbv, pe, de\n"
    "- Always apply the filter in the WHERE clause if provided\n"
    "- Always ORDER BY the metric DESC and LIMIT to the specified number\n"
    "- Only write SELECT statements. Never use DROP, DELETE, UPDATE, or INSERT.\n"
    "- Reason step by step before writing SQL\n\n"
    "Respond ONLY with a valid JSON object with these exact keys: "
    "thought (string), sql (string), explanation (string)."
)


def _build_llm() -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )


def _is_safe_sql(sql: str) -> bool:
    first_word = sql.strip().split()[0].upper()
    return first_word == "SELECT"


def _format_rows(cursor) -> str:
    cols = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    return "\n".join(
        ", ".join(f"{col}={val}" for col, val in zip(cols, row))
        for row in rows
    )


def _execute_sql(sql: str) -> str:
    with sqlite3.connect("data/stocksage.db") as conn:
        cursor = conn.execute(sql)
        return _format_rows(cursor)


def _call_llm(llm: ChatGroq, user_message: str) -> SQLOutput:
    structured_llm = llm.with_structured_output(SQLOutput, method="json_mode")
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]
    return structured_llm.invoke(messages)


def text_to_sql_node(state: AgentState) -> dict:
    intent = state["structured_intent"]
    user_message = (
        f"Structured intent:\n"
        f"  metric: {intent.get('metric')}\n"
        f"  filter: {intent.get('filter')}\n"
        f"  limit: {intent.get('limit')}\n"
        f"  time_period: {intent.get('time_period')}\n\n"
        f"Generate the SQL SELECT statement."
    )

    llm = _build_llm()
    output: SQLOutput = _call_llm(llm, user_message)

    if not _is_safe_sql(output.sql):
        return {
            "thought": output.thought,
            "generated_sql": output.sql,
            "sql_valid": False,
            "results": "",
            "explanation": output.explanation,
            "error": f"Rejected: SQL must start with SELECT, got: {output.sql.split()[0]}",
        }

    try:
        results = _execute_sql(output.sql)
        return {
            "thought": output.thought,
            "generated_sql": output.sql,
            "sql_valid": True,
            "results": results,
            "explanation": output.explanation,
            "error": None,
        }
    except sqlite3.OperationalError as e:
        retry_message = (
            f"{user_message}\n\n"
            f"Previous attempt failed:\n"
            f"SQL: {output.sql}\n"
            f"Error: {e}\n\n"
            f"Please fix the SQL and try again."
        )
        retry_output: SQLOutput = _call_llm(llm, retry_message)

        if not _is_safe_sql(retry_output.sql):
            return {
                "thought": retry_output.thought,
                "generated_sql": retry_output.sql,
                "sql_valid": False,
                "results": "",
                "explanation": retry_output.explanation,
                "error": f"Retry rejected: SQL must start with SELECT",
            }

        try:
            results = _execute_sql(retry_output.sql)
            return {
                "thought": retry_output.thought,
                "generated_sql": retry_output.sql,
                "sql_valid": True,
                "results": results,
                "explanation": retry_output.explanation,
                "error": None,
            }
        except sqlite3.OperationalError as retry_err:
            return {
                "thought": retry_output.thought,
                "generated_sql": retry_output.sql,
                "sql_valid": False,
                "results": "",
                "explanation": retry_output.explanation,
                "error": str(retry_err),
            }
```

- [ ] **Step 4: Run all unit tests**

```bash
venv/bin/pytest tests/test_agents.py -v --ignore-glob="*integration*" -m "not integration"
```

Expected: all unit tests PASS. Fix any failures before proceeding.

- [ ] **Step 5: Run the full test suite**

```bash
venv/bin/pytest tests/ -m "not integration" -v
```

Expected: all tests PASS (should be 30+ tests).

- [ ] **Step 6: Commit**

```bash
git add agents/text_to_sql.py tests/test_agents.py
git commit -m "Replace Agent 2 stub with real Groq LLM, SQL safety validator, SQLite execution and 1-retry self-correction"
```

---

### Task 4: Smoke test with manual script

**Files:**
- Modify: `scripts/test_agents_output.py` — update Agent 2 section label from "(Stub)" to "(Real LLM)"

**Interfaces:**
- Consumes: `text_to_sql_node` from `agents/text_to_sql`

- [ ] **Step 1: Update the label in `scripts/test_agents_output.py`**

Find line:
```python
print("AGENT 2 — Text-to-SQL (Stub)")
```

Replace with:
```python
print("AGENT 2 — Text-to-SQL (Real LLM)")
```

- [ ] **Step 2: Run the manual smoke test**

```bash
venv/bin/python scripts/test_agents_output.py
```

Expected output (Agent 2 section):
```
============================================================
AGENT 2 — Text-to-SQL (Real LLM)
============================================================
Input structured_intent: {'metric': 'roe_ttm', 'filter': "sector = 'Technology'", 'limit': 5, 'time_period': 'current'}

Raw output dict:
  thought: '...' (non-empty reasoning string)
  generated_sql: 'SELECT symbol, sector, roe_ttm FROM stocks WHERE sector = 'Technology' ORDER BY roe_ttm DESC LIMIT 5'
  sql_valid: True
  results: 'symbol=..., sector=Technology, roe_ttm=...' (5 rows)
  explanation: '...' (non-empty)
  error: None
```

- [ ] **Step 3: Run integration test**

```bash
venv/bin/pytest tests/test_agents.py::test_text_to_sql_real_llm_top5_roe -v -m integration
```

Expected: PASS with real DB rows.

- [ ] **Step 4: Commit**

```bash
git add scripts/test_agents_output.py
git commit -m "Update smoke test script to reflect Agent 2 is now real LLM"
```
