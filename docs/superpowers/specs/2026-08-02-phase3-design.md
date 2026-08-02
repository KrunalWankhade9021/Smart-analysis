# Phase 3: Agent 2 Real LLM — Text-to-SQL Design Spec

## Goal

Replace the `text_to_sql_node` stub with a real Groq LLM that reads `structured_intent` from `AgentState`, generates a SQL SELECT statement using ReAct-style reasoning, validates it for safety, executes it on the SQLite database, and retries once on failure.

## Architecture

`text_to_sql_node` in `agents/text_to_sql.py` calls the Groq LLM with the schema and structured intent, receives a JSON response containing a thought, SQL, and explanation, validates and executes the SQL, and returns results into `AgentState`. On execution failure, it calls the LLM once more with the error message appended. A new `SQLOutput` Pydantic model in `agents/models.py` enforces the LLM output shape.

**Tech Stack:** LangChain Groq (`llama-3.3-70b-versatile`), Pydantic v2, SQLite3, pytest

---

## Components

### 1. `SQLOutput` Pydantic Model (`agents/models.py`)

New model added alongside `QueryIntent`:

```python
class SQLOutput(BaseModel):
    thought: str = Field(description="Step-by-step reasoning before writing SQL")
    sql: str = Field(description="A valid SQLite SELECT statement only")
    explanation: str = Field(description="Plain English explanation of what the SQL retrieves")
```

No validators needed — all fields are strings. The `sql` field is validated separately in Python (not by Pydantic) for safety.

---

### 2. SQL Safety Validator

A standalone function `_is_safe_sql(sql: str) -> bool` in `agents/text_to_sql.py`:

```python
def _is_safe_sql(sql: str) -> bool:
    first_word = sql.strip().split()[0].upper()
    return first_word == "SELECT"
```

Any SQL that does not start with `SELECT` is rejected immediately. `sql_valid` is set to `False` and no DB execution occurs.

---

### 3. LLM System Prompt

The system prompt instructs the LLM to:
- Read the structured intent (metric, filter, limit, time_period)
- Reason step-by-step about which table to query (`stocks` for TTM metrics, `stock_metrics` for year-specific)
- Write a single valid SQLite SELECT statement
- Never use DROP, DELETE, UPDATE, INSERT
- Respond ONLY with a JSON object with keys: `thought`, `sql`, `explanation`

Key routing rule the LLM must follow:
- `time_period == "current"` → query `stocks` table (has `roe_ttm`, `roce_ttm`, etc.)
- `time_period` is a year (e.g. `"2023"`) → query `stock_metrics` table (has `year`, `roe`, `roce`, etc.)

---

### 4. Execution + Retry Loop

```
Step 1: Call LLM → get SQLOutput (thought, sql, explanation)
Step 2: Safety check → if not SELECT, return error immediately (no retry)
Step 3: Execute SQL on data/stocksage.db
  → Success: format rows as newline-separated string, return results
  → Failure: go to Step 4
Step 4 (retry): Call LLM again with original prompt + failed SQL + SQLite error message
Step 5: Safety check + execute again
  → Success: return results
  → Failure: set error in state, return results=""
```

Safety violation (non-SELECT) does NOT trigger a retry — it is treated as a hard failure.

---

### 5. Result Formatting

Rows from `sqlite3` cursor are formatted as:

```
symbol=INDIGO, sector=Industrials, roe_ttm=1.53
symbol=HINDZINC, sector=Basic Materials, roe_ttm=0.95
```

Each row on its own line, `key=value` pairs comma-separated. This format is what Agent 3 (summarizer) reads.

---

### 6. `AgentState` fields written by Agent 2

| Field | Type | Value |
|---|---|---|
| `thought` | str | LLM reasoning text |
| `generated_sql` | str | Final SQL used (corrected if retry happened) |
| `sql_valid` | bool | True if SQL passed safety check and executed successfully |
| `results` | str | Formatted row string or empty string on failure |
| `explanation` | str | Plain English description from LLM |
| `error` | Optional[str] | SQLite error message or safety rejection message, else None |

---

## Testing

### Unit Tests (mocked LLM)

- `test_text_to_sql_returns_required_keys` — output dict has all 6 keys
- `test_text_to_sql_sql_starts_with_select` — `generated_sql` starts with SELECT
- `test_text_to_sql_thought_is_non_empty` — `thought` is a non-empty string
- `test_text_to_sql_results_is_non_empty` — `results` has at least one row
- `test_text_to_sql_sql_valid_is_true_on_success` — `sql_valid` is True
- `test_text_to_sql_rejects_non_select_sql` — mocked LLM returns DROP TABLE; expect `sql_valid=False`, `error` is set, no DB call
- `test_text_to_sql_retries_on_db_error` — first execute raises sqlite3.OperationalError, LLM is called twice, second SQL succeeds
- `test_text_to_sql_sets_error_after_two_failures` — both attempts fail; `error` is set, `results=""`, `sql_valid=False`

### Integration Test (real Groq + real SQLite)

- `test_text_to_sql_real_llm_top5_roe` — passes real structured intent for top 5 by ROE, asserts `sql_valid=True`, `results` has 5 rows, `generated_sql` contains `roe_ttm`

---

## Global Constraints

- Model: `llama-3.3-70b-versatile`, temperature=0, `method="json_mode"`
- DB path: `data/stocksage.db` (relative to project root)
- Max retries: 1 (two total LLM calls maximum)
- Non-SELECT SQL is always rejected, never retried
- `GROQ_API_KEY` loaded from `.env` via `python-dotenv`
- All unit tests mock the LLM — no real API calls in unit tests
- Integration tests marked `@pytest.mark.integration`
