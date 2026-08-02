# Phase 4: Agent 3 Real LLM — Summarizer Design Spec

## Goal

Replace the `summarizer_node` stub with a real Groq LLM that reads actual DB results from `AgentState`, handles all edge cases (failed SQL, empty results, empty LLM response), and returns a clean human-readable summary with metric names translated and decimal values converted to percentages.

## Architecture

`summarizer_node` in `agents/summarizer.py` first validates the incoming state — if `sql_valid` is False or `results` is empty, it returns a meaningful message without calling the LLM. Otherwise it calls Groq with the actual DB rows, explanation, and structured intent. A new `SummaryOutput` Pydantic model enforces the LLM output shape. If the LLM returns an empty summary, the node falls back to a plain-text reconstruction from raw results.

**Tech Stack:** LangChain Groq (`llama-3.3-70b-versatile`), Pydantic v2, pytest, python-dotenv

---

## Components

### 1. `SummaryOutput` Pydantic Model (`agents/models.py`)

```python
class SummaryOutput(BaseModel):
    summary: str = Field(description="A concise human-readable summary of the stock analysis results, under 150 words")
```

Single field — the summarizer's only job is to produce prose.

---

### 2. Edge Case Guards (before any LLM call)

**Guard 1 — Agent 2 failed:**
```python
if not state.get("sql_valid"):
    error = state.get("error") or "unknown error"
    return {"summary": f"I wasn't able to retrieve data for your query. Error: {error}"}
```

**Guard 2 — Zero rows returned:**
```python
if not state.get("results", "").strip():
    return {"summary": "No stocks matched your query criteria."}
```

Both guards return immediately — no API call, no hallucination risk.

---

### 3. System Prompt

The prompt instructs the LLM to:
- Address the user directly ("Here are the top N stocks by...")
- Translate column names to human labels:
  - `roe_ttm` or `roe` → Return on Equity (ROE)
  - `roce_ttm` or `roce` → Return on Capital Employed (ROCE)
  - `roa_ttm` or `roa` → Return on Assets (ROA)
  - `pe_ttm` or `pe` → Price-to-Earnings (P/E)
  - `pbv_ttm` or `pbv` → Price-to-Book (P/B)
  - `beta` → Beta
  - `market_cap` → Market Cap
- Multiply ROE, ROCE, ROA values by 100 and show as percentage (0.46 → 46%)
- Highlight the top stock with a one-line insight
- Keep response under 150 words
- Respond ONLY with a JSON object with key: `summary` (string)

---

### 4. Fallback for Empty LLM Response

After the LLM call:
```python
if not output.summary.strip():
    lines = state["results"].strip().splitlines()
    return {"summary": f"Results ({len(lines)} stocks found):\n" + state["results"]}
```

This ensures the user always sees something useful even if the LLM returns blank.

---

### 5. `AgentState` fields read by Agent 3

| Field | Used for |
|---|---|
| `sql_valid` | Guard 1 — skip LLM if False |
| `results` | Guard 2 + passed to LLM as the actual data |
| `explanation` | Passed to LLM as context for what the SQL retrieved |
| `structured_intent` | Passed to LLM so it knows the metric and filter |
| `error` | Included in the Guard 1 message |

### 6. `AgentState` fields written by Agent 3

| Field | Value |
|---|---|
| `summary` | Human-readable answer or error/empty message |

---

## Testing

### Unit Tests (mocked LLM)

- `test_summarizer_returns_summary_key` — output dict has `summary` key
- `test_summarizer_summary_is_non_empty` — summary string is non-empty
- `test_summarizer_returns_only_summary_key` — output dict has exactly one key
- `test_summarizer_skips_llm_when_sql_invalid` — `sql_valid=False` returns error message without calling LLM
- `test_summarizer_skips_llm_when_results_empty` — `results=""` returns "No stocks matched" without calling LLM
- `test_summarizer_uses_error_message_when_sql_invalid` — error text from state appears in summary
- `test_summarizer_fallback_on_empty_llm_response` — LLM returns empty string, fallback uses raw results
- `test_summarizer_calls_llm_when_state_is_valid` — LLM is called exactly once when state is valid

### Integration Test (real Groq)

- `test_summarizer_real_llm_produces_summary` — passes real results string, asserts summary is non-empty and does not contain raw column names like `roe_ttm`

---

## Global Constraints

- Model: `llama-3.3-70b-versatile`, temperature=0, `method="json_mode"`
- Max LLM calls: 1 (no retry — a bad summary is not a hard failure)
- Guards run before any LLM call — never waste an API call on bad input
- `GROQ_API_KEY` loaded from `.env` via `python-dotenv`, never committed
- All unit tests mock the LLM
- Integration tests marked `@pytest.mark.integration`
- Commit messages: plain English, no prefixes, no co-author lines
