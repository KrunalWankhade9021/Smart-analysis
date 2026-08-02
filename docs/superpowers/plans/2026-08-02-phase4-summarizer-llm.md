# Phase 4: Agent 3 Real LLM Summarizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the `summarizer_node` stub with a real Groq LLM that reads actual DB results, handles edge cases (failed SQL, empty results, empty LLM response), translates column names to human labels, and converts decimals to percentages.

**Architecture:** `summarizer_node` validates state first (two guards before any LLM call), then calls Groq with the actual results + explanation + intent, and falls back to raw results if the LLM returns empty. A new `SummaryOutput` Pydantic model enforces the output shape.

**Tech Stack:** LangChain Groq (`llama-3.3-70b-versatile`), Pydantic v2, pytest, python-dotenv

## Global Constraints

- Model: `llama-3.3-70b-versatile`, temperature=0, `method="json_mode"`
- Max LLM calls: 1 per invocation (no retry)
- Guards run before any LLM call — never waste an API call on bad input
- `GROQ_API_KEY` loaded from `.env` via `python-dotenv`, never committed
- All unit tests mock the LLM — zero real API calls in unit tests
- Integration tests marked `@pytest.mark.integration`
- Commit messages: plain English, no prefixes, no co-author lines

## File Map

- **Modify:** `agents/models.py` — add `SummaryOutput` Pydantic model
- **Modify:** `agents/summarizer.py` — replace stub with real LLM implementation
- **Modify:** `tests/test_agents.py` — replace stub tests with full unit + integration tests

---

### Task 1: Add `SummaryOutput` Pydantic model

**Files:**
- Modify: `agents/models.py`
- Test: `tests/test_agents.py`

**Interfaces:**
- Produces: `SummaryOutput` class with field `summary: str`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_agents.py` imports:
```python
from agents.models import QueryIntent, SQLOutput, SummaryOutput
```

Add after the `test_sql_output_all_fields_are_strings` test:

```python
# ── SummaryOutput Pydantic model ──────────────────────────────────────────────

def test_summary_output_valid_construction():
    output = SummaryOutput(summary="INDIGO leads with ROE of 153%.")
    assert isinstance(output.summary, str)
    assert len(output.summary) > 0


def test_summary_output_empty_string_allowed():
    output = SummaryOutput(summary="")
    assert output.summary == ""
```

- [ ] **Step 2: Run test to verify it fails**

```bash
venv/bin/pytest tests/test_agents.py::test_summary_output_valid_construction -v
```

Expected: `ImportError` — `SummaryOutput` not defined yet.

- [ ] **Step 3: Add `SummaryOutput` to `agents/models.py`**

Append after the `SQLOutput` class:

```python
class SummaryOutput(BaseModel):
    summary: str = Field(description="A concise human-readable summary of the stock analysis results, under 150 words")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
venv/bin/pytest tests/test_agents.py::test_summary_output_valid_construction tests/test_agents.py::test_summary_output_empty_string_allowed -v
```

Expected: both PASS.

- [ ] **Step 5: Commit**

```bash
git add agents/models.py tests/test_agents.py
git commit -m "Add SummaryOutput Pydantic model for Agent 3 LLM structured output"
```

---

### Task 2: Edge case guards + real LLM implementation

**Files:**
- Modify: `agents/summarizer.py`
- Test: `tests/test_agents.py`

**Interfaces:**
- Consumes: `state["sql_valid"]` bool, `state["results"]` str, `state["explanation"]` str, `state["structured_intent"]` dict, `state["error"]` Optional[str]
- Produces: `summarizer_node(state: AgentState) -> dict` with single key `summary`

- [ ] **Step 1: Write the failing unit tests**

Replace the existing Agent 3 stub tests in `tests/test_agents.py`. Find the section:

```python
# ── Agent 3: Summarizer (stub) ────────────────────────────────────────────────
```

Replace everything from that comment down to (but not including) the `# ── Full pipeline` comment with:

```python
# ── Agent 3: Summarizer (real LLM) ───────────────────────────────────────────

def _make_summary_output(text="INDIGO leads with ROE of 153%.") -> SummaryOutput:
    return SummaryOutput(summary=text)


def _patch_summarizer_llm(output: SummaryOutput):
    """Patches ChatGroq in summarizer to return a fixed SummaryOutput."""
    mock_groq = MagicMock()
    mock_groq.with_structured_output.return_value.invoke.return_value = output
    return patch("agents.summarizer.ChatGroq", return_value=mock_groq)


def test_summarizer_returns_summary_key():
    with _patch_summarizer_llm(_make_summary_output()):
        result = summarizer_node(_make_state(
            sql_valid=True,
            results="symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
            explanation="Top stocks by ROE.",
        ))
    assert "summary" in result


def test_summarizer_returns_only_summary_key():
    with _patch_summarizer_llm(_make_summary_output()):
        result = summarizer_node(_make_state(
            sql_valid=True,
            results="symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
            explanation="Top stocks by ROE.",
        ))
    assert list(result.keys()) == ["summary"]


def test_summarizer_summary_is_non_empty():
    with _patch_summarizer_llm(_make_summary_output()):
        result = summarizer_node(_make_state(
            sql_valid=True,
            results="symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
            explanation="Top stocks by ROE.",
        ))
    assert len(result["summary"]) > 0


def test_summarizer_skips_llm_when_sql_invalid():
    with patch("agents.summarizer.ChatGroq") as mock_groq_cls:
        result = summarizer_node(_make_state(
            sql_valid=False,
            error="no such column: bad_col",
            results="",
        ))
    mock_groq_cls.assert_not_called()
    assert "bad_col" in result["summary"]


def test_summarizer_skips_llm_when_results_empty():
    with patch("agents.summarizer.ChatGroq") as mock_groq_cls:
        result = summarizer_node(_make_state(
            sql_valid=True,
            results="",
            explanation="",
        ))
    mock_groq_cls.assert_not_called()
    assert "No stocks matched" in result["summary"]


def test_summarizer_uses_error_message_when_sql_invalid():
    result = summarizer_node(_make_state(
        sql_valid=False,
        error="table stocks_bad does not exist",
        results="",
    ))
    assert "stocks_bad does not exist" in result["summary"]


def test_summarizer_fallback_on_empty_llm_response():
    with _patch_summarizer_llm(_make_summary_output(text="")):
        result = summarizer_node(_make_state(
            sql_valid=True,
            results="symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
            explanation="Top stocks by ROE.",
        ))
    assert "INDIGO" in result["summary"]


def test_summarizer_calls_llm_when_state_is_valid():
    with patch("agents.summarizer.ChatGroq") as mock_groq_cls:
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.return_value = _make_summary_output()
        mock_groq_cls.return_value = mock_llm

        summarizer_node(_make_state(
            sql_valid=True,
            results="symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
            explanation="Top stocks by ROE.",
        ))

    mock_groq_cls.assert_called_once()
```

Also add the integration test at the bottom of the file (after the existing integration tests):

```python
@pytest.mark.integration
def test_summarizer_real_llm_produces_summary():
    """Calls real Groq API — requires GROQ_API_KEY in .env"""
    import os
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not set")

    result = summarizer_node(_make_state(
        sql_valid=True,
        structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"},
        results=(
            "symbol=INDIGO, sector=Industrials, roe_ttm=1.53\n"
            "symbol=HINDZINC, sector=Basic Materials, roe_ttm=0.95\n"
            "symbol=SCHNEIDER, sector=Industrials, roe_ttm=0.65\n"
            "symbol=ASHOKA, sector=Industrials, roe_ttm=0.55\n"
            "symbol=DIXON, sector=Technology, roe_ttm=0.46"
        ),
        explanation="Top 5 stocks by Return on Equity (TTM).",
    ))

    assert len(result["summary"]) > 0
    assert "roe_ttm" not in result["summary"].lower()
    assert any(sym in result["summary"] for sym in ["INDIGO", "HINDZINC", "SCHNEIDER", "ASHOKA", "DIXON"])
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
venv/bin/pytest tests/test_agents.py::test_summarizer_skips_llm_when_sql_invalid -v
```

Expected: FAIL — current stub doesn't check `sql_valid`.

- [ ] **Step 3: Implement `summarizer_node` in `agents/summarizer.py`**

Replace the entire file with:

```python
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AgentState
from agents.models import SummaryOutput

load_dotenv()

SYSTEM_PROMPT = (
    "You are a stock analysis assistant. Your job is to summarize stock data results "
    "in clear, concise language for a non-technical user.\n\n"
    "Column name translations — always use the human label, never the raw column name:\n"
    "  roe_ttm or roe → Return on Equity (ROE)\n"
    "  roce_ttm or roce → Return on Capital Employed (ROCE)\n"
    "  roa_ttm or roa → Return on Assets (ROA)\n"
    "  pe_ttm or pe → Price-to-Earnings (P/E)\n"
    "  pbv_ttm or pbv → Price-to-Book (P/B)\n"
    "  beta → Beta\n"
    "  market_cap → Market Cap\n"
    "  current_price → Current Price\n\n"
    "Formatting rules:\n"
    "- Multiply ROE, ROCE, ROA values by 100 and display as percentage (0.46 → 46%)\n"
    "- Round all numbers to 2 decimal places\n"
    "- Address the user directly: 'Here are the top N stocks by...'\n"
    "- List each stock on its own line with rank number\n"
    "- Add one sentence insight about the top stock\n"
    "- Keep the entire response under 150 words\n"
    "- Never mention column names like roe_ttm, pe_ttm etc in the output\n\n"
    "Respond ONLY with a valid JSON object with this exact key: summary (string)."
)


def _build_llm() -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )


def summarizer_node(state: AgentState) -> dict:
    if not state.get("sql_valid"):
        error = state.get("error") or "unknown error"
        return {"summary": f"I wasn't able to retrieve data for your query. Error: {error}"}

    if not state.get("results", "").strip():
        return {"summary": "No stocks matched your query criteria."}

    intent = state.get("structured_intent", {})
    user_message = (
        f"User query intent:\n"
        f"  metric: {intent.get('metric')}\n"
        f"  filter: {intent.get('filter')}\n"
        f"  limit: {intent.get('limit')}\n"
        f"  time_period: {intent.get('time_period')}\n\n"
        f"SQL explanation: {state.get('explanation', '')}\n\n"
        f"Results from database:\n{state['results']}\n\n"
        f"Write a concise summary of these results for the user."
    )

    llm = _build_llm()
    structured_llm = llm.with_structured_output(SummaryOutput, method="json_mode")
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]
    output: SummaryOutput = structured_llm.invoke(messages)

    if not output.summary.strip():
        lines = state["results"].strip().splitlines()
        return {"summary": f"Results ({len(lines)} stocks found):\n" + state["results"]}

    return {"summary": output.summary}
```

- [ ] **Step 4: Run all unit tests**

```bash
venv/bin/pytest tests/test_agents.py -m "not integration" -v
```

Expected: all unit tests PASS.

- [ ] **Step 5: Run full test suite**

```bash
venv/bin/pytest tests/ -m "not integration" -v
```

Expected: all tests PASS (should be 45+ tests).

- [ ] **Step 6: Commit**

```bash
git add agents/summarizer.py tests/test_agents.py
git commit -m "Replace Agent 3 stub with real Groq LLM summarizer with edge case guards and metric name translation"
```

---

### Task 3: Smoke test

**Files:**
- Modify: `scripts/test_agents_output.py` — update Agent 3 label from "(Stub)" to "(Real LLM)"

- [ ] **Step 1: Update the label**

Find:
```python
print("AGENT 3 — Summarizer (Stub)")
```

Replace with:
```python
print("AGENT 3 — Summarizer (Real LLM)")
```

- [ ] **Step 2: Run the smoke test**

```bash
venv/bin/python scripts/test_agents_output.py
```

Expected for Query 1 (top 5 technology stocks by ROE):
- Agent 3 summary should mention "Return on Equity" not "roe_ttm"
- Should list stocks with percentage values (e.g. "46%" not "0.46")
- Should NOT mention INDIGO/Industrials (those are not tech sector stocks)

Expected for Query 3 (good stocks — ambiguous):
- Agent 3 is skipped, clarification message shown

- [ ] **Step 3: Run integration test**

```bash
venv/bin/pytest tests/test_agents.py::test_summarizer_real_llm_produces_summary -v -m integration
```

Expected: PASS — summary is non-empty, no raw column names.

- [ ] **Step 4: Commit**

```bash
git add scripts/test_agents_output.py
git commit -m "Update smoke test script to reflect Agent 3 is now real LLM"
```
