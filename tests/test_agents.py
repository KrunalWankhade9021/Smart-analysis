import pytest
import sqlite3
from unittest.mock import patch, MagicMock

from agents.state import AgentState
from agents.models import QueryIntent, SQLOutput, SummaryOutput
from agents.query_understanding import query_understanding_node
from agents.text_to_sql import text_to_sql_node, _is_safe_sql
from agents.summarizer import summarizer_node
from agents.graph import run_pipeline, ask_clarification_node


# ── Shared helpers ────────────────────────────────────────────────────────────

def _make_state(**overrides) -> AgentState:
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


def _mock_clear_intent() -> QueryIntent:
    return QueryIntent(
        metric="roe_ttm", filter=None, limit=5, time_period="current",
        sort_order="DESC", needs_clarification=False, clarification_question="",
    )


def _patch_llm(intent: QueryIntent):
    """Context manager that patches ChatGroq to return a fixed QueryIntent."""
    mock_groq = MagicMock()
    mock_groq.with_structured_output.return_value.invoke.return_value = intent
    return patch("agents.query_understanding.ChatGroq", return_value=mock_groq)


# ── AgentState schema ─────────────────────────────────────────────────────────

def test_agent_state_is_typed_dict():
    state = _make_state()
    assert state["user_query"] == "Give me top 5 stocks by ROE"
    assert state["error"] is None


def test_agent_state_has_all_required_keys():
    required_keys = {
        "user_query", "table_schema", "structured_intent",
        "needs_clarification", "clarification_question",
        "thought", "generated_sql", "sql_valid",
        "results", "explanation", "approved",
        "human_feedback", "error", "summary",
    }
    assert required_keys == set(AgentState.__annotations__.keys())


# ── QueryIntent Pydantic model ────────────────────────────────────────────────

def test_query_intent_valid_construction():
    intent = _mock_clear_intent()
    assert intent.metric == "roe_ttm"
    assert intent.limit == 5
    assert intent.needs_clarification is False


def test_query_intent_with_filter():
    intent = QueryIntent(
        metric="beta", filter="sector = 'Technology'", limit=10, time_period="current",
        needs_clarification=False, clarification_question="",
    )
    assert intent.filter == "sector = 'Technology'"


def test_query_intent_clarification_mode():
    intent = QueryIntent(
        metric="", filter=None, limit=5, time_period="current",
        needs_clarification=True,
        clarification_question="What metric would you like to rank by — ROE, P/E, or Beta?",
    )
    assert intent.needs_clarification is True
    assert len(intent.clarification_question) > 0


# ── SQLOutput Pydantic model ──────────────────────────────────────────────────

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


# ── Agent 1: Query Understanding (mocked LLM) ─────────────────────────────────

def test_query_understanding_returns_required_keys():
    with _patch_llm(_mock_clear_intent()):
        result = query_understanding_node(_make_state())
    assert "structured_intent" in result
    assert "needs_clarification" in result
    assert "clarification_question" in result


def test_query_understanding_returns_only_its_fields():
    with _patch_llm(_mock_clear_intent()):
        result = query_understanding_node(_make_state())
    assert set(result.keys()) == {"structured_intent", "needs_clarification", "clarification_question"}


def test_query_understanding_structured_intent_has_all_fields():
    with _patch_llm(_mock_clear_intent()):
        result = query_understanding_node(_make_state())
    intent = result["structured_intent"]
    assert "metric" in intent
    assert "filter" in intent
    assert "limit" in intent
    assert "time_period" in intent
    assert "sort_order" in intent


def test_query_understanding_sort_order_defaults_to_desc():
    with _patch_llm(_mock_clear_intent()):
        result = query_understanding_node(_make_state())
    assert result["structured_intent"]["sort_order"] == "DESC"


def test_query_understanding_sort_order_asc_for_lowest():
    asc_intent = QueryIntent(
        metric="pe_ttm", filter=None, limit=5, time_period="current",
        sort_order="ASC", needs_clarification=False, clarification_question="",
    )
    with _patch_llm(asc_intent):
        result = query_understanding_node(_make_state(user_query="show me stocks with lowest PE ratio"))
    assert result["structured_intent"]["sort_order"] == "ASC"


def test_query_understanding_flags_year_out_of_range():
    out_of_range = QueryIntent(
        metric="roe", filter=None, limit=5, time_period="2019",
        sort_order="DESC", needs_clarification=True,
        clarification_question="Our database only has data from 2021 to 2025. Which year would you like?",
    )
    with _patch_llm(out_of_range):
        result = query_understanding_node(_make_state(user_query="give me ROE data for 2019"))
    assert result["needs_clarification"] is True
    assert "2021" in result["clarification_question"]


def test_query_understanding_flags_multi_year_request():
    multi_year = QueryIntent(
        metric="roe_ttm", filter=None, limit=5, time_period="current",
        sort_order="DESC", needs_clarification=True,
        clarification_question="Our database only has data from 2021 to 2025 (5 years). Would you like the 5-year average (roe_5y_avg) instead?",
    )
    with _patch_llm(multi_year):
        result = query_understanding_node(_make_state(user_query="top stocks by last 7 year avg ROE"))
    assert result["needs_clarification"] is True
    assert "5" in result["clarification_question"]


def test_query_understanding_flags_unavailable_metric():
    unavailable = QueryIntent(
        metric="", filter=None, limit=5, time_period="current",
        sort_order="DESC", needs_clarification=True,
        clarification_question="We don't have dividend yield data. Available metrics include ROE, ROCE, P/E, Beta.",
    )
    with _patch_llm(unavailable):
        result = query_understanding_node(_make_state(user_query="show me stocks with highest dividend yield"))
    assert result["needs_clarification"] is True
    assert len(result["clarification_question"]) > 0


def test_query_understanding_flags_multiple_metrics():
    multi_metric = QueryIntent(
        metric="", filter=None, limit=5, time_period="current",
        sort_order="DESC", needs_clarification=True,
        clarification_question="Which metric should I rank by first — ROE or P/E?",
    )
    with _patch_llm(multi_metric):
        result = query_understanding_node(_make_state(user_query="stocks with high ROE and low PE"))
    assert result["needs_clarification"] is True


def test_query_understanding_clear_query_no_clarification():
    with _patch_llm(_mock_clear_intent()):
        result = query_understanding_node(_make_state())
    assert result["needs_clarification"] is False
    assert result["structured_intent"]["metric"] == "roe_ttm"
    assert result["structured_intent"]["limit"] == 5
    assert result["clarification_question"] == ""


def test_query_understanding_ambiguous_query_needs_clarification():
    ambiguous_intent = QueryIntent(
        metric="", filter=None, limit=5, time_period="current",
        needs_clarification=True,
        clarification_question="What metric would you like to rank by — ROE, P/E, or Beta?",
    )
    with _patch_llm(ambiguous_intent):
        result = query_understanding_node(_make_state(user_query="show me good stocks"))
    assert result["needs_clarification"] is True
    assert len(result["clarification_question"]) > 0


# ── SummaryOutput Pydantic model ─────────────────────────────────────────────

def test_summary_output_valid_construction():
    output = SummaryOutput(summary="INDIGO leads with ROE of 153%.")
    assert isinstance(output.summary, str)
    assert len(output.summary) > 0


def test_summary_output_empty_string_allowed():
    output = SummaryOutput(summary="")
    assert output.summary == ""


# ── SQL safety validator ──────────────────────────────────────────────────────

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


# ── Agent 2: Text-to-SQL (real LLM) ──────────────────────────────────────────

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


# ── Full pipeline (mocked LLM) ────────────────────────────────────────────────

def test_run_pipeline_returns_agent_state():
    with _patch_llm(_mock_clear_intent()):
        result = run_pipeline("Give me top 5 stocks by ROE")
    assert isinstance(result, dict)


def test_run_pipeline_has_summary():
    with _patch_llm(_mock_clear_intent()):
        result = run_pipeline("Give me top 5 stocks by ROE")
    assert "summary" in result
    assert len(result["summary"]) > 0


def test_run_pipeline_has_generated_sql():
    with _patch_llm(_mock_clear_intent()):
        result = run_pipeline("Give me top 5 stocks by ROE")
    assert result["generated_sql"].strip().upper().startswith("SELECT")


def test_run_pipeline_has_thought():
    with _patch_llm(_mock_clear_intent()):
        result = run_pipeline("Give me top 5 stocks by ROE")
    assert len(result["thought"]) > 0


def test_run_pipeline_has_structured_intent():
    with _patch_llm(_mock_clear_intent()):
        result = run_pipeline("Give me top 5 stocks by ROE")
    assert result["structured_intent"]["metric"] == "roe_ttm"


# ── Integration tests (real Groq API) ────────────────────────────────────────

@pytest.mark.integration
def test_query_understanding_real_llm_clear_query():
    """Calls real Groq API — requires GROQ_API_KEY in .env"""
    import os
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not set")

    result = query_understanding_node(_make_state(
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

    result = query_understanding_node(_make_state(
        user_query="show me good stocks"
    ))

    assert result["needs_clarification"] is True
    assert len(result["clarification_question"]) > 0


# ── Task 3: Clarification node + conditional edge ─────────────────────────────

def test_ask_clarification_node_updates_query():
    state = _make_state(
        clarification_question="What metric would you like — ROE, P/E, or Beta?",
        needs_clarification=True,
    )
    with patch("builtins.input", return_value="ROE please"):
        result = ask_clarification_node(state)

    assert "clarification: ROE please" in result["user_query"]
    assert result["needs_clarification"] is False


def test_ask_clarification_node_returns_only_its_fields():
    state = _make_state(
        clarification_question="What metric?",
        needs_clarification=True,
    )
    with patch("builtins.input", return_value="ROE"):
        result = ask_clarification_node(state)

    assert set(result.keys()) == {"user_query", "needs_clarification"}


def test_graph_routes_through_clarification_loop():
    ambiguous = QueryIntent(
        metric="", filter=None, limit=5, time_period="current",
        needs_clarification=True,
        clarification_question="What metric would you like to rank by?",
    )
    clear = QueryIntent(
        metric="roe_ttm", filter=None, limit=5, time_period="current",
        needs_clarification=False, clarification_question="",
    )
    call_count = {"n": 0}

    def side_effect(messages):
        call_count["n"] += 1
        return ambiguous if call_count["n"] == 1 else clear

    with patch("agents.query_understanding.ChatGroq") as mock_groq_cls, \
         patch("builtins.input", return_value="ROE"):
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.side_effect = side_effect
        mock_groq_cls.return_value = mock_llm

        result = run_pipeline("show me good stocks")

    assert call_count["n"] == 2
    assert result["structured_intent"]["metric"] == "roe_ttm"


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
