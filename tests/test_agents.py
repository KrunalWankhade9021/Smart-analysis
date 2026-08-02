import pytest
from unittest.mock import patch, MagicMock

from agents.state import AgentState
from agents.models import QueryIntent
from agents.query_understanding import query_understanding_node
from agents.text_to_sql import text_to_sql_node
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
        needs_clarification=False, clarification_question="",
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


# ── Agent 2: Text-to-SQL (stub) ───────────────────────────────────────────────

def test_text_to_sql_returns_required_keys():
    result = text_to_sql_node(_make_state(
        structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
    ))
    assert "thought" in result
    assert "generated_sql" in result
    assert "sql_valid" in result
    assert "results" in result
    assert "explanation" in result
    assert "error" in result


def test_text_to_sql_sql_is_select_statement():
    result = text_to_sql_node(_make_state(
        structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
    ))
    assert result["generated_sql"].strip().upper().startswith("SELECT")


def test_text_to_sql_thought_is_non_empty():
    result = text_to_sql_node(_make_state(
        structured_intent={"metric": "roe_ttm", "filter": None, "limit": 5, "time_period": "current"}
    ))
    assert len(result["thought"]) > 0


# ── Agent 3: Summarizer (stub) ────────────────────────────────────────────────

def test_summarizer_returns_summary_key():
    result = summarizer_node(_make_state(
        results="symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
        explanation="INDIGO leads with ROE of 1.53",
        approved=True,
    ))
    assert "summary" in result


def test_summarizer_summary_is_non_empty():
    result = summarizer_node(_make_state(
        results="symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
        explanation="INDIGO leads with ROE of 1.53",
        approved=True,
    ))
    assert len(result["summary"]) > 0


def test_summarizer_returns_only_summary_key():
    result = summarizer_node(_make_state(
        results="symbol=INDIGO, sector=Industrials, roe_ttm=1.53",
        explanation="INDIGO leads with ROE of 1.53",
        approved=True,
    ))
    assert list(result.keys()) == ["summary"]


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
