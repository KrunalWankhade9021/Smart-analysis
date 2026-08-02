from agents.state import AgentState
from agents.query_understanding import query_understanding_node
from agents.text_to_sql import text_to_sql_node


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
    from agents.state import AgentState
    annotations = AgentState.__annotations__
    assert required_keys == set(annotations.keys())


def _make_state(**overrides) -> AgentState:
    base: AgentState = {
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
    base.update(overrides)
    return base


def test_query_understanding_returns_required_keys():
    result = query_understanding_node(_make_state())
    assert "structured_intent" in result
    assert "needs_clarification" in result
    assert "clarification_question" in result


def test_query_understanding_returns_dict_not_full_state():
    result = query_understanding_node(_make_state())
    assert len(result) == 3


def test_query_understanding_structured_intent_has_required_fields():
    result = query_understanding_node(_make_state())
    intent = result["structured_intent"]
    assert "metric" in intent
    assert "limit" in intent
    assert "filter" in intent
    assert "time_period" in intent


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


from agents.summarizer import summarizer_node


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
    assert result["generated_sql"].strip().upper().startswith("SELECT")


def test_run_pipeline_has_thought():
    result = run_pipeline("Give me top 5 stocks by ROE")
    assert len(result["thought"]) > 0


def test_run_pipeline_has_structured_intent():
    result = run_pipeline("Give me top 5 stocks by ROE")
    assert result["structured_intent"]["metric"] == "roe_ttm"
