from agents.state import AgentState
from agents.query_understanding import query_understanding_node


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
