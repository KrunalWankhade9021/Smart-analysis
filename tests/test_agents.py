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
    from agents.state import AgentState
    annotations = AgentState.__annotations__
    assert required_keys == set(annotations.keys())
