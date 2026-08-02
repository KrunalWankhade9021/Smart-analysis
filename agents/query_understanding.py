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
