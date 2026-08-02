from typing import TypedDict, Optional


class AgentState(TypedDict):
    # Input
    user_query: str
    table_schema: str

    # Agent 1 output
    structured_intent: dict
    needs_clarification: bool
    clarification_question: str

    # Agent 2 output
    thought: str
    generated_sql: str
    sql_valid: bool
    results: str
    explanation: str
    approved: bool
    human_feedback: str
    error: Optional[str]

    # Agent 3 output
    summary: str
