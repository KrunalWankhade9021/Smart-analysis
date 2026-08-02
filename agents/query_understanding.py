import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AgentState
from agents.models import QueryIntent

load_dotenv()

SYSTEM_PROMPT = (
    "You are a stock analysis assistant. Your job is to parse the user's "
    "natural language query into structured intent based on the available database schema.\n\n"
    "Rules:\n"
    "- metric must be an exact column name from the schema "
    "(e.g. roe_ttm, beta, pe_ttm, roce_ttm, roa_ttm, market_cap, pbv_ttm)\n"
    "- if the query mentions a sector or industry, put it in filter as: sector = 'SectorName'\n"
    "- if the query mentions a numeric condition (e.g. beta < 1), put it in filter as: beta < 1.0\n"
    "- time_period is 'current' unless the user specifies a year between 2021 and 2025\n"
    "- limit defaults to 5 unless the user specifies a different number\n"
    "- if the query is vague (e.g. 'good stocks', 'safe stocks') or missing a clear metric, "
    "set needs_clarification to true and write a specific, focused clarification question\n"
    "- if needs_clarification is false, clarification_question must be an empty string\n\n"
    "Respond ONLY with a valid JSON object with these exact keys: "
    "metric (string), filter (string or null), limit (integer), time_period (string), "
    "needs_clarification (boolean), clarification_question (string)."
)


def _build_llm() -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )


def query_understanding_node(state: AgentState) -> dict:
    llm = _build_llm()
    structured_llm = llm.with_structured_output(QueryIntent, method="json_mode")

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Database schema:\n{state['table_schema']}\n\n"
            f"User query: {state['user_query']}"
        )),
    ]

    result: QueryIntent = structured_llm.invoke(messages)  # type: ignore[assignment]

    return {
        "structured_intent": {
            "metric": result.metric,
            "filter": result.filter,
            "limit": result.limit,
            "time_period": result.time_period,
        },
        "needs_clarification": result.needs_clarification,
        "clarification_question": result.clarification_question,
    }
