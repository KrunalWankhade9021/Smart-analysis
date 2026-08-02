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
    "Available metrics (only these columns exist — never invent others):\n"
    "  Stocks table (current/TTM): roe_ttm, roce_ttm, roa_ttm, pe_ttm, pbv_ttm, beta, "
    "market_cap, current_price, net_profit, alpha, roe_5y_avg, roce_5y_avg\n"
    "  Stock metrics table (historical 2021-2025): roe, roce, roa, pe, pbv, de\n\n"
    "Rules:\n"
    "- metric must be an exact column name from the lists above. "
    "If the user asks for a metric not in this list (e.g. dividend yield, EPS, revenue), "
    "set needs_clarification to true and tell them which similar metrics are available\n"
    "- if the query mentions a sector or industry, put it in filter as: sector = 'SectorName'\n"
    "- if the query mentions a numeric condition (e.g. beta < 1), put it in filter as: beta < 1.0\n"
    "- time_period is 'current' unless the user specifies a year between 2021 and 2025\n"
    "- if the user asks for a year before 2021 or after 2025, set needs_clarification to true "
    "and say: 'Our database only has data from 2021 to 2025. Which year would you like?'\n"
    "- if the user asks for more than 5 years of history (e.g. 'last 7 years', 'last 10 years'), "
    "set needs_clarification to true and say: 'Our database only has data from 2021 to 2025 "
    "(5 years). Would you like the 5-year average (roe_5y_avg) instead?'\n"
    "- limit defaults to 5 unless the user specifies a different number\n"
    "- sort_order is 'DESC' by default (highest first). Use 'ASC' when the user says "
    "'lowest', 'cheapest', 'least', 'minimum', 'most undervalued', 'bottom'\n"
    "- if the user asks to rank by multiple metrics (e.g. 'high ROE and low PE'), "
    "set needs_clarification to true and ask which single metric to rank by first\n"
    "- if the query is vague (e.g. 'good stocks', 'safe stocks') or missing a clear metric, "
    "set needs_clarification to true and write a specific, focused clarification question\n"
    "- if needs_clarification is false, clarification_question must be an empty string\n\n"
    "Respond ONLY with a valid JSON object with these exact keys: "
    "metric (string), filter (string or null), limit (integer), time_period (string), "
    "sort_order (string), needs_clarification (boolean), clarification_question (string)."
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
            "sort_order": result.sort_order,
        },
        "needs_clarification": result.needs_clarification,
        "clarification_question": result.clarification_question,
    }
