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
