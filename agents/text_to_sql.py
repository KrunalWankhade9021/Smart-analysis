import os
import sqlite3
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AgentState
from agents.models import SQLOutput

load_dotenv()

SYSTEM_PROMPT = (
    "You are a SQL expert for a stock analysis database. "
    "Given a structured intent (metric, filter, limit, time_period), generate a valid SQLite SELECT statement.\n\n"
    "Database schema:\n"
    "Table 'stocks': columns = symbol, industry, sector, alpha, beta, current_price, net_profit, "
    "market_cap, roe_ttm, roce_ttm, roa_ttm, pe_ttm, pbv_ttm, roe_5y_avg, roce_5y_avg\n"
    "Table 'stock_metrics': columns = symbol, year, roa, roce, roe, pbv, pe, de\n"
    "Note: ROE/ROCE/ROA values are in decimal form (0.22 = 22%)\n"
    "Note: stock_metrics has one row per symbol per year (2021-2025)\n\n"
    "Rules:\n"
    "- If time_period is 'current', query the 'stocks' table using TTM columns (roe_ttm, roce_ttm, etc.)\n"
    "- If time_period is a year like '2023', query 'stock_metrics' table filtered by year = 2023 "
    "using columns roe, roce, roa, pbv, pe, de\n"
    "- Always apply the filter in the WHERE clause if provided\n"
    "- ORDER BY the metric using the sort_order from the intent (ASC or DESC) and LIMIT to the specified number\n"
    "- Only write SELECT statements. Never use DROP, DELETE, UPDATE, or INSERT.\n"
    "- Reason step by step before writing SQL\n\n"
    "Respond ONLY with a valid JSON object with these exact keys: "
    "thought (string), sql (string), explanation (string)."
)


def _build_llm() -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )


def _is_safe_sql(sql: str) -> bool:
    first_word = sql.strip().split()[0].upper()
    return first_word == "SELECT"


def _format_rows(cursor) -> str:
    cols = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    return "\n".join(
        ", ".join(f"{col}={val}" for col, val in zip(cols, row))
        for row in rows
    )


def _execute_sql(sql: str) -> str:
    with sqlite3.connect("data/stocksage.db") as conn:
        cursor = conn.execute(sql)
        return _format_rows(cursor)


def _call_llm(llm: ChatGroq, user_message: str) -> SQLOutput:
    structured_llm = llm.with_structured_output(SQLOutput, method="json_mode")
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]
    return structured_llm.invoke(messages)


def text_to_sql_node(state: AgentState) -> dict:
    intent = state["structured_intent"]
    user_message = (
        f"Structured intent:\n"
        f"  metric: {intent.get('metric')}\n"
        f"  filter: {intent.get('filter')}\n"
        f"  limit: {intent.get('limit')}\n"
        f"  time_period: {intent.get('time_period')}\n"
        f"  sort_order: {intent.get('sort_order', 'DESC')}\n\n"
        f"Generate the SQL SELECT statement."
    )

    llm = _build_llm()
    output: SQLOutput = _call_llm(llm, user_message)

    if not _is_safe_sql(output.sql):
        return {
            "thought": output.thought,
            "generated_sql": output.sql,
            "sql_valid": False,
            "results": "",
            "explanation": output.explanation,
            "error": f"Rejected: SQL must start with SELECT, got: {output.sql.split()[0]}",
        }

    try:
        results = _execute_sql(output.sql)
        return {
            "thought": output.thought,
            "generated_sql": output.sql,
            "sql_valid": True,
            "results": results,
            "explanation": output.explanation,
            "error": None,
        }
    except sqlite3.OperationalError as e:
        retry_message = (
            f"{user_message}\n\n"
            f"Previous attempt failed:\n"
            f"SQL: {output.sql}\n"
            f"Error: {e}\n\n"
            f"Please fix the SQL and try again."
        )
        retry_output: SQLOutput = _call_llm(llm, retry_message)

        if not _is_safe_sql(retry_output.sql):
            return {
                "thought": retry_output.thought,
                "generated_sql": retry_output.sql,
                "sql_valid": False,
                "results": "",
                "explanation": retry_output.explanation,
                "error": "Retry rejected: SQL must start with SELECT",
            }

        try:
            results = _execute_sql(retry_output.sql)
            return {
                "thought": retry_output.thought,
                "generated_sql": retry_output.sql,
                "sql_valid": True,
                "results": results,
                "explanation": retry_output.explanation,
                "error": None,
            }
        except sqlite3.OperationalError as retry_err:
            return {
                "thought": retry_output.thought,
                "generated_sql": retry_output.sql,
                "sql_valid": False,
                "results": "",
                "explanation": retry_output.explanation,
                "error": str(retry_err),
            }
