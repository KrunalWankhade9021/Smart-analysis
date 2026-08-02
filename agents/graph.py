import sqlite3
from langgraph.graph import StateGraph, START, END

from agents.state import AgentState
from agents.query_understanding import query_understanding_node
from agents.text_to_sql import text_to_sql_node
from agents.summarizer import summarizer_node


def _get_table_schema() -> str:
    conn = sqlite3.connect("data/stocksage.db")
    stocks_cols = [r[1] for r in conn.execute("PRAGMA table_info(stocks)").fetchall()]
    metrics_cols = [r[1] for r in conn.execute("PRAGMA table_info(stock_metrics)").fetchall()]
    conn.close()
    return (
        f"Table 'stocks': columns = {', '.join(stocks_cols)}\n"
        f"Table 'stock_metrics': columns = {', '.join(metrics_cols)}\n"
        f"Note: ROE/ROCE/ROA values are in decimal form (0.22 = 22%)\n"
        f"Note: stock_metrics has one row per symbol per year (2021-2025)"
    )


def ask_clarification_node(state: AgentState) -> dict:
    print(f"\nAgent needs clarification: {state['clarification_question']}")
    user_answer = input("Your answer: ").strip()
    return {
        "user_query": f"{state['user_query']} | clarification: {user_answer}",
        "needs_clarification": False,
    }


def _route_after_query_understanding(state: AgentState) -> str:
    return "ask_clarification" if state["needs_clarification"] else "text_to_sql"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("query_understanding", query_understanding_node)
    graph.add_node("ask_clarification", ask_clarification_node)
    graph.add_node("text_to_sql", text_to_sql_node)
    graph.add_node("summarizer", summarizer_node)

    graph.add_edge(START, "query_understanding")
    graph.add_conditional_edges(
        "query_understanding",
        _route_after_query_understanding,
        {
            "ask_clarification": "ask_clarification",
            "text_to_sql": "text_to_sql",
        },
    )
    graph.add_edge("ask_clarification", "query_understanding")
    graph.add_edge("text_to_sql", "summarizer")
    graph.add_edge("summarizer", END)

    return graph.compile()


def run_pipeline(query: str) -> AgentState:
    app = build_graph()
    initial_state: AgentState = {
        "user_query": query,
        "table_schema": _get_table_schema(),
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
    return app.invoke(initial_state)
