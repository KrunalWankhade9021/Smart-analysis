import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from agents.state import AgentState
from agents.query_understanding import query_understanding_node
from agents.text_to_sql import text_to_sql_node
from agents.summarizer import summarizer_node

TABLE_SCHEMA = (
    "Table 'stocks': columns = symbol, industry, sector, alpha, beta, current_price, "
    "net_profit, market_cap, roe_ttm, roce_ttm, roa_ttm, pe_ttm, pbv_ttm, roe_5y_avg, roce_5y_avg\n"
    "Table 'stock_metrics': columns = symbol, year, roa, roce, roe, pbv, pe, de\n"
    "Note: ROE/ROCE/ROA values are in decimal form (0.22 = 22%)\n"
    "Note: stock_metrics has one row per symbol per year (2021-2025)"
)

QUERIES = [
    "Give me top 5 technology stocks by ROE",
    "Show me top 3 stocks with lowest PE ratio",
    "Give me good stocks",
]


def run_pipeline_for_query(user_query: str):
    print("\n" + "#"*60)
    print(f"QUERY: {user_query}")
    print("#"*60)

    state: AgentState = {
        "user_query": user_query,
        "table_schema": TABLE_SCHEMA,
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

    # ── Agent 1 ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("AGENT 1 — Query Understanding (Real LLM)")
    print("="*60)

    agent1_output = query_understanding_node(state)
    for k, v in agent1_output.items():
        print(f"  {k}: {v!r}")
    state.update(agent1_output)

    if state["needs_clarification"]:
        print(f"\n  [CLARIFICATION NEEDED] {state['clarification_question']}")
        print("  Skipping Agent 2 and 3 — query is ambiguous.\n")
        return

    # ── Agent 2 ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("AGENT 2 — Text-to-SQL (Real LLM)")
    print("="*60)
    print(f"  structured_intent: {state['structured_intent']}\n")

    agent2_output = text_to_sql_node(state)
    for k, v in agent2_output.items():
        if k == "results":
            print(f"  results (first 200 chars): {str(v)[:200]!r}")
        else:
            print(f"  {k}: {v!r}")
    state.update(agent2_output)

    # ── Agent 3 ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("AGENT 3 — Summarizer (Real LLM)")
    print("="*60)

    agent3_output = summarizer_node(state)
    for k, v in agent3_output.items():
        print(f"  {k}: {v!r}")


for query in QUERIES:
    run_pipeline_for_query(query)

print("\n" + "="*60)
print("Done — all queries tested")
print("="*60)
