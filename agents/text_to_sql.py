from agents.state import AgentState


def text_to_sql_node(state: AgentState) -> dict:
    return {
        "thought": (
            "The user wants the top 5 stocks by ROE (Return on Equity). "
            "I need to query the stocks table, order by roe_ttm descending, and limit to 5 results."
        ),
        "generated_sql": (
            "SELECT symbol, sector, roe_ttm "
            "FROM stocks "
            "ORDER BY roe_ttm DESC "
            "LIMIT 5"
        ),
        "sql_valid": True,
        "results": (
            "symbol=INDIGO, sector=Industrials, roe_ttm=1.53\n"
            "symbol=HINDZINC, sector=Basic Materials, roe_ttm=0.95\n"
            "symbol=SCHNEIDER, sector=Industrials, roe_ttm=0.65\n"
            "symbol=ASHOKA, sector=Industrials, roe_ttm=0.55\n"
            "symbol=DIXON, sector=Technology, roe_ttm=0.46"
        ),
        "explanation": (
            "These are the top 5 stocks ranked by trailing twelve month ROE. "
            "INDIGO leads with an ROE of 1.53 (153%), meaning it generates $1.53 profit "
            "for every $1 of shareholder equity."
        ),
        "error": None,
    }
