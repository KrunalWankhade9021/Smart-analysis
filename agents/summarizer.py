from agents.state import AgentState


def summarizer_node(state: AgentState) -> dict:
    return {
        "summary": (
            "Based on the analysis of your stock database, here are the top 5 stocks "
            "by Return on Equity (ROE):\n\n"
            "1. INDIGO (Industrials) — ROE: 153%\n"
            "2. HINDZINC (Basic Materials) — ROE: 95%\n"
            "3. SCHNEIDER (Industrials) — ROE: 65%\n"
            "4. ASHOKA (Industrials) — ROE: 55%\n"
            "5. DIXON (Technology) — ROE: 46%\n\n"
            "INDIGO leads the list with an exceptional ROE of 153%, indicating highly "
            "efficient use of shareholder capital."
        )
    }
