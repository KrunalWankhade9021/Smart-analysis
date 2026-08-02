import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.graph import run_pipeline

query = "Give me the top 5 stocks by ROE"
print(f"\n{'='*60}")
print(f"Query: {query}")
print(f"{'='*60}\n")

result = run_pipeline(query)

print(f"[Agent 1 — Query Understanding]")
print(f"  Intent: {result['structured_intent']}")
print(f"  Needs clarification: {result['needs_clarification']}\n")

print(f"[Agent 2 — Text-to-SQL + ReAct]")
print(f"  Thought: {result['thought']}\n")
print(f"  SQL:\n  {result['generated_sql']}\n")
print(f"  Results:\n{result['results']}\n")
print(f"  Explanation: {result['explanation']}\n")

print(f"[Agent 3 — Summarizer]")
print(f"  Summary:\n{result['summary']}\n")
print(f"{'='*60}")
print("Pipeline complete!")
