"""
main.py — Entry point for the Employee Activity Anomaly Detection Agent

Run with:
    python main.py

Outputs the final structured report to stdout and saves it to report.md.
"""

import json
import os
from dotenv import load_dotenv
from agent.graph import build_graph
from agent.state import AgentState

load_dotenv()


def run_agent() -> str:
    """Build and invoke the LangGraph agent. Returns the final report string."""

    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY not set. Copy .env.example to .env and add your key."
        )

    print("=" * 70)
    print("  Employee Activity Anomaly Detection Agent")
    print("=" * 70)
    print("\n[1/4] Building investigation graph...")

    graph = build_graph()

    initial_state: AgentState = {
        "messages": [],
        "candidates": [],
        "investigations": {},
        "investigation_count": 0,
        "needs_revision": False,
        "final_report": None,
    }

    print("[2/4] Scanning dataset for anomalies...")
    print("      (This will make several LLM + tool calls — please wait)\n")

    final_state = graph.invoke(initial_state)

    report = final_state.get("final_report", "")

    print("\n" + "=" * 70)
    print("  FINAL INVESTIGATION REPORT")
    print("=" * 70)
    print(report)
    print("=" * 70)

    # Persist report
    with open("report.md", "w") as f:
        f.write("# Employee Activity Anomaly Detection Report\n\n")
        f.write(report)
    print("\n[4/4] Report saved to report.md")

    # Persist investigation state for resumability (bonus: memory)
    state_snapshot = {
        "candidates": final_state.get("candidates", []),
        "investigations": {
            k: v for k, v in (final_state.get("investigations") or {}).items()
            if not k.startswith("__")
        },
    }
    with open("investigation_state.json", "w") as f:
        json.dump(state_snapshot, f, indent=2, default=str)
    print("[4/4] Investigation state saved to investigation_state.json (memory)\n")

    return report


if __name__ == "__main__":
    run_agent()
