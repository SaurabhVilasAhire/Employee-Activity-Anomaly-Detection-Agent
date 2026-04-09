"""
Graph Definition
Wires the four nodes into a LangGraph StateGraph with:
  - Named nodes (not anonymous lambdas)
  - Two conditional edges that genuinely change control flow:
    1. After investigate_candidates: loop until all 5 candidates are investigated
    2. After check_consistency: branch to revision loop OR report generation
"""

from typing import Any

from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.nodes import (
    scan_anomalies,
    investigate_candidates,
    check_consistency,
    generate_report,
)

MAX_CANDIDATES = 5
MAX_REVISIONS = 1  # prevent infinite self-correction loops


# ── Conditional edge functions ────────────────────────────────────────────────

def should_keep_investigating(state: AgentState) -> str:
    """
    After investigate_candidates:
    - If there are still uninvestigated candidates AND we haven't hit the
      global cap, loop back.
    - Otherwise proceed to consistency check.
    """
    investigations = state.get("investigations") or {}
    candidates = state.get("candidates") or []
    uninvestigated = [
        c["employee_id"] for c in candidates
        if c["employee_id"] not in investigations
    ]

    if uninvestigated and state["investigation_count"] < MAX_CANDIDATES:
        return "keep_investigating"
    return "check_consistency"


def should_revise(state: AgentState) -> str:
    """
    After check_consistency:
    - If the agent flagged inconsistencies AND we haven't hit the revision
      ceiling, go back to investigate with a narrower focus.
    - Otherwise generate the final report.
    """
    # Track revision count via a sentinel in investigations
    revision_count = state.get("investigations", {}).get("__revision_count__", 0)

    if state.get("needs_revision") and revision_count < MAX_REVISIONS:
        return "revise"
    return "generate_report"


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph() -> Any:
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("scan_anomalies", scan_anomalies)
    graph.add_node("investigate_candidates", investigate_candidates)
    graph.add_node("check_consistency", check_consistency)
    graph.add_node("generate_report", generate_report)

    # Entry point
    graph.set_entry_point("scan_anomalies")

    # scan → investigate
    graph.add_edge("scan_anomalies", "investigate_candidates")

    # Conditional edge 1: investigate → loop OR consistency check
    graph.add_conditional_edges(
        "investigate_candidates",
        should_keep_investigating,
        {
            "keep_investigating": "investigate_candidates",
            "check_consistency": "check_consistency",
        },
    )

    # Conditional edge 2: consistency → revise (loop) OR final report
    graph.add_conditional_edges(
        "check_consistency",
        should_revise,
        {
            "revise": "investigate_candidates",
            "generate_report": "generate_report",
        },
    )

    # report → END
    graph.add_edge("generate_report", END)

    return graph.compile()
