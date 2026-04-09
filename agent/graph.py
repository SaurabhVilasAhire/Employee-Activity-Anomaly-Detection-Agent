"""LangGraph wiring for the anomaly investigation workflow."""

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
MAX_REVISIONS = 1

def should_keep_investigating(state: AgentState) -> str:
    """Route back to investigation while pending candidates remain."""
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
    """Route to revision when consistency check requests it."""
    revision_count = state.get("investigations", {}).get("__revision_count__", 0)

    if state.get("needs_revision") and revision_count < MAX_REVISIONS:
        return "revise"
    return "generate_report"


def build_graph() -> Any:
    graph = StateGraph(AgentState)

    graph.add_node("scan_anomalies", scan_anomalies)
    graph.add_node("investigate_candidates", investigate_candidates)
    graph.add_node("check_consistency", check_consistency)
    graph.add_node("generate_report", generate_report)

    graph.set_entry_point("scan_anomalies")
    graph.add_edge("scan_anomalies", "investigate_candidates")

    graph.add_conditional_edges(
        "investigate_candidates",
        should_keep_investigating,
        {
            "keep_investigating": "investigate_candidates",
            "check_consistency": "check_consistency",
        },
    )

    graph.add_conditional_edges(
        "check_consistency",
        should_revise,
        {
            "revise": "investigate_candidates",
            "generate_report": "generate_report",
        },
    )

    graph.add_edge("generate_report", END)

    return graph.compile()
