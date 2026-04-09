"""
Agent State
TypedDict that flows through every LangGraph node.
All intermediate findings are accumulated here — the LLM never needs
to re-derive what earlier nodes already established.
"""

from typing import Annotated, Any, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # Conversation / tool message history (append-only via add_messages)
    messages: Annotated[list, add_messages]

    # Candidates surfaced by anomaly detection node
    # List of dicts: {employee_id, anomaly_score, flagged_metrics, ...}
    candidates: list[dict[str, Any]]

    # Deep-dive evidence collected per employee
    # Keyed by employee_id
    investigations: dict[str, Any]

    # How many investigation loops we've done (guards infinite loops)
    investigation_count: int

    # Flag: has the agent been asked to self-correct?
    needs_revision: bool

    # Final structured report (set by report generation node)
    final_report: Optional[str]
