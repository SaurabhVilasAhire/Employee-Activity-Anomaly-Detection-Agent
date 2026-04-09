"""State schema shared across LangGraph nodes."""

from typing import Annotated, Any, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    candidates: list[dict[str, Any]]
    investigations: dict[str, Any]
    investigation_count: int
    needs_revision: bool
    final_report: Optional[str]
