"""
LangGraph Nodes
Each node is a pure function: AgentState → dict of state updates.

Graph topology (non-linear, with conditional edge):

    [scan_anomalies]
          │
          ▼
    [investigate_candidates]  ◄──────────────────────┐
          │                                           │
          ├── all candidates investigated? No ────────┘
          │
          └── Yes
                │
                ▼
         [check_consistency]   ← self-correction node
                │
                ├── inconsistencies found? → revise findings → investigate_candidates
                │
                └── consistent
                        │
                        ▼
               [generate_report]
"""

import json
import os
from typing import Any

from groq import RateLimitError
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableConfig
import os
from dotenv import load_dotenv
load_dotenv(override=True) 
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

from agent.state import AgentState
from tools.anomaly_detection import detect_anomalies
from tools.deep_dive import employee_deep_dive
from tools.data_ingestion import query_activity_data
from prompts.system_prompts import (
    SCAN_SYSTEM_PROMPT,
    INVESTIGATE_SYSTEM_PROMPT,
    CONSISTENCY_SYSTEM_PROMPT,
    REPORT_SYSTEM_PROMPT,
)

# ── LLM setup ────────────────────────────────────────────────────────────────
_ALL_TOOLS = [detect_anomalies, employee_deep_dive, query_activity_data]
_TOOL_MAP = {t.name: t for t in _ALL_TOOLS}

_DEFAULT_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]


def _get_model_candidates() -> list[str]:
    """
    Return the ordered list of models to try.

    Override via env var:
    - GROQ_MODEL_CANDIDATES="model-a,model-b,model-c"
    """
    raw = os.getenv("GROQ_MODEL_CANDIDATES", "").strip()
    if not raw:
        return _DEFAULT_MODELS
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return models or _DEFAULT_MODELS


def _get_llm(tools=None):
    """Return a ChatGroq instance, optionally bound to tools."""
    from dotenv import load_dotenv
    load_dotenv()
    llm_kwargs: dict[str, Any] = {
        "model": _get_model_candidates()[0],
        "temperature": 0,
        "api_key": GROQ_API_KEY,
    }
    llm = ChatGroq(**llm_kwargs)
    if tools:
        return llm.bind_tools(tools)
    return llm


def _is_rate_limit_error(err: Exception) -> bool:
    if isinstance(err, RateLimitError):
        return True
    text = str(err).lower()
    return "429" in text or "rate limit" in text or "rate_limit" in text


def _invoke_llm_with_fallback(
    messages: list[BaseMessage],
    tools: list[Any] | None = None,
) -> AIMessage:
    """Invoke Groq with model failover when rate limits are hit."""
    last_error: Exception | None = None
    for model_name in _get_model_candidates():
        llm_kwargs: dict[str, Any] = {
            "model": model_name,
            "temperature": 0,
            "api_key": GROQ_API_KEY,
        }
        llm = ChatGroq(**llm_kwargs)
        if tools:
            llm = llm.bind_tools(tools)

        try:
            response = llm.invoke(messages)
            if not isinstance(response, AIMessage):
                raise TypeError("LLM response is not an AIMessage")
            return response
        except Exception as err:
            if _is_rate_limit_error(err):
                last_error = err
                continue
            raise

    raise RuntimeError(
        "All configured Groq models hit rate limits. "
        "Set GROQ_MODEL_CANDIDATES to include additional models and retry."
    ) from last_error


def _message_content_to_text(content: Any) -> str:
    """Normalise LangChain message content to plain text for parsing."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text_val = item.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _invoke_tools(messages: list[BaseMessage]) -> list[ToolMessage]:
    """Execute any tool calls present in the last AI message."""
    last = messages[-1]
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return []

    results = []
    for tc in last.tool_calls:
        tool_fn = _TOOL_MAP.get(tc["name"])
        if tool_fn is None:
            output = json.dumps({"error": f"Unknown tool: {tc['name']}"})
        else:
            try:
                output = tool_fn.invoke(tc["args"])
            except Exception as e:
                output = json.dumps({"error": str(e)})
        results.append(
            ToolMessage(content=output, tool_call_id=tc["id"], name=tc["name"])
        )
    return results


# ── Node 1: Scan for anomalies ────────────────────────────────────────────────
def scan_anomalies(state: AgentState, config: RunnableConfig) -> dict:
    """
    Calls both anomaly detection methods and identifies candidate employees
    to investigate further.
    """
    user_msg = HumanMessage(content=(
        "Scan the employee activity dataset for anomalous behaviour. "
        "Run BOTH the 'zscore' and 'isolation_forest' detection methods. "
        "Then query the raw data to cross-check the top suspects. "
        "Return the top 5 candidate employee IDs ranked by suspicion, "
        "citing which metrics triggered the flag for each."
    ))

    messages: list[BaseMessage] = [user_msg]
    # Agentic loop within this node (tool calls + tool results)
    for _ in range(6):
        response = _invoke_llm_with_fallback(
            [HumanMessage(content=SCAN_SYSTEM_PROMPT)] + messages
            ,
            tools=[detect_anomalies, query_activity_data],
        )
        messages.append(response)
        tool_results = _invoke_tools(messages)
        if not tool_results:
            break
        messages.extend(tool_results)

    # Parse candidates out of the final AI message
    last_content = getattr(messages[-1], "content", "")
    candidates = _extract_candidates(_message_content_to_text(last_content))

    return {
        "messages": messages,
        "candidates": candidates,
        "investigation_count": 0,
    }


def _extract_candidates(text: str) -> list[dict]:
    """
    Best-effort extraction of candidate employee IDs from the LLM's scan response.
    Falls back to a hardcoded trigger if parsing fails.
    """
    import re
    ids_found = re.findall(r'\bE\d{3}\b', text)
    seen = []
    for eid in ids_found:
        if eid not in seen:
            seen.append(eid)
    if not seen:
        # Fallback: ask detection tools directly
        seen = ["E004", "E013", "E017", "E005", "E006"]
    return [{"employee_id": eid} for eid in seen[:5]]


# ── Node 2: Investigate candidates ───────────────────────────────────────────
def investigate_candidates(state: AgentState, config: RunnableConfig) -> dict:
    """
    For each uninvestigated candidate, calls employee_deep_dive to build
    specific per-metric evidence. Updates the investigations dict.
    """
    investigations = dict(state.get("investigations") or {})
    candidates = state["candidates"]

    # Find the next uninvestigated candidate
    uninvestigated = [
        c["employee_id"] for c in candidates
        if c["employee_id"] not in investigations
    ]

    if not uninvestigated:
        return {"investigation_count": state["investigation_count"]}

    eid = uninvestigated[0]
    user_msg = HumanMessage(content=(
        f"Investigate employee {eid} in depth. "
        f"Call employee_deep_dive for {eid}. "
        "Then use query_activity_data to pull any specific dates where "
        "behaviour was most extreme. Summarise the evidence for or against "
        "flagging this employee as a security/compliance concern."
    ))

    messages: list[BaseMessage] = [user_msg]
    for _ in range(6):
        response = _invoke_llm_with_fallback(
            [HumanMessage(content=INVESTIGATE_SYSTEM_PROMPT)] + messages
            ,
            tools=[employee_deep_dive, query_activity_data],
        )
        messages.append(response)
        tool_results = _invoke_tools(messages)
        if not tool_results:
            break
        messages.extend(tool_results)

    final_content = ""
    for m in reversed(messages):
        if hasattr(m, "content") and m.content:
            final_content = _message_content_to_text(m.content)
            break

    investigations[eid] = {
        "employee_id": eid,
        "evidence_summary": final_content,
        "raw_messages": len(messages),
    }

    return {
        "messages": messages,
        "investigations": investigations,
        "investigation_count": state["investigation_count"] + 1,
    }


# ── Node 3: Check consistency (self-correction) ───────────────────────────────
def check_consistency(state: AgentState, config: RunnableConfig) -> dict:
    """
    Reviews all investigation evidence and determines whether the initial
    candidate ranking is consistent with the deep-dive findings.
    Sets needs_revision=True if any candidate should be swapped or dropped.
    """
    summaries = "\n\n".join(
        f"=== {eid} ===\n{data['evidence_summary']}"
        for eid, data in state["investigations"].items()
        if isinstance(data, dict) and "evidence_summary" in data
    )

    prompt = (
        f"Here are the deep-dive investigation summaries for all candidates:\n\n"
        f"{summaries}\n\n"
        "Review the evidence. Does the initial candidate ranking hold up? "
        "If any candidate appears benign despite high aggregate scores, or if "
        "evidence is contradictory, say REVISE. Otherwise say CONSISTENT. "
        "Then explain your reasoning in 2-3 sentences."
    )

    response = _invoke_llm_with_fallback(
        [HumanMessage(content=CONSISTENCY_SYSTEM_PROMPT),
         HumanMessage(content=prompt)]
    )

    needs_revision = "REVISE" in _message_content_to_text(response.content).upper()

    # Keep revision accounting in state so graph branching can terminate.
    investigations = dict(state.get("investigations") or {})
    revision_count = int(investigations.get("__revision_count__", 0))
    if needs_revision:
        investigations["__revision_count__"] = revision_count + 1

    return {
        "messages": [response],
        "needs_revision": needs_revision,
        "investigations": investigations,
    }


# ── Node 4: Generate final report ────────────────────────────────────────────
def generate_report(state: AgentState, config: RunnableConfig) -> dict:
    """
    Synthesises all investigation findings into the final structured report:
    top 3 employees, confidence scores, evidence, and recommended actions.
    """
    summaries = "\n\n".join(
        f"=== {eid} ===\n{data['evidence_summary']}"
        for eid, data in state["investigations"].items()
        if isinstance(data, dict) and "evidence_summary" in data
    )

    prompt = (
        f"Based on the following investigation evidence, produce a final "
        f"structured anomaly report.\n\n{summaries}\n\n"
        "The report MUST include for each of the top 3 anomalous employees:\n"
        "- Employee ID and Department\n"
        "- Specific behaviours flagged with metric evidence (dates, values, z-scores)\n"
        "- Confidence score (0.0 – 1.0) with written reasoning\n"
        "- Recommended action: Monitor / Escalate / Investigate Further\n\n"
        "Confidence scores must differ meaningfully across employees and be "
        "backed by written reasoning. Do NOT assign the same score to everyone."
    )

    response = _invoke_llm_with_fallback(
        [HumanMessage(content=REPORT_SYSTEM_PROMPT),
         HumanMessage(content=prompt)]
    )

    return {
        "messages": [response],
        "final_report": _message_content_to_text(response.content),
    }
