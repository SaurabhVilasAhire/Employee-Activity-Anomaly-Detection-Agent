# Employee Activity Anomaly Detection Agent

An autonomous agentic system built with **LangChain + LangGraph** that ingests employee activity logs, detects anomalous behaviour through multi-method statistical analysis, investigates flagged employees using structured tools, and produces a confidence-scored investigation report.

---

## Quickstart

```bash
git clone <your-repo-url>
cd rupeestop1

# Optional but recommended
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

# Create .env and add your key
# GROQ_API_KEY=<your_key_here>

# Ensure dataset exists at:
# data/employee_activity_logs.csv

python main.py
# Report is printed to stdout and saved to report.md
```

### Required Local Files

- `.env` containing `GROQ_API_KEY`
- `data/employee_activity_logs.csv`

---

## Presentation Sections

- [Architecture Overview](#architecture-overview)
- [Tool Design Decisions](#tool-design-decisions)
- [What the Agent Gets Right](#what-the-agent-gets-right)
- [Known Limitations](#known-limitations)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        LangGraph StateGraph                      │
│                                                                  │
│   ┌───────────────┐                                             │
│   │ scan_anomalies│  ← Calls both detection methods             │
│   └──────┬────────┘    + raw data cross-check                   │
│          │                                                       │
│          ▼                                                       │
│   ┌──────────────────────┐                                      │
│   │ investigate_candidates│ ◄──────────────────────────┐        │
│   └──────┬───────────────┘                             │        │
│          │                                             │        │
│          ├── uninvestigated candidates remain? ────────┘        │
│          │                                                       │
│          └── all investigated                                    │
│                    │                                             │
│                    ▼                                             │
│          ┌──────────────────┐                                   │
│          │ check_consistency │  ← Self-correction node          │
│          └────────┬─────────┘                                   │
│                   │                                              │
│                   ├── REVISE (contradictions found) ─────────┐  │
│                   │                                           │  │
│                   └── CONSISTENT                             │  │
│                              │                    ┌──────────┘  │
│                              ▼                    │             │
│                    ┌─────────────────┐            │             │
│                    │ generate_report  │            │             │
│                    └─────────────────┘            │             │
│                              │              back to             │
│                             END           investigate           │
└─────────────────────────────────────────────────────────────────┘
```

### Compiled Graph (From `agent/graph.py`)

```mermaid
flowchart TD
	START([Start]) --> scan_anomalies
	scan_anomalies --> investigate_candidates

	investigate_candidates -->|keep investigating while uninvestigated remain and count is below 5| investigate_candidates
	investigate_candidates -->|check_consistency| check_consistency

	check_consistency -->|revise when needs_revision is true and revision_count is below 1| investigate_candidates
	check_consistency -->|generate_report| generate_report

	generate_report --> END([END])
```

### Named Nodes

| Node | Responsibility |
|---|---|
| `scan_anomalies` | Runs both detection methods; cross-references raw data; outputs ranked candidate list |
| `investigate_candidates` | Loops per candidate; calls deep-dive tool; builds per-employee evidence dossier |
| `check_consistency` | Self-correction — validates whether deep-dive evidence agrees with initial ranking |
| `generate_report` | Synthesises all evidence into a structured CISO-ready report with confidence scores |

### Conditional Edges

**Edge 1 — `investigate_candidates` → loop or proceed:**  
After each investigation, the graph checks whether uninvestigated candidates remain. If yes, it routes back to `investigate_candidates` for the next employee. This means the node runs 5 times (once per candidate) rather than doing everything in one monolithic call.

**Edge 2 — `check_consistency` → revise or report:**  
If the consistency-check LLM flags contradictions between initial scores and deep-dive evidence, the graph re-enters `investigate_candidates` to re-examine the specific employee in question. This is the self-correction mechanism. A revision cap (1 revision) prevents infinite loops.

---

## Tool Design Decisions

### Tool 1: `query_activity_data`

**Why:** The agent needs raw record access without the full CSV ever entering the LLM context. Context-stuffing 500 rows would eat the context window, introduce hallucination risk, and violate the assignment constraints.

**Design choice:** Filter-first, limit-by-default. The tool accepts an employee ID, date range, and metric filter. Without a specific employee ID it returns aggregated stats, not raw rows. `limit=25` prevents accidental context flooding from broad queries.

**Tradeoff:** The agent must make multiple targeted calls rather than one big fetch. This costs more API round-trips but keeps each LLM call grounded in a small, precise context slice.

---

### Tool 2: `detect_anomalies`

Two independent methods, deliberately separated:

**Z-score (`method="zscore"`):**  
Aggregates each employee to population-level stats (mean, max) then computes per-metric z-scores. Returns only employees exceeding the threshold with specific metric breakdowns. Chosen because it is interpretable — the agent can cite "files_accessed_max z-score of 8.4" as direct evidence in the report.

**Isolation Forest (`method="isolation_forest"`):**  
Multivariate unsupervised detection across all 8 aggregated features simultaneously. Catches employees who are outliers in *combination* rather than on any single metric — e.g. moderate file counts + high VPN days + after-hours activity, no single signal crossing z-score threshold but jointly unusual.

**Why both:** Z-score misses correlated multivariate anomalies. Isolation Forest misses interpretability — it gives a score but not a reason. Running both and cross-referencing produces higher-confidence findings with less false-positive risk.

**Method choice for this dataset size and structure:** With only 20 employees, this is a small-`n` setting where model-based anomaly scores can be unstable. The dataset is also mixed-structure: continuous behaviour metrics (hours/files/emails) plus binary frequency-style signals (VPN/after-hours days) after aggregation. For this reason, Z-score is treated as the primary method for ranking because it is transparent and statistically appropriate for small samples, while Isolation Forest is used as a secondary multivariate cross-check rather than the sole decision-maker.

**Tradeoff:** Isolation Forest on 20 employees is essentially a toy dataset for ML — contamination rate and tree count are tuned conservatively. On a real dataset (thousands of employees) this would be more statistically reliable.

---

### Tool 3: `employee_deep_dive`

**Why:** Initial anomaly detection produces a ranked list, not a case. The deep-dive builds the case — week-over-week trends, the specific worst days, VPN/after-hours co-occurrence, and app usage that is unique relative to department peers.

**Design choice:** The tool computes a composite outlier score per day (sum of absolute z-scores across hours, files, emails relative to the *rest of the population*) to surface the most extreme individual sessions, not just overall averages. This lets the agent cite "on 2024-01-23, E004 accessed 303 files (z=8.4) while connected via VPN after hours" — specificity that a summary stat cannot provide.

**Tradeoff:** The per-day z-score uses the full population as baseline. A better approach for production would be role/department-normalised baselines — a Finance employee legitimately accesses more files than an HR employee.

---

## State Design

All intermediate findings live in `AgentState`, a TypedDict that flows through every node:

- `candidates`: the ranked suspect list from `scan_anomalies`
- `investigations`: a dict keyed by employee ID, accumulating evidence from each deep-dive
- `investigation_count`: prevents the investigation loop from running indefinitely
- `needs_revision`: flag set by `check_consistency` to trigger the self-correction branch
- `final_report`: populated only by `generate_report`

This design means no node needs to re-derive what earlier nodes established. The `check_consistency` node, for example, can read all investigation summaries from `state["investigations"]` without making additional tool calls.

---

## What the Agent Gets Right

- **Multi-step reasoning:** The agent does not identify anomalies in a single call. It scans, then investigates each candidate individually, then cross-validates before reporting.
- **Conditional control flow:** Investigation loops and self-correction branches genuinely change what the agent does next based on intermediate evidence — not just formatting.
- **Precise evidence:** The report cites specific dates, metric values, and z-scores rather than generic "this employee had high file access."
- **Separation of concerns:** Tools are stateless and atomic. Prompts are in `prompts/system_prompts.py`. Graph logic is in `agent/graph.py`. Nodes are in `agent/nodes.py`. Nothing bleeds across boundaries.
- **Memory / persistence:** Investigation state is saved to `investigation_state.json` after each run. Re-running will find this file and could be extended to skip already-investigated employees (partial implementation of the memory bonus).

---

## Known Limitations

- **Dataset size:** With only 20 employees, Isolation Forest's statistical guarantees are weak. The `contamination=0.15` parameter was chosen to match expected anomaly prevalence, but on this sample size it is a heuristic, not a statistically grounded estimate.
- **Department-relative baselines:** Z-scores are computed against the full population. An employee in a role with legitimately high file access (e.g. a sysadmin vs. an HR rep) would be flagged even if normal for their role. A production system would compute baselines within department/role cohorts.
- **LLM candidate extraction:** The `_extract_candidates` function in `nodes.py` parses employee IDs from the scan LLM's free-text output using a regex. If the LLM formats its response unexpectedly, parsing falls back to a hardcoded default. A production system would use structured output (JSON mode or tool calls with typed returns) for this step.
- **No real-time streaming:** The agent runs to completion before printing output. Adding LangGraph streaming (`graph.stream()`) would show intermediate results as nodes complete, which is better UX for long runs.
- **Groq rate limits:** The free Groq tier rate-limits on tokens per minute. If the agent hits rate limits mid-run, calls will fail. Adding exponential backoff retry logic around LLM calls would fix this.

---

## Bonus Challenges Attempted

### Memory (partial)
`investigation_state.json` persists the candidate list and all investigation summaries after each run. Extending `main.py` to load this file on startup and skip already-investigated employees is straightforward — the state structure already supports it.

### Self-correction (implemented)
The `check_consistency` node and `should_revise` conditional edge implement a revision loop. If the consistency-check LLM finds that a candidate's deep-dive evidence contradicts their initial anomaly ranking, it sets `needs_revision=True` and the graph re-enters the investigation loop. A revision counter caps this at 1 revision to prevent loops.

---

## Project Structure

```
rupeestop1/
├── agent/
│   ├── __init__.py
│   ├── graph.py               # LangGraph wiring + conditional edges
│   ├── nodes.py               # Four node functions
│   └── state.py               # AgentState TypedDict
├── prompts/
│   └── system_prompts.py      # All LLM system prompts
├── tools/
│   ├── anomaly_detection.py   # Tool 2: detect_anomalies
│   ├── data_ingestion.py      # Tool 1: query_activity_data
│   └── deep_dive.py           # Tool 3: employee_deep_dive
├── data/
│   └── employee_activity_logs.csv
├── main.py                    # Entry point
├── investigation_state.json   # Persisted investigation memory (generated)
├── report.md                  # Final report output (generated)
├── requirements.txt
├── .env                       # Local secret config (not committed)
└── README.md
```
