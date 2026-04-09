"""
Tool 1: Data Ingestion
Allows the agent to query the CSV by employee, date range, or metric.
The full CSV is NEVER passed to the LLM — only structured query results.
"""

import pandas as pd
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import Optional
import json

# Load once at module level — not inside the tool call
_DATA_PATH = "data/employee_activity_logs.csv"
_df: Optional[pd.DataFrame] = None


def _get_df() -> pd.DataFrame:
    global _df
    if _df is None:
        _df = pd.read_csv(_DATA_PATH, parse_dates=["date"])
        _df["date"] = pd.to_datetime(_df["date"])
    return _df


class DataQueryInput(BaseModel):
    employee_id: Optional[str] = Field(
        default=None,
        description="Filter by a specific employee ID e.g. 'E004'. If None, returns all employees."
    )
    start_date: Optional[str] = Field(
        default=None,
        description="Inclusive start date in YYYY-MM-DD format."
    )
    end_date: Optional[str] = Field(
        default=None,
        description="Inclusive end date in YYYY-MM-DD format."
    )
    metric: Optional[str] = Field(
        default=None,
        description=(
            "If provided, return only summary statistics for this column. "
            "Valid values: 'hours_worked', 'files_accessed', 'emails_sent', "
            "'vpn_used', 'after_hours_activity'."
        )
    )
    limit: int = Field(
        default=25,
        description="Maximum number of rows to return. Default 25."
    )


@tool("query_activity_data", args_schema=DataQueryInput)
def query_activity_data(
    employee_id: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    metric: Optional[str] = None,
    limit: int = 25,
) -> str:
    """
    Query the employee activity log dataset. Returns filtered rows or metric
    summaries without ever exposing the full CSV to the LLM context.

    Use this tool to:
    - Retrieve a specific employee's records
    - Filter records by date range
    - Get summary statistics for a numeric metric across all employees
    """
    df = _get_df().copy()

    # Apply filters
    if employee_id:
        df = df[df["employee_id"] == employee_id.upper()]
        if df.empty:
            return json.dumps({"error": f"No records found for employee {employee_id}."})

    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    if df.empty:
        return json.dumps({"error": "No records match the given filters."})

    # Return metric summary instead of raw rows if requested
    if metric and metric in df.columns:
        summary = df.groupby("employee_id")[metric].agg(["mean", "max", "min", "std", "sum"]).round(3)
        summary = summary.sort_values("max", ascending=False)
        return json.dumps({
            "metric_summary": metric,
            "by_employee": summary.reset_index().to_dict(orient="records")
        }, default=str)

    # Return limited raw rows
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    result = df.head(limit).to_dict(orient="records")
    return json.dumps({
        "total_rows_matched": len(df),
        "rows_returned": min(len(df), limit),
        "records": result
    }, default=str)
