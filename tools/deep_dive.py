"""
Tool 3: Employee Deep-Dive
Given an employee ID, returns:
  - Overall activity summary
  - Week-over-week trend (hours, files, emails)
  - Top outlier days with specific metric evidence
  - Behavioural flags (after-hours, VPN, app patterns)
The agent calls this AFTER initial anomaly scanning to build its full case.
"""

import json
import numpy as np
import pandas as pd
from langchain_core.tools import tool
from pydantic import BaseModel, Field

_DATA_PATH = "data/employee_activity_logs.csv"
_df_cache: dict = {}


def _get_df() -> pd.DataFrame:
    if "raw" not in _df_cache:
        df = pd.read_csv(_DATA_PATH, parse_dates=["date"])
        df["date"] = pd.to_datetime(df["date"])
        df["week"] = df["date"].dt.isocalendar().week.astype(int)
        _df_cache["raw"] = df
    return _df_cache["raw"]


class DeepDiveInput(BaseModel):
    employee_id: str = Field(
        description="The employee ID to investigate, e.g. 'E004'."
    )
    outlier_top_n: int = Field(
        default=5,
        description="How many of the most extreme individual days to surface."
    )


@tool("employee_deep_dive", args_schema=DeepDiveInput)
def employee_deep_dive(employee_id: str, outlier_top_n: int = 5) -> str:
    """
    Produce a structured deep-dive profile for a single employee.
    Returns activity patterns, week-over-week changes, individual outlier days,
    and behavioural flags (VPN correlation, after-hours sessions, app usage patterns).

    Call this after detect_anomalies identifies a suspect to build specific evidence
    for or against flagging them.
    """
    df = _get_df()
    emp = df[df["employee_id"] == employee_id.upper()].copy()

    if emp.empty:
        return json.dumps({"error": f"No data found for employee {employee_id}."})

    # Population baseline for comparison
    pop = df[df["employee_id"] != employee_id.upper()]

    # ── Overall summary ──────────────────────────────────────────────────────
    summary = {
        "employee_id": employee_id.upper(),
        "department": emp["department"].iloc[0],
        "total_days_logged": len(emp),
        "hours_worked": {
            "mean": round(emp["hours_worked"].mean(), 2),
            "max": emp["hours_worked"].max(),
            "pop_mean": round(pop["hours_worked"].mean(), 2),
        },
        "files_accessed": {
            "mean": round(emp["files_accessed"].mean(), 2),
            "max": int(emp["files_accessed"].max()),
            "pop_mean": round(pop["files_accessed"].mean(), 2),
            "pop_max": int(pop["files_accessed"].max()),
        },
        "emails_sent": {
            "mean": round(emp["emails_sent"].mean(), 2),
            "max": int(emp["emails_sent"].max()),
            "pop_mean": round(pop["emails_sent"].mean(), 2),
        },
        "vpn_days": int(emp["vpn_used"].sum()),
        "after_hours_days": int(emp["after_hours_activity"].sum()),
        "vpn_and_after_hours_overlap": int(
            (emp["vpn_used"] & emp["after_hours_activity"]).sum()
        ),
    }

    # ── Week-over-week trend ─────────────────────────────────────────────────
    weekly = emp.groupby("week").agg(
        avg_hours=("hours_worked", "mean"),
        avg_files=("files_accessed", "mean"),
        avg_emails=("emails_sent", "mean"),
        vpn_days=("vpn_used", "sum"),
        after_hours_days=("after_hours_activity", "sum"),
    ).round(2).reset_index()

    wow = weekly.to_dict(orient="records")

    # Compute delta vs previous week for key metrics
    for i in range(1, len(wow)):
        wow[i]["files_delta_vs_prev_week"] = round(
            wow[i]["avg_files"] - wow[i - 1]["avg_files"], 2
        )
        wow[i]["emails_delta_vs_prev_week"] = round(
            wow[i]["avg_emails"] - wow[i - 1]["avg_emails"], 2
        )

    # ── Outlier days ─────────────────────────────────────────────────────────
    metrics = ["files_accessed", "emails_sent", "hours_worked"]
    emp_copy = emp.copy()

    # Composite outlier score: z-score sum across key metrics
    for m in metrics:
        mu, sigma = pop[m].mean(), pop[m].std()
        emp_copy[f"{m}_z"] = (emp_copy[m] - mu) / (sigma if sigma > 0 else 1)

    emp_copy["outlier_score"] = emp_copy[[f"{m}_z" for m in metrics]].abs().sum(axis=1)
    top_days = emp_copy.nlargest(outlier_top_n, "outlier_score")

    outlier_days = []
    for _, row in top_days.iterrows():
        outlier_days.append({
            "date": row["date"].strftime("%Y-%m-%d"),
            "login_time": row["login_time"],
            "logout_time": row["logout_time"],
            "hours_worked": row["hours_worked"],
            "files_accessed": int(row["files_accessed"]),
            "files_z_score": round(float(row["files_accessed_z"]), 2),
            "emails_sent": int(row["emails_sent"]),
            "emails_z_score": round(float(row["emails_sent_z"]), 2),
            "vpn_used": bool(row["vpn_used"]),
            "after_hours": bool(row["after_hours_activity"]),
            "apps_used": row["apps_used"],
            "outlier_score": round(float(row["outlier_score"]), 3),
        })

    # ── App usage analysis ───────────────────────────────────────────────────
    all_apps = []
    for apps in emp["apps_used"].dropna():
        all_apps.extend([a.strip() for a in apps.split(",")])

    from collections import Counter
    app_counts = Counter(all_apps).most_common(10)

    # Flag unusual apps for department
    dept_employees = df[(df["department"] == emp["department"].iloc[0]) &
                        (df["employee_id"] != employee_id.upper())]
    dept_apps = []
    for apps in dept_employees["apps_used"].dropna():
        dept_apps.extend([a.strip() for a in apps.split(",")])
    dept_app_set = set(dept_apps)
    unique_apps = [a for a, _ in app_counts if a not in dept_app_set]

    return json.dumps({
        "summary": summary,
        "weekly_trend": wow,
        "top_outlier_days": outlier_days,
        "app_usage": {
            "top_10": [{"app": a, "days": c} for a, c in app_counts],
            "unique_vs_dept_peers": unique_apps,
        },
    }, default=str)
