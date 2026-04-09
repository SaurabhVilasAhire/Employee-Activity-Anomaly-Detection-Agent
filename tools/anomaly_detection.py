"""
Tool 2: Anomaly Detection
Implements two independent detection strategies:
  1. Z-score per metric (statistical baseline deviation)
  2. Isolation Forest (unsupervised multivariate anomaly)
The agent decides which to call and combines evidence from both.
"""

import json
import numpy as np
import pandas as pd
from typing import Literal
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from langchain_core.tools import tool
from pydantic import BaseModel, Field

_DATA_PATH = "data/employee_activity_logs.csv"
_NUMERIC_COLS = ["hours_worked", "files_accessed", "emails_sent"]
_BOOL_COLS = ["vpn_used", "after_hours_activity"]

_df_cache: dict = {}


def _load_aggregated() -> pd.DataFrame:
    """Aggregate CSV to one row per employee for multi-variate detection."""
    if "agg" in _df_cache:
        return _df_cache["agg"]

    df = pd.read_csv(_DATA_PATH, parse_dates=["date"])
    agg = df.groupby("employee_id").agg(
        hours_worked_mean=("hours_worked", "mean"),
        hours_worked_max=("hours_worked", "max"),
        files_accessed_mean=("files_accessed", "mean"),
        files_accessed_max=("files_accessed", "max"),
        emails_sent_mean=("emails_sent", "mean"),
        emails_sent_max=("emails_sent", "max"),
        vpn_days=("vpn_used", "sum"),
        after_hours_days=("after_hours_activity", "sum"),
        total_records=("date", "count"),
    ).reset_index()

    _df_cache["agg"] = agg
    return agg


class AnomalyDetectionInput(BaseModel):
    method: Literal["zscore", "isolation_forest"] = Field(
        description=(
            "Detection method to run. "
            "'zscore': flags employees whose per-metric aggregates deviate more than "
            "a threshold from the population mean. "
            "'isolation_forest': multivariate unsupervised outlier detection across all metrics."
        )
    )
    zscore_threshold: float = Field(
        default=2.0,
        description="Z-score magnitude above which an employee is flagged (only used when method='zscore')."
    )
    top_n: int = Field(
        default=5,
        description="Number of top anomalous employees to return."
    )


@tool("detect_anomalies", args_schema=AnomalyDetectionInput)
def detect_anomalies(
    method: Literal["zscore", "isolation_forest"],
    zscore_threshold: float = 2.0,
    top_n: int = 5,
) -> str:
    """
    Run statistical anomaly detection on aggregated employee activity data.
    Returns a ranked list of suspicious employees with specific metric deviations.

    - Use 'zscore' first for interpretable, per-metric evidence.
    - Use 'isolation_forest' to catch multivariate anomalies that no single metric surfaces.
    Calling both gives a stronger, cross-validated picture.
    """
    agg = _load_aggregated()

    feature_cols = [
        "hours_worked_mean", "hours_worked_max",
        "files_accessed_mean", "files_accessed_max",
        "emails_sent_mean", "emails_sent_max",
        "vpn_days", "after_hours_days",
    ]

    if method == "zscore":
        results = []
        for _, row in agg.iterrows():
            flags = []
            anomaly_score = 0.0
            for col in feature_cols:
                col_vals = agg[col]
                mu, sigma = col_vals.mean(), col_vals.std()
                if sigma == 0:
                    continue
                z = (row[col] - mu) / sigma
                if abs(z) >= zscore_threshold:
                    flags.append({
                        "metric": col,
                        "value": round(float(row[col]), 3),
                        "population_mean": round(float(mu), 3),
                        "z_score": round(float(z), 3),
                    })
                    anomaly_score += abs(z)
            if flags:
                results.append({
                    "employee_id": row["employee_id"],
                    "anomaly_score": round(anomaly_score, 3),
                    "flagged_metrics": flags,
                })

        results.sort(key=lambda x: x["anomaly_score"], reverse=True)
        return json.dumps({
            "method": "zscore",
            "threshold": zscore_threshold,
            "flagged_employees": results[:top_n],
        })

    elif method == "isolation_forest":
        X = agg[feature_cols].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        clf = IsolationForest(n_estimators=200, contamination=0.15, random_state=42)
        clf.fit(X_scaled)

        scores = clf.decision_function(X_scaled)  # lower = more anomalous
        agg = agg.copy()
        agg["if_score"] = scores
        agg["is_outlier"] = clf.predict(X_scaled)  # -1 = outlier

        outliers = agg[agg["is_outlier"] == -1].sort_values("if_score")
        top = outliers.head(top_n)

        records = []
        for _, row in top.iterrows():
            records.append({
                "employee_id": row["employee_id"],
                "isolation_score": round(float(row["if_score"]), 4),
                "files_accessed_max": int(row["files_accessed_max"]),
                "emails_sent_max": int(row["emails_sent_max"]),
                "vpn_days": int(row["vpn_days"]),
                "after_hours_days": int(row["after_hours_days"]),
            })

        return json.dumps({
            "method": "isolation_forest",
            "outliers_found": len(outliers),
            "top_anomalies": records,
        })

    return json.dumps({"error": f"Unknown method: {method}"})
