"""Plain-English per-customer churn explanations using LightGBM pred_contrib=True."""

from __future__ import annotations

from typing import Any

import numpy as np


def _describe_contribution(
    feature_name: str,
    value: float,
    contrib: float,
    extra: dict[str, Any] | None = None,
) -> str:
    """Convert a single feature value + log-odds contribution into a clear sentence."""
    direction = "increases" if contrib > 0 else "lowers"
    extra = extra or {}

    if feature_name == "days_since_last_purchase":
        days = int(round(value))
        if contrib > 0:
            return f"Last purchase was {days} days ago, which {direction} churn risk."
        return f"Bought recently ({days} days ago), which {direction} churn risk."
    if feature_name == "purchase_days_30d":
        n = int(round(value))
        return f"{n} shopping day(s) in the last 30 days {direction} churn risk."
    if feature_name == "purchase_days_90d":
        n = int(round(value))
        return f"{n} shopping day(s) in the last 90 days {direction} churn risk."
    if feature_name == "purchase_days_180d":
        n = int(round(value))
        return f"{n} shopping day(s) in the last 180 days {direction} churn risk."
    if feature_name == "spend_trend_90v90":
        pct = int(round(value * 100))
        if pct < -10:
            return f"Spending trend shifted down ({pct}% vs. prior 90 days), which {direction} risk."
        if pct > 10:
            return f"Spending trend grew (+{pct}% vs. prior 90 days), which {direction} risk."
        return f"Spending stayed steady ({pct:+d}% vs. prior 90 days), which {direction} risk."
    if feature_name == "avg_gap_days":
        if np.isnan(value):
            return f"Only one purchase day recorded so far, which {direction} churn risk."
        return f"Typical gap of {int(round(value))} days between orders {direction} churn risk."
    if feature_name == "total_spend":
        return f"Lifetime spend of {value:.2f} revenue units {direction} churn risk."
    if feature_name == "avg_spend":
        return f"Average item price of {value:.3f} revenue units {direction} churn risk."
    if feature_name == "items_bought":
        return f"{int(round(value))} total item(s) bought {direction} churn risk."
    if feature_name == "days_since_first_purchase":
        return f"Customer tenure of {int(round(value))} days {direction} churn risk."
    if feature_name == "online_share":
        return f"{int(round(value * 100))}% of purchases were online, which {direction} risk."
    if feature_name == "unique_categories":
        return f"Shops across {int(round(value))} product categories, which {direction} risk."
    if feature_name == "fav_department_code":
        dept = extra.get("fav_department", "their top department")
        return f"Favourite department ({dept}) {direction} churn risk."
    if feature_name == "age":
        if np.isnan(value):
            return f"Missing age profile {direction} churn risk."
        return f"Customer age ({int(round(value))}) {direction} churn risk."
    if feature_name == "club_status_code":
        status = extra.get("club_member_status", "current club status")
        return f"Club status ({status}) {direction} churn risk (note: may reflect end-of-dataset state)."
    if feature_name == "news_freq_code":
        freq = extra.get("fashion_news_frequency", "news setting")
        return f"Newsletter setting ({freq}) {direction} churn risk (note: may reflect end-of-dataset state)."

    return f"{feature_name} ({value:.2f}) {direction} churn risk."


def explain_predictions(
    booster: Any,
    x_matrix: np.ndarray,
    feature_names: list[str],
    extras: list[dict[str, Any]] | None = None,
    top_k: int = 4,
) -> list[list[dict[str, Any]]]:
    """Compute top-k plain-English reasons per row from LightGBM pred_contrib=True."""
    contribs = booster.predict(x_matrix, pred_contrib=True, num_threads=1)
    # contribs shape: (n_rows, n_features + 1); last col is base value (bias)
    results: list[list[dict[str, Any]]] = []
    for row_idx in range(contribs.shape[0]):
        row_c = contribs[row_idx, :-1]
        order = np.argsort(np.abs(row_c))[::-1][:top_k]
        extra = extras[row_idx] if extras else {}
        reasons = []
        for f_idx in order:
            f_name = feature_names[int(f_idx)]
            val = float(x_matrix[row_idx, int(f_idx)])
            c_val = float(row_c[int(f_idx)])
            reasons.append(
                {
                    "feature": f_name,
                    "value": None if np.isnan(val) else round(val, 4),
                    "impact": round(c_val, 4),
                    "direction": "risk_up" if c_val > 0 else "risk_down",
                    "sentence": _describe_contribution(f_name, val, c_val, extra),
                }
            )
        results.append(reasons)
    return results


def risk_tier(prob: float) -> str:
    """Bucket a churn probability into Low / Medium / High."""
    if prob >= 0.65:
        return "high"
    if prob >= 0.35:
        return "medium"
    return "low"

