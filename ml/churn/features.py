"""Leakage-free feature engineering for WeaveSignal churn snapshots.

Definition:
- Snapshot date T
- Active cohort: customers with >= 1 purchase in [T - 180 days, T)
- Churn target (when labeled): 1 if 0 purchases in [T, T + 60 days), else 0
- Strictly forbids any transaction row with t_dat >= T in feature computation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRAIN_SNAPSHOTS = ["2019-09-01", "2019-11-01", "2020-01-01"]
VAL_SNAPSHOT = "2020-03-01"
TEST_SNAPSHOT = "2020-07-01"

ACTIVE_WINDOW_DAYS = 180
CHURN_HORIZON_DAYS = 60

NUMERIC_FEATURES = [
    "days_since_last_purchase",
    "purchase_days_30d",
    "purchase_days_90d",
    "purchase_days_180d",
    "total_spend",
    "avg_spend",
    "items_bought",
    "avg_gap_days",
    "days_since_first_purchase",
    "online_share",
    "unique_categories",
    "fav_department_code",
    "spend_trend_90v90",
    "age",
]

STATUS_FEATURES = [
    "club_status_code",
    "news_freq_code",
]

ALL_FEATURES = NUMERIC_FEATURES + STATUS_FEATURES


def build_category_vocabs(
    articles: pd.DataFrame, customers: pd.DataFrame
) -> dict[str, dict[str, int]]:
    """Build deterministic string->int vocabularies for categorical features."""
    depts = sorted(articles["department_name"].fillna("Unknown").astype(str).unique().tolist())
    clubs = sorted(customers["club_member_status"].fillna("Unknown").astype(str).unique().tolist())
    news = sorted(customers["fashion_news_frequency"].fillna("Unknown").astype(str).unique().tolist())
    return {
        "department_name": {k: i for i, k in enumerate(depts)},
        "club_member_status": {k: i for i, k in enumerate(clubs)},
        "fashion_news_frequency": {k: i for i, k in enumerate(news)},
    }


def _safe_mode_str(series: pd.Series) -> str:
    vc = series.dropna().astype(str).value_counts()
    return str(vc.index[0]) if len(vc) > 0 else "Unknown"


def build_snapshot_features(
    transactions: pd.DataFrame,
    articles: pd.DataFrame,
    customers: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    vocabs: dict[str, dict[str, int]] | None = None,
    compute_labels: bool = True,
) -> pd.DataFrame:
    """Compute customer-level churn features strictly from rows with t_dat < T.

    Also computes `avg_60d_spend` (revenue units) for Revenue at Risk calculations.
    """
    t = pd.Timestamp(snapshot_date)
    tx = transactions.copy()
    if not pd.api.types.is_datetime64_any_dtype(tx["t_dat"]):
        tx["t_dat"] = pd.to_datetime(tx["t_dat"])

    # Strict temporal boundary: past ONLY
    past = tx.loc[tx["t_dat"] < t].copy()
    if not past.empty:
        assert (past["t_dat"] < t).all(), "Temporal leakage detected in past transactions!"

    active_start = t - pd.Timedelta(days=ACTIVE_WINDOW_DAYS)
    active_ids = past.loc[past["t_dat"] >= active_start, "customer_id"].unique()
    if len(active_ids) == 0:
        return pd.DataFrame()

    past_active = past.loc[past["customer_id"].isin(active_ids)].copy()

    # Join article metadata for category / department features
    art_cols = articles[["article_id", "product_group_name", "department_name"]].copy()
    art_cols["article_id"] = art_cols["article_id"].astype(str)
    past_active["article_id"] = past_active["article_id"].astype(str)
    past_active = past_active.merge(art_cols, on="article_id", how="left")
    past_active["product_group_name"] = past_active["product_group_name"].fillna("Unknown")
    past_active["department_name"] = past_active["department_name"].fillna("Unknown")

    past_active["days_ago"] = (t - past_active["t_dat"]).dt.days
    assert (past_active["days_ago"] >= 1).all(), "days_ago must be >= 1 (strictly before T)"

    d30 = past_active.loc[past_active["days_ago"] <= 30]
    d90 = past_active.loc[past_active["days_ago"] <= 90]
    d_prev90 = past_active.loc[(past_active["days_ago"] > 90) & (past_active["days_ago"] <= 180)]
    d180 = past_active.loc[past_active["days_ago"] <= 180]

    grp = past_active.groupby("customer_id", sort=True)

    feat = pd.DataFrame({"customer_id": sorted(active_ids)})
    feat["snapshot_date"] = t.strftime("%Y-%m-%d")

    last_dt = grp["t_dat"].max()
    first_dt = grp["t_dat"].min()

    feat["days_since_last_purchase"] = feat["customer_id"].map((t - last_dt).dt.days).astype(float)
    feat["days_since_first_purchase"] = feat["customer_id"].map((t - first_dt).dt.days).astype(float)
    feat["total_spend"] = feat["customer_id"].map(grp["price"].sum()).astype(float)
    feat["avg_spend"] = feat["customer_id"].map(grp["price"].mean()).astype(float)
    feat["items_bought"] = feat["customer_id"].map(grp["article_id"].count()).astype(float)
    feat["online_share"] = feat["customer_id"].map(grp["sales_channel_id"].apply(lambda s: float((s == 2).mean()))).astype(float)
    feat["unique_categories"] = feat["customer_id"].map(grp["product_group_name"].nunique()).astype(float)

    # Distinct purchase days in 30 / 90 / 180 days
    feat["purchase_days_30d"] = feat["customer_id"].map(d30.groupby("customer_id")["t_dat"].nunique()).fillna(0.0).astype(float)
    feat["purchase_days_90d"] = feat["customer_id"].map(d90.groupby("customer_id")["t_dat"].nunique()).fillna(0.0).astype(float)
    feat["purchase_days_180d"] = feat["customer_id"].map(d180.groupby("customer_id")["t_dat"].nunique()).fillna(0.0).astype(float)

    # Average gap between distinct purchase days
    def _mean_gap(dates: pd.Series) -> float:
        uniq = np.sort(dates.unique())
        if len(uniq) < 2:
            return np.nan
        diffs = np.diff(uniq).astype("timedelta64[D]").astype(float)
        return float(diffs.mean())

    feat["avg_gap_days"] = feat["customer_id"].map(grp["t_dat"].apply(_mean_gap)).astype(float)

    # Spending trend: last 90d vs prior 90d
    s_last90 = feat["customer_id"].map(d90.groupby("customer_id")["price"].sum()).fillna(0.0)
    s_prev90 = feat["customer_id"].map(d_prev90.groupby("customer_id")["price"].sum()).fillna(0.0)
    feat["spend_trend_90v90"] = ((s_last90 - s_prev90) / (s_prev90 + 0.05)).clip(-5.0, 5.0).astype(float)

    # Customer's average 60-day spend over their active history (capped min 60d window)
    span_days = np.maximum(feat["days_since_first_purchase"].to_numpy(), 60.0)
    # Use spend in active 180d window scaled to 60d if span >= 180d, else total scaled to 60d
    denom_days = np.minimum(span_days, float(ACTIVE_WINDOW_DAYS))
    s_180 = feat["customer_id"].map(d180.groupby("customer_id")["price"].sum()).fillna(0.0).to_numpy()
    feat["avg_60d_spend"] = np.round(s_180 * (60.0 / denom_days), 4)

    # Favourite department
    fav_dept = grp["department_name"].apply(_safe_mode_str)
    feat["fav_department"] = feat["customer_id"].map(fav_dept).fillna("Unknown").astype(str)

    # Customer table attributes (note: club/news may reflect end-of-dataset state -> ablation tracks this)
    c_sub = customers[["customer_id", "age", "club_member_status", "fashion_news_frequency"]].copy()
    c_sub["customer_id"] = c_sub["customer_id"].astype(str)
    feat = feat.merge(c_sub, on="customer_id", how="left")
    feat["club_member_status"] = feat["club_member_status"].fillna("Unknown").astype(str)
    feat["fashion_news_frequency"] = feat["fashion_news_frequency"].fillna("Unknown").astype(str)
    feat["age"] = feat["age"].astype(float)

    if vocabs is None:
        vocabs = build_category_vocabs(articles, customers)

    dept_map = vocabs["department_name"]
    club_map = vocabs["club_member_status"]
    news_map = vocabs["fashion_news_frequency"]

    feat["fav_department_code"] = feat["fav_department"].map(lambda x: dept_map.get(x, -1)).astype(float)
    feat["club_status_code"] = feat["club_member_status"].map(lambda x: club_map.get(x, -1)).astype(float)
    feat["news_freq_code"] = feat["fashion_news_frequency"].map(lambda x: news_map.get(x, -1)).astype(float)

    if compute_labels:
        horizon_end = t + pd.Timedelta(days=CHURN_HORIZON_DAYS)
        future = tx.loc[(tx["t_dat"] >= t) & (tx["t_dat"] < horizon_end)]
        buyers = set(future["customer_id"].unique())
        feat["churn"] = (~feat["customer_id"].isin(buyers)).astype(int)

    return feat
