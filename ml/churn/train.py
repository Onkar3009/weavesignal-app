"""Train, compare, ablate, calibrate, and export WeaveSignal churn models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.churn.features import (
    ALL_FEATURES,
    NUMERIC_FEATURES,
    TEST_SNAPSHOT,
    TRAIN_SNAPSHOTS,
    VAL_SNAPSHOT,
    build_category_vocabs,
    build_snapshot_features,
)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, top-10% precision/recall, Brier score, and calibration curve."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)

    roc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    pr = float(average_precision_score(y_true, y_prob)) if y_true.sum() > 0 else 0.0
    brier = float(brier_score_loss(y_true, y_prob))

    # Top 10% riskiest cohort
    k = max(1, int(np.ceil(len(y_true) * 0.10)))
    top_idx = np.argsort(y_prob)[::-1][:k]
    top_positives = int(y_true[top_idx].sum())
    total_positives = max(1, int(y_true.sum()))
    top10_precision = float(top_positives / k)
    top10_recall = float(top_positives / total_positives)

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    cal_points = [
        {"predicted": round(float(p), 4), "actual": round(float(t), 4)}
        for p, t in zip(prob_pred, prob_true, strict=True)
    ]

    return {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "top10_precision": round(top10_precision, 4),
        "top10_recall": round(top10_recall, 4),
        "brier_score": round(brier, 4),
        "calibration_curve": cal_points,
        "positive_rate": round(float(y_true.mean()), 4),
        "n_samples": int(len(y_true)),
        "leakage_warning": bool(roc > 0.95),
    }


def _train_lgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    seed: int = 42,
) -> tuple[lgb.Booster, dict[str, Any], float]:
    """Tune a small LightGBM grid on validation PR-AUC (test set is never touched here)."""
    grid = [
        {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 20, "colsample_bytree": 0.8},
        {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 30, "colsample_bytree": 0.8},
        {"num_leaves": 15, "learning_rate": 0.03, "min_child_samples": 40, "colsample_bytree": 0.9},
    ]
    dtrain = lgb.Dataset(x_train, label=y_train, feature_name=feature_names, free_raw_data=False)
    dval = lgb.Dataset(x_val, label=y_val, reference=dtrain, feature_name=feature_names, free_raw_data=False)

    best_booster = None
    best_params = None
    best_score = -1.0

    for params in grid:
        cfg = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "seed": seed,
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
            "deterministic": True,
            "force_col_wise": True,
            **params,
        }
        booster = lgb.train(
            cfg,
            dtrain,
            num_boost_round=400,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        val_pred = booster.predict(x_val, num_iteration=booster.best_iteration)
        val_pr = float(average_precision_score(y_val, val_pred)) if y_val.sum() > 0 else 0.0
        val_roc = float(roc_auc_score(y_val, val_pred)) if len(np.unique(y_val)) > 1 else 0.5
        score = 0.5 * val_pr + 0.5 * val_roc
        if score > best_score:
            best_score = score
            best_booster = booster
            best_params = {**params, "best_iteration": int(booster.best_iteration)}

    assert best_booster is not None and best_params is not None
    return best_booster, best_params, best_score


def train_and_export_churn(
    transactions: pd.DataFrame,
    articles: pd.DataFrame,
    customers: pd.DataFrame,
    models_dir: Path | str = "models",
    data_source: str = "synthetic_demo",
    seed: int = 42,
) -> dict[str, Any]:
    """Run full time-based churn training, ablation, and model export."""
    out = Path(models_dir)
    out.mkdir(parents=True, exist_ok=True)

    tx = transactions.copy()
    tx["t_dat"] = pd.to_datetime(tx["t_dat"])
    articles = articles.copy()
    articles["article_id"] = articles["article_id"].astype(str)
    customers = customers.copy()
    customers["customer_id"] = customers["customer_id"].astype(str)

    vocabs = build_category_vocabs(articles, customers)

    # Build strict time-based snapshots
    train_parts = []
    snapshot_stats = []
    for snap in TRAIN_SNAPSHOTS:
        df_s = build_snapshot_features(tx, articles, customers, snap, vocabs=vocabs, compute_labels=True)
        train_parts.append(df_s)
        snapshot_stats.append(
            {
                "split": "train",
                "snapshot_date": snap,
                "n_customers": int(len(df_s)),
                "churn_rate": round(float(df_s["churn"].mean()), 4) if len(df_s) else 0.0,
                "avg_spend": round(float(df_s["avg_60d_spend"].mean()), 4) if len(df_s) else 0.0,
                "note": "Early 2020 overlaps COVID-19 disruption." if snap.startswith("2020") else "",
            }
        )
    train_df = pd.concat(train_parts, ignore_index=True)

    val_df = build_snapshot_features(tx, articles, customers, VAL_SNAPSHOT, vocabs=vocabs, compute_labels=True)
    snapshot_stats.append(
        {
            "split": "validation",
            "snapshot_date": VAL_SNAPSHOT,
            "n_customers": int(len(val_df)),
            "churn_rate": round(float(val_df["churn"].mean()), 4) if len(val_df) else 0.0,
            "avg_spend": round(float(val_df["avg_60d_spend"].mean()), 4) if len(val_df) else 0.0,
            "note": "Overlaps initial COVID-19 period (Mar-Apr 2020).",
        }
    )

    test_df = build_snapshot_features(tx, articles, customers, TEST_SNAPSHOT, vocabs=vocabs, compute_labels=True)
    snapshot_stats.append(
        {
            "split": "test",
            "snapshot_date": TEST_SNAPSHOT,
            "n_customers": int(len(test_df)),
            "churn_rate": round(float(test_df["churn"].mean()), 4) if len(test_df) else 0.0,
            "avg_spend": round(float(test_df["avg_60d_spend"].mean()), 4) if len(test_df) else 0.0,
            "note": "Held out; evaluated once after tuning on validation.",
        }
    )

    y_train = train_df["churn"].to_numpy(dtype=int)
    y_val = val_df["churn"].to_numpy(dtype=int)
    y_test = test_df["churn"].to_numpy(dtype=int)

    x_train_all = train_df[ALL_FEATURES].to_numpy(dtype=float)
    x_val_all = val_df[ALL_FEATURES].to_numpy(dtype=float)
    x_test_all = test_df[ALL_FEATURES].to_numpy(dtype=float)

    # 1. Baseline 1: always-predict-majority (constant prior probability)
    maj_prob = float(y_train.mean())
    maj_val = np.full(len(y_val), maj_prob)
    maj_test = np.full(len(y_test), maj_prob)

    # 2. Baseline 2: recency-only rule (days_since_last_purchase mapped linearly via train logistic)
    rec_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("lr", LogisticRegression())])
    rec_pipe.fit(train_df[["days_since_last_purchase"]].to_numpy(dtype=float), y_train)
    rec_val = rec_pipe.predict_proba(val_df[["days_since_last_purchase"]].to_numpy(dtype=float))[:, 1]
    rec_test = rec_pipe.predict_proba(test_df[["days_since_last_purchase"]].to_numpy(dtype=float))[:, 1]

    # 3. Baseline 3: Logistic Regression (tuned C on validation)
    best_lr, best_c, best_lr_val = None, 1.0, -1.0
    for c_val in (0.1, 0.5, 1.0, 3.0):
        lr_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(C=c_val, max_iter=500, random_state=seed)),
            ]
        )
        lr_pipe.fit(x_train_all, y_train)
        vp = lr_pipe.predict_proba(x_val_all)[:, 1]
        sc = float(roc_auc_score(y_val, vp)) if len(np.unique(y_val)) > 1 else 0.5
        if sc > best_lr_val:
            best_lr_val = sc
            best_lr = lr_pipe
            best_c = c_val
    assert best_lr is not None
    lr_val = best_lr.predict_proba(x_val_all)[:, 1]
    lr_test = best_lr.predict_proba(x_test_all)[:, 1]

    # 4a. LightGBM (ALL features including club_status & news_frequency)
    lgb_all, lgb_all_params, _ = _train_lgbm(x_train_all, y_train, x_val_all, y_val, ALL_FEATURES, seed=seed)
    lgb_all_val = lgb_all.predict(x_val_all, num_iteration=lgb_all.best_iteration)
    lgb_all_test = lgb_all.predict(x_test_all, num_iteration=lgb_all.best_iteration)

    # 4b. LightGBM ablation (WITHOUT end-of-dataset club_status & news_frequency)
    x_train_no = train_df[NUMERIC_FEATURES].to_numpy(dtype=float)
    x_val_no = val_df[NUMERIC_FEATURES].to_numpy(dtype=float)
    x_test_no = test_df[NUMERIC_FEATURES].to_numpy(dtype=float)
    lgb_no, lgb_no_params, _ = _train_lgbm(x_train_no, y_train, x_val_no, y_val, NUMERIC_FEATURES, seed=seed)
    lgb_no_val = lgb_no.predict(x_val_no, num_iteration=lgb_no.best_iteration)
    lgb_no_test = lgb_no.predict(x_test_no, num_iteration=lgb_no.best_iteration)

    # Save the safer ablation-free booster OR full? Keep full as primary AND save ablation separately
    # so UI/API explicitly reports the comparison!
    lgb_all.save_model(str(out / "churn_lgbm.txt"))
    lgb_no.save_model(str(out / "churn_lgbm_no_status.txt"))

    # Feature importances (gain)
    gains = lgb_all.feature_importance(importance_type="gain")
    feat_imp = sorted(
        [{"feature": f, "gain": round(float(g), 2)} for f, g in zip(ALL_FEATURES, gains, strict=True)],
        key=lambda x: x["gain"],
        reverse=True,
    )

    # Compute feature medians from train for safe imputation in live what-if rescoring
    medians = {
        f: round(float(np.nanmedian(train_df[f].to_numpy(dtype=float))), 4)
        for f in ALL_FEATURES
    }

    meta = {
        "data_source": data_source,
        "feature_names": ALL_FEATURES,
        "numeric_features_only": NUMERIC_FEATURES,
        "status_features": ["club_status_code", "news_freq_code"],
        "vocabs": vocabs,
        "feature_medians": medians,
        "best_iteration": int(lgb_all.best_iteration),
        "train_snapshots": TRAIN_SNAPSHOTS,
        "val_snapshot": VAL_SNAPSHOT,
        "test_snapshot": TEST_SNAPSHOT,
        "snapshot_stats": snapshot_stats,
        "feature_importance_gain": feat_imp,
        "models": {
            "majority_baseline": {
                "label": "Always Majority",
                "validation": evaluate_predictions(y_val, maj_val),
                "test": evaluate_predictions(y_test, maj_test),
            },
            "recency_only": {
                "label": "Recency-Only Rule",
                "validation": evaluate_predictions(y_val, rec_val),
                "test": evaluate_predictions(y_test, rec_test),
            },
            "logistic_regression": {
                "label": f"Logistic Regression (C={best_c})",
                "validation": evaluate_predictions(y_val, lr_val),
                "test": evaluate_predictions(y_test, lr_test),
            },
            "lightgbm_full": {
                "label": "LightGBM (All Features)",
                "params": lgb_all_params,
                "validation": evaluate_predictions(y_val, lgb_all_val),
                "test": evaluate_predictions(y_test, lgb_all_test),
            },
            "lightgbm_no_status": {
                "label": "LightGBM (No Club/News Ablation)",
                "params": lgb_no_params,
                "validation": evaluate_predictions(y_val, lgb_no_val),
                "test": evaluate_predictions(y_test, lgb_no_test),
            },
        },
        "limitations": [
            "Customer table fields (club_member_status, fashion_news_frequency) may reflect end-of-dataset state; compare LightGBM full vs no-status ablation.",
            "Early 2020 snapshots (2020-01-01, 2020-03-01) overlap COVID-19 retail shifts, which can alter baseline churn rates.",
            "Prices are scaled dataset values reported as 'revenue units', not real currency.",
            "If ROC-AUC exceeds 0.95 on real H&M data, treat as suspected leakage and investigate before relying on results.",
        ],
    }

    (out / "churn_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
