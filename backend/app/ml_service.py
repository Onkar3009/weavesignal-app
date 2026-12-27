"""PyTorch-free ML/DL/RL inference service loaded once at API startup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml.churn.explain import explain_predictions, risk_tier
from ml.rl.simulator import (
    ACTION_LABELS,
    ACTION_NAMES,
    churn_to_bucket,
    describe_state,
    encode_state,
    recency_to_bucket,
    value_to_bucket,
)
from ml.vision.inference import VisionONNXService


class MLService:
    """Holds LightGBM booster, ONNX Runtime session, and RL Q-table in RAM (<150 MB typical)."""

    def __init__(self, models_dir: Path | str = "models"):
        self.models_dir = Path(models_dir)
        self.churn_booster: lgb.Booster | None = None
        self.churn_meta: dict[str, Any] = {}
        self.vision_svc: VisionONNXService | None = None
        self.vision_meta: dict[str, Any] = {}
        self.rec_meta: dict[str, Any] = {}
        self.rl_qtable: np.ndarray | None = None
        self.rl_results: dict[str, Any] = {}
        self.data_source: str = "synthetic_demo"
        self.median_60d_spend: float = 0.14
        self._load()

    def _load(self) -> None:
        churn_txt = self.models_dir / "churn_lgbm.txt"
        churn_json = self.models_dir / "churn_meta.json"
        if churn_txt.exists() and churn_json.exists():
            self.churn_booster = lgb.Booster(model_file=str(churn_txt))
            self.churn_meta = json.loads(churn_json.read_text(encoding="utf-8"))
            self.data_source = str(self.churn_meta.get("data_source", "synthetic_demo"))

        vis_onnx = self.models_dir / "vision_model.onnx"
        vis_json = self.models_dir / "vision_meta.json"
        if vis_onnx.exists() and vis_json.exists():
            self.vision_svc = VisionONNXService(vis_onnx, vis_json)
            self.vision_meta = self.vision_svc.meta

        rec_json = self.models_dir / "recommender_config.json"
        if rec_json.exists():
            self.rec_meta = json.loads(rec_json.read_text(encoding="utf-8"))

        rl_npy = self.models_dir / "rl_qtable.npy"
        rl_json = self.models_dir / "rl_results.json"
        if rl_npy.exists() and rl_json.exists():
            self.rl_qtable = np.load(str(rl_npy), allow_pickle=False)
            self.rl_results = json.loads(rl_json.read_text(encoding="utf-8"))

    @property
    def status_map(self) -> dict[str, bool]:
        return {
            "churn_lightgbm": self.churn_booster is not None,
            "vision_onnx": self.vision_svc is not None,
            "recommender": bool(self.rec_meta),
            "rl_qtable": self.rl_qtable is not None,
        }

    def score_and_explain(
        self,
        raw_features: dict[str, Any],
        extra_labels: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert self.churn_booster is not None, "Churn model not loaded"
        feat_names: list[str] = self.churn_meta["feature_names"]
        vocabs: dict[str, dict[str, int]] = self.churn_meta["vocabs"]
        medians: dict[str, float] = self.churn_meta["feature_medians"]

        row = []
        extra = dict(extra_labels or {})
        for f in feat_names:
            if f == "fav_department_code":
                v = float(vocabs["department_name"].get(str(extra.get("fav_department", "Unknown")), -1))
            elif f == "club_status_code":
                v = float(vocabs["club_member_status"].get(str(extra.get("club_member_status", "Unknown")), -1))
            elif f == "news_freq_code":
                v = float(vocabs["fashion_news_frequency"].get(str(extra.get("fashion_news_frequency", "Unknown")), -1))
            else:
                val = raw_features.get(f)
                v = float(medians.get(f, 0.0)) if val is None else float(val)
            row.append(v)

        x_mat = np.asarray([row], dtype=np.float64)
        prob = float(np.clip(self.churn_booster.predict(x_mat, num_threads=1)[0], 0.001, 0.999))
        reasons = explain_predictions(self.churn_booster, x_mat, feat_names, extras=[extra], top_k=5)[0]
        tier = risk_tier(prob)
        avg_60 = float(raw_features.get("avg_60d_spend", 0.0))
        rev_at_risk = round(prob * avg_60, 4)
        rl_offer = self.recommend_offer(
            churn_prob=prob,
            days_since_last=float(raw_features.get("days_since_last_purchase", 30.0)),
            offers_lately=int(raw_features.get("offers_lately", 0)),
            avg_60d_spend=avg_60,
        )
        return {
            "churn_prob": round(prob, 4),
            "risk_tier": tier,
            "revenue_at_risk": rev_at_risk,
            "reasons": reasons,
            "rl_offer": rl_offer,
        }

    def recommend_offer(
        self,
        churn_prob: float,
        days_since_last: float,
        offers_lately: int,
        avg_60d_spend: float,
    ) -> dict[str, Any]:
        c_b = churn_to_bucket(churn_prob)
        r_b = recency_to_bucket(days_since_last)
        o_b = max(0, min(2, int(offers_lately)))
        v_b = value_to_bucket(avg_60d_spend, self.median_60d_spend)
        state = encode_state(c_b, r_b, o_b, v_b)

        if self.rl_qtable is None:
            q_vals = [0.0, 0.0, 0.0, 0.0]
            best_idx = 0
        else:
            q_vals = [round(float(x), 5) for x in self.rl_qtable[state]]
            best_idx = int(np.argmax(self.rl_qtable[state]))

        return {
            "is_simulation": True,
            "state_id": state,
            "state_description": describe_state(state),
            "recommended_action": ACTION_NAMES[best_idx],
            "recommended_label": ACTION_LABELS[best_idx],
            "actions": [
                {
                    "action": ACTION_NAMES[i],
                    "label": ACTION_LABELS[i],
                    "q_value": q_vals[i],
                    "is_recommended": i == best_idx,
                }
                for i in range(4)
            ],
            "note": "Simulated discounted expected value (revenue units) learned in a synthetic environment under ml/rl/assumptions.yaml.",
        }

