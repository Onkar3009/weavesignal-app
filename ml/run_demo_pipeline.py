"""One-command reproducible WeaveSignal demo pipeline on clearly-labeled synthetic fixtures.

Generates synthetic fixtures (seed 42), trains and exports:
  1. Churn models (majority, recency-only, logreg, LightGBM full & no-status ablation)
  2. Vision model (ResNet18 majority, frozen-head, fine-tuned + dual-output ONNX + parity check)
  3. Hybrid visual + popularity recommender (val-tuned alpha, test HitRate@12 & MAP@12)
  4. Tabular Q-learning RL agent vs 5 baselines + -50%/+50% lift sensitivity tests

Every exported artifact is explicitly tagged `data_source: "synthetic_demo"`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.churn.train import train_and_export_churn
from ml.data.generate_synthetic_fixtures import generate_fixtures
from ml.recommend.recommender import tune_and_evaluate_recommender
from ml.rl.evaluate import train_and_export_rl
from ml.vision.inference import VisionONNXService


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WeaveSignal synthetic demo training pipeline.")
    parser.add_argument("--fixtures-dir", default="tests/fixtures")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--skip-vision-train", action="store_true", help="Reuse existing vision_model.onnx")
    parser.add_argument("--epochs-frozen", type=int, default=3)
    parser.add_argument("--epochs-finetune", type=int, default=4)
    parser.add_argument("--rl-train-episodes", type=int, default=8000)
    parser.add_argument("--rl-eval-episodes", type=int, default=2000)
    parser.add_argument("--rl-seeds", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=64)
    args = parser.parse_args()

    fixtures = Path(args.fixtures_dir)
    models = Path(args.models_dir)
    models.mkdir(parents=True, exist_ok=True)

    print("[1/5] Generating clearly-labeled synthetic fixtures (seed=42)...")
    f_stats = generate_fixtures(fixtures, n_customers=800, n_product_codes=60, seed=42, save_images=True)
    print(f"      Fixtures ready: {f_stats}")

    articles = pd.read_csv(fixtures / "synthetic_articles.csv", dtype={"article_id": str, "product_code": str})
    customers = pd.read_csv(fixtures / "synthetic_customers.csv", dtype={"customer_id": str})
    transactions = pd.read_csv(
        fixtures / "synthetic_transactions.csv",
        dtype={"customer_id": str, "article_id": str},
    )

    print("[2/5] Training churn models (time-based splits + ablation)...")
    churn_meta = train_and_export_churn(
        transactions, articles, customers, models_dir=models, data_source="synthetic_demo", seed=42
    )
    lgb_test = churn_meta["models"]["lightgbm_full"]["test"]
    print(
        f"      LightGBM (full) test: ROC-AUC={lgb_test['roc_auc']} PR-AUC={lgb_test['pr_auc']} "
        f"Brier={lgb_test['brier_score']} LeakageWarn={lgb_test['leakage_warning']}"
    )

    if not args.skip_vision_train:
        print("[3/5] Training vision ResNet18 (product_code split) + ONNX export...")
        from ml.vision.train import train_and_export_vision

        vision_meta = train_and_export_vision(
            articles=articles,
            images_root=fixtures,
            models_dir=models,
            image_size=args.image_size,
            epochs_frozen=args.epochs_frozen,
            epochs_finetune=args.epochs_finetune,
            batch_size=24,
            pretrained=False,  # Offline-safe on synthetic geometric fixtures; Kaggle notebooks use pretrained=True!
            data_source="synthetic_demo",
            seed=42,
        )
        chosen = vision_meta["chosen_model"]
        vtest = vision_meta["models"][chosen]["test"]
        print(
            f"      Chosen: {chosen} | acc={vtest['accuracy']} macro_f1={vtest['macro_f1']} "
            f"| ONNX parity max_diff={vision_meta['onnx_parity']['max_abs_diff_logits']}"
        )
    else:
        print("[3/5] Reusing existing ONNX model...")
        vision_meta = json.loads((models / "vision_meta.json").read_text(encoding="utf-8"))

    print("[4/5] Computing ONNX embeddings + evaluating hybrid recommender...")
    vis_svc = VisionONNXService(models / "vision_model.onnx", models / "vision_meta.json")
    art_ids = articles["article_id"].tolist()
    emb_list = []
    for rel in articles["image_relpath"].tolist():
        raw = (fixtures / rel).read_bytes()
        pred = vis_svc.predict(raw)
        emb_list.append(pred["embedding"])
    emb_matrix = np.vstack(emb_list).astype(np.float32)
    np.savez_compressed(models / "demo_embeddings.npz", article_ids=np.array(art_ids), embeddings=emb_matrix)

    rec_meta = tune_and_evaluate_recommender(
        transactions=transactions,
        article_ids=art_ids,
        embeddings=emb_matrix,
        val_snapshot="2020-03-01",
        test_snapshot="2020-07-01",
        models_dir=models,
        data_source="synthetic_demo",
    )
    hyb = rec_meta["test"]["hybrid_tuned"]
    pop = rec_meta["test"]["popularity_7d_baseline"]
    print(
        f"      Rec test MAP@12: pop7={pop['map_at_12']} hybrid={hyb['map_at_12']} "
        f"(beats_pop={rec_meta['beats_popularity_baseline']})"
    )

    print("[5/5] Training RL Q-learning agent + 5 baselines + +/-50% sensitivity...")
    rl_meta = train_and_export_rl(
        models_dir=models,
        train_episodes=args.rl_train_episodes,
        eval_episodes=args.rl_eval_episodes,
        n_seeds=args.rl_seeds,
        data_source="simulator_with_synthetic_anchors",
    )
    main_rl = rl_meta["main_run"]
    print(
        f"      RL winner: {main_rl['winner_label']} | agent={main_rl['policies']['q_learning']['mean_profit']:.5f} "
        f"vs best_baseline={main_rl['policies'][main_rl['best_baseline_key']]['mean_profit']:.5f}"
    )

    summary = {
        "data_source": "synthetic_demo",
        "is_real_hm_data": False,
        "banner": "Demo Mode: Models trained on clearly-labeled synthetic fixtures. Real H&M Kaggle notebooks are ready in notebooks/.",
        "fixtures_stats": f_stats,
        "churn_summary": {
            "lightgbm_full_test": churn_meta["models"]["lightgbm_full"]["test"],
            "lightgbm_no_status_test": churn_meta["models"]["lightgbm_no_status"]["test"],
            "logistic_test": churn_meta["models"]["logistic_regression"]["test"],
            "recency_test": churn_meta["models"]["recency_only"]["test"],
            "majority_test": churn_meta["models"]["majority_baseline"]["test"],
        },
        "vision_summary": {
            "chosen_model": vision_meta["chosen_model"],
            "pretrained_weights": vision_meta.get("pretrained_weights", False),
            "majority_test": vision_meta["models"]["majority_baseline"]["test"],
            "frozen_test": vision_meta["models"]["frozen_resnet18"]["test"],
            "finetuned_test": vision_meta["models"]["finetuned_resnet18"]["test"],
            "onnx_parity": vision_meta["onnx_parity"],
        },
        "recommender_summary": {
            "best_alpha_visual": rec_meta["best_alpha_visual"],
            "beats_popularity_baseline": rec_meta["beats_popularity_baseline"],
            "test": rec_meta["test"],
        },
        "rl_summary": {
            "is_simulation": True,
            "winner_label": main_rl["winner_label"],
            "agent_beats_all_baselines": main_rl["agent_beats_all_baselines"],
            "lift_vs_best_baseline_pct": main_rl["lift_vs_best_baseline_pct"],
            "main_policies": main_rl["policies"],
        },
    }
    (models / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! Exported summary to {models / 'metrics_summary.json'}")


if __name__ == "__main__":
    main()
