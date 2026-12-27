"""Idempotent database seed script for Neon PostgreSQL or local SQLite.

Usage:
  python -m backend.app.seed                 # seeds from synthetic demo fixtures
  python -m backend.app.seed --reset         # clears and re-seeds cleanly
"""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import get_settings
from backend.app.db import get_engine, init_db
from backend.app.ml_service import MLService
from backend.app.models_db import Customer, CustomerScore, Product, Purchase, Recommendation
from ml.churn.features import TEST_SNAPSHOT, build_category_vocabs, build_snapshot_features
from ml.data.generate_synthetic_fixtures import draw_garment_image
from ml.recommend.recommender import compute_recent_popularity, recommend_for_customer


def _make_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.resize((96, 96), Image.Resampling.NEAREST).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def seed_database(
    database_url: str | None = None,
    fixtures_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
    max_customers: int = 2000,
    reset: bool = False,
) -> dict[str, int]:
    settings = get_settings()
    eng = get_engine(database_url or settings.normalized_database_url)
    init_db(eng)

    fix_dir = Path(fixtures_dir or settings.fixtures_dir)
    mod_dir = Path(models_dir or settings.models_dir)
    ml_svc = MLService(mod_dir)
    is_demo = settings.data_mode.lower() != "hm_sample"

    with Session(eng) as db:
        if reset:
            db.query(Recommendation).delete()
            db.query(CustomerScore).delete()
            db.query(Purchase).delete()
            db.query(Customer).delete()
            db.query(Product).delete()
            db.commit()
        elif db.scalar(select(Product.article_id).limit(1)) is not None:
            return {
                "products": db.query(Product).count(),
                "customers": db.query(Customer).count(),
                "purchases": db.query(Purchase).count(),
                "scores": db.query(CustomerScore).count(),
                "recommendations": db.query(Recommendation).count(),
                "skipped_existing": 1,
            }

        articles = pd.read_csv(fix_dir / "synthetic_articles.csv", dtype={"article_id": str, "product_code": str})
        customers = pd.read_csv(fix_dir / "synthetic_customers.csv", dtype={"customer_id": str})
        tx = pd.read_csv(fix_dir / "synthetic_transactions.csv", dtype={"customer_id": str, "article_id": str})
        tx["t_dat"] = pd.to_datetime(tx["t_dat"])

        # Precomputed embeddings (from ONNX model) if present, else compute live
        emb_npz = mod_dir / "demo_embeddings.npz"
        emb_map: dict[str, np.ndarray] = {}
        if emb_npz.exists():
            z = np.load(str(emb_npz), allow_pickle=False)
            for aid, vec in zip(z["article_ids"].tolist(), z["embeddings"], strict=True):
                emb_map[str(aid)] = vec.astype(np.float32)

        art_ids = articles["article_id"].tolist()
        pop_scores = compute_recent_popularity(tx, TEST_SNAPSHOT, art_ids, window_days=30)
        pop_map = {aid: float(p) for aid, p in zip(art_ids, pop_scores, strict=True)}

        products_objs = []
        emb_rows = []
        for _, row in articles.iterrows():
            aid = str(row["article_id"])
            img_path = fix_dir / str(row.get("image_relpath", ""))
            if img_path.exists():
                with Image.open(img_path) as im:
                    thumb_bytes = _make_png_bytes(im.convert("RGB"))
            else:
                rgb = (int(row.get("color_r", 100)), int(row.get("color_g", 110)), int(row.get("color_b", 120)))
                thumb_bytes = _make_png_bytes(draw_garment_image(str(row["product_group_name"]), rgb, size=96))

            if aid in emb_map:
                emb = emb_map[aid]
            elif ml_svc.vision_svc is not None:
                emb = ml_svc.vision_svc.predict(thumb_bytes)["embedding"].astype(np.float32)
            else:
                rng = np.random.default_rng(abs(hash(aid)) % (2**32))
                v = rng.normal(size=512).astype(np.float32)
                emb = v / np.linalg.norm(v)

            emb_rows.append(emb)
            products_objs.append(
                Product(
                    article_id=aid,
                    product_code=str(row["product_code"]),
                    prod_name=str(row["prod_name"]),
                    product_group_name=str(row["product_group_name"]),
                    department_name=str(row["department_name"]),
                    colour_group_name=str(row["colour_group_name"]),
                    base_price=float(row["base_price"]),
                    popularity_score=round(pop_map.get(aid, 0.0), 4),
                    thumbnail_bytes=thumb_bytes,
                    thumbnail_mime="image/png",
                    embedding_bytes=emb.astype(np.float32).tobytes(),
                    is_demo=is_demo,
                )
            )
        db.add_all(products_objs)
        db.flush()

        emb_matrix = np.vstack(emb_rows).astype(np.float32)
        id_to_idx = {aid: i for i, aid in enumerate(art_ids)}

        # Compute test snapshot features for customers (capped at max_customers)
        vocabs = ml_svc.churn_meta.get("vocabs") or build_category_vocabs(articles, customers)
        feats_df = build_snapshot_features(
            tx, articles, customers, TEST_SNAPSHOT, vocabs=vocabs, compute_labels=False
        )
        feats_df = feats_df.head(max_customers).reset_index(drop=True)
        ml_svc.median_60d_spend = float(feats_df["avg_60d_spend"].median()) if len(feats_df) else 0.14

        # Precompute past transactions strictly before TEST_SNAPSHOT for display & recommender
        past_tx = tx.loc[tx["t_dat"] < pd.Timestamp(TEST_SNAPSHOT)].copy()
        past_by_cust = {
            cid: grp.sort_values("t_dat")
            for cid, grp in past_tx.groupby("customer_id", sort=False)
        }
        alpha_vis = float(ml_svc.rec_meta.get("best_alpha_visual", 0.5))

        cust_objs = []
        for idx, row in feats_df.iterrows():
            cust_objs.append(
                Customer(
                    display_label=f"Customer #{1001 + int(idx)}",
                    external_key=str(row["customer_id"]),
                    age=None if pd.isna(row["age"]) else float(row["age"]),
                    club_member_status=str(row["club_member_status"]),
                    fashion_news_frequency=str(row["fashion_news_frequency"]),
                    fav_department=str(row["fav_department"]),
                    is_demo=is_demo,
                )
            )
        db.add_all(cust_objs)
        db.flush()

        purchase_objs = []
        score_objs = []
        rec_objs = []
        rng_offers = np.random.default_rng(42)

        for cust_obj, (_, row) in zip(cust_objs, feats_df.iterrows(), strict=True):
            ext_id = cust_obj.external_key
            offers_lately = int(rng_offers.choice([0, 0, 1, 2]))
            raw_feat = {
                "days_since_last_purchase": float(row["days_since_last_purchase"]),
                "purchase_days_30d": float(row["purchase_days_30d"]),
                "purchase_days_90d": float(row["purchase_days_90d"]),
                "purchase_days_180d": float(row["purchase_days_180d"]),
                "total_spend": float(row["total_spend"]),
                "avg_spend": float(row["avg_spend"]),
                "items_bought": float(row["items_bought"]),
                "avg_gap_days": None if pd.isna(row["avg_gap_days"]) else float(row["avg_gap_days"]),
                "days_since_first_purchase": float(row["days_since_first_purchase"]),
                "online_share": float(row["online_share"]),
                "unique_categories": float(row["unique_categories"]),
                "spend_trend_90v90": float(row["spend_trend_90v90"]),
                "age": None if pd.isna(row["age"]) else float(row["age"]),
                "avg_60d_spend": float(row["avg_60d_spend"]),
                "offers_lately": offers_lately,
            }
            extras = {
                "fav_department": cust_obj.fav_department,
                "club_member_status": cust_obj.club_member_status,
                "fashion_news_frequency": cust_obj.fashion_news_frequency,
            }
            scored = ml_svc.score_and_explain(raw_feat, extras)
            rl_offer = scored["rl_offer"]

            score_objs.append(
                CustomerScore(
                    customer_id=cust_obj.id,
                    snapshot_date=TEST_SNAPSHOT,
                    churn_prob=scored["churn_prob"],
                    risk_tier=scored["risk_tier"],
                    avg_60d_spend=float(row["avg_60d_spend"]),
                    revenue_at_risk=scored["revenue_at_risk"],
                    days_since_last_purchase=raw_feat["days_since_last_purchase"],
                    purchase_days_30d=raw_feat["purchase_days_30d"],
                    purchase_days_90d=raw_feat["purchase_days_90d"],
                    purchase_days_180d=raw_feat["purchase_days_180d"],
                    total_spend=raw_feat["total_spend"],
                    avg_spend=raw_feat["avg_spend"],
                    items_bought=raw_feat["items_bought"],
                    avg_gap_days=raw_feat["avg_gap_days"],
                    days_since_first_purchase=raw_feat["days_since_first_purchase"],
                    online_share=raw_feat["online_share"],
                    unique_categories=raw_feat["unique_categories"],
                    spend_trend_90v90=raw_feat["spend_trend_90v90"],
                    offers_lately=offers_lately,
                    reasons_json=json.dumps(scored["reasons"]),
                    rl_state=int(rl_offer["state_id"]),
                    recommended_action=str(rl_offer["recommended_action"]),
                    q_values_json=json.dumps(rl_offer["actions"]),
                )
            )

            # Purchase history (keep latest 18 items per customer to stay compact)
            c_tx = past_by_cust.get(ext_id)
            if c_tx is not None and len(c_tx):
                owned = set(c_tx["article_id"].astype(str).tolist())
                recent_bought = c_tx["article_id"].astype(str).tolist()[-10:]
                for _, prow in c_tx.tail(18).iterrows():
                    purchase_objs.append(
                        Purchase(
                            customer_id=cust_obj.id,
                            article_id=str(prow["article_id"]),
                            t_dat=prow["t_dat"].strftime("%Y-%m-%d"),
                            price=float(prow["price"]),
                            sales_channel_id=int(prow["sales_channel_id"]),
                        )
                    )
            else:
                owned, recent_bought = set(), []

            recs = recommend_for_customer(
                recent_bought_ids=recent_bought,
                owned_ids=owned,
                article_ids=art_ids,
                id_to_idx=id_to_idx,
                embeddings=emb_matrix,
                popularity_scores=pop_scores,
                alpha_visual=alpha_vis,
                top_k=6,
            )
            for rank, r in enumerate(recs, start=1):
                rec_objs.append(
                    Recommendation(
                        customer_id=cust_obj.id,
                        article_id=r["article_id"],
                        rank=rank,
                        score=r["score"],
                        visual_score=r["visual_score"],
                        popularity_score=r["popularity_score"],
                    )
                )

        db.add_all(score_objs)
        db.add_all(purchase_objs)
        db.add_all(rec_objs)
        db.commit()

        return {
            "products": len(products_objs),
            "customers": len(cust_objs),
            "purchases": len(purchase_objs),
            "scores": len(score_objs),
            "recommendations": len(rec_objs),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed WeaveSignal database from fixtures.")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--max-customers", type=int, default=2000)
    args = parser.parse_args()
    stats = seed_database(max_customers=args.max_customers, reset=args.reset)
    print(f"Seed complete: {stats}")
