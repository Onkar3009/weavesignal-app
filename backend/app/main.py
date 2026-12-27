"""WeaveSignal FastAPI backend — PyTorch-free inference server (<= 512 MB RAM)."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from backend.app.config import get_settings
from backend.app.db import get_db, init_db
from backend.app.ml_service import MLService
from backend.app.models_db import Customer, CustomerScore, Product, Purchase, Recommendation
from backend.app.rate_limit import rate_limiter
from backend.app.schemas import (
    CustomerDetailResponse,
    CustomersPageResponse,
    HealthResponse,
    ProductClassifyResponse,
    ProductSummary,
    SimulatorAssumptionsOverride,
    WhatIfRequest,
    WhatIfResponse,
)
from ml.rl.evaluate import benchmark_all
from ml.rl.simulator import ACTION_LABELS, ACTION_NAMES, load_assumptions

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

_ml_service: MLService | None = None


def get_ml() -> MLService:
    global _ml_service
    if _ml_service is None:
        _ml_service = MLService(get_settings().models_path)
    return _ml_service


def reset_ml_cache() -> None:
    global _ml_service
    _ml_service = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    init_db()
    ml = get_ml()
    # Auto-seed local SQLite demo DB automatically if completely empty so first-time UX works cleanly
    if settings.normalized_database_url.startswith("sqlite"):
        from backend.app.seed import seed_database

        seed_database()
    # Cache median 60d spend from DB if populated
    try:
        db_gen = get_db()
        db = next(db_gen)
        try:
            spends = [float(x[0]) for x in db.query(CustomerScore.avg_60d_spend).all()]
            if spends:
                ml.median_60d_spend = float(np.median(spends))
        finally:
            db.close()
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).warning("Could not cache median 60d spend at startup: %s", exc)
    yield


settings = get_settings()
app = FastAPI(
    title="WeaveSignal API",
    version="1.0.0",
    description="Fashion customer retention API: LightGBM churn, ONNX ResNet18 vision, hybrid recommendations, and Q-learning offer simulator.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


def _product_to_schema(p: Product, **extras: Any) -> ProductSummary:
    return ProductSummary(
        article_id=p.article_id,
        product_code=p.product_code,
        prod_name=p.prod_name,
        product_group_name=p.product_group_name,
        department_name=p.department_name,
        colour_group_name=p.colour_group_name,
        base_price=round(float(p.base_price), 4),
        image_url=f"/api/products/{p.article_id}/image",
        **extras,
    )


def _action_label(action_name: str) -> str:
    try:
        return ACTION_LABELS[ACTION_NAMES.index(action_name)]
    except ValueError:
        return action_name


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _load_embedding_matrix(db: Session) -> tuple[list[str], np.ndarray, dict[str, Product]]:
    products = db.query(Product).all()
    if not products:
        return [], np.zeros((0, 512), dtype=np.float32), {}
    ids, vecs, by_id = [], [], {}
    for p in products:
        ids.append(p.article_id)
        vecs.append(np.frombuffer(p.embedding_bytes, dtype=np.float32))
        by_id[p.article_id] = p
    return ids, np.vstack(vecs).astype(np.float32), by_id


@app.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)):
    ml = get_ml()
    return HealthResponse(
        status="ok",
        data_mode=settings.data_mode,
        data_source=ml.data_source,
        models_loaded=ml.status_map,
        db_counts={
            "products": int(db.scalar(select(func.count(Product.article_id))) or 0),
            "customers": int(db.scalar(select(func.count(Customer.id))) or 0),
            "purchases": int(db.scalar(select(func.count(Purchase.id))) or 0),
            "scores": int(db.scalar(select(func.count(CustomerScore.customer_id))) or 0),
        },
    )


@app.get("/api/dashboard/summary")
def dashboard_summary(db: Session = Depends(get_db)):
    ml = get_ml()
    scores = db.query(CustomerScore).all()
    total_customers = len(scores)
    if total_customers == 0:
        return {
            "data_mode": settings.data_mode,
            "data_source": ml.data_source,
            "total_customers": 0,
            "high_risk_count": 0,
            "medium_risk_count": 0,
            "low_risk_count": 0,
            "avg_churn_prob": 0.0,
            "total_revenue_at_risk": 0.0,
            "risk_histogram": [],
            "top_reasons": [],
            "recommended_actions_split": [],
        }

    high = sum(1 for s in scores if s.risk_tier == "high")
    med = sum(1 for s in scores if s.risk_tier == "medium")
    low = sum(1 for s in scores if s.risk_tier == "low")
    avg_prob = float(np.mean([s.churn_prob for s in scores]))
    total_rev = float(np.sum([s.revenue_at_risk for s in scores]))

    # 10-bin risk distribution histogram
    probs = np.array([s.churn_prob for s in scores], dtype=float)
    edges = np.linspace(0.0, 1.0, 11)
    hist_counts, _ = np.histogram(probs, bins=edges)
    histogram = [
        {"range": f"{int(edges[i]*100)}-{int(edges[i+1]*100)}%", "count": int(hist_counts[i])}
        for i in range(10)
    ]

    # Top risk-increasing reasons across customers
    reason_counter: Counter[str] = Counter()
    for s in scores:
        for r in json.loads(s.reasons_json):
            if r.get("direction") == "risk_up":
                reason_counter[r["feature"]] += 1

    action_counter = Counter(s.recommended_action for s in scores)
    return {
        "data_mode": settings.data_mode,
        "data_source": ml.data_source,
        "snapshot_date": scores[0].snapshot_date,
        "total_customers": total_customers,
        "high_risk_count": high,
        "medium_risk_count": med,
        "low_risk_count": low,
        "avg_churn_prob": round(avg_prob, 4),
        "total_revenue_at_risk": round(total_rev, 2),
        "revenue_unit_note": "Prices are scaled H&M-style 'revenue units', not real currency.",
        "risk_histogram": histogram,
        "top_reasons": [
            {"feature": feat, "count": cnt, "share": round(cnt / total_customers, 3)}
            for feat, cnt in reason_counter.most_common(6)
        ],
        "recommended_actions_split": [
            {"action": k, "label": _action_label(k), "count": v}
            for k, v in action_counter.most_common()
        ],
    }


@app.get("/api/customers", response_model=CustomersPageResponse)
def list_customers(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    risk_tier: str | None = Query(None, pattern="^(low|medium|high)$"),
    search: str | None = Query(None, max_length=60),
    sort_by: str = Query("churn_prob", pattern="^(churn_prob|revenue_at_risk|days_since_last_purchase|avg_60d_spend)$"),
    order: str = Query("desc", pattern="^(asc|desc)$"),
    db: Session = Depends(get_db),
):
    q = db.query(Customer, CustomerScore).join(CustomerScore, Customer.id == CustomerScore.customer_id)
    if risk_tier:
        q = q.filter(CustomerScore.risk_tier == risk_tier)
    if search:
        term = f"%{search.strip()}%"
        q = q.filter((Customer.display_label.ilike(term)) | (Customer.fav_department.ilike(term)))

    total = q.count()
    sort_col = getattr(CustomerScore, sort_by)
    q = q.order_by(desc(sort_col) if order == "desc" else asc(sort_col))
    rows = q.offset((page - 1) * page_size).limit(page_size).all()

    items = [
        {
            "id": c.id,
            "display_label": c.display_label,
            "age": c.age,
            "fav_department": c.fav_department,
            "churn_prob": round(float(s.churn_prob), 4),
            "risk_tier": s.risk_tier,
            "avg_60d_spend": round(float(s.avg_60d_spend), 4),
            "revenue_at_risk": round(float(s.revenue_at_risk), 4),
            "days_since_last_purchase": round(float(s.days_since_last_purchase), 1),
            "purchase_days_90d": round(float(s.purchase_days_90d), 1),
            "recommended_action": s.recommended_action,
            "recommended_action_label": _action_label(s.recommended_action),
        }
        for c, s in rows
    ]
    total_pages = max(1, math.ceil(total / page_size))
    return CustomersPageResponse(
        data_mode=settings.data_mode,
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@app.get("/api/customers/{customer_id}", response_model=CustomerDetailResponse)
def get_customer_detail(customer_id: int, db: Session = Depends(get_db)):
    row = (
        db.query(Customer, CustomerScore)
        .join(CustomerScore, Customer.id == CustomerScore.customer_id)
        .filter(Customer.id == customer_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Customer not found")
    c, s = row

    purchase_rows = (
        db.query(Purchase, Product)
        .join(Product, Purchase.article_id == Product.article_id)
        .filter(Purchase.customer_id == customer_id)
        .order_by(desc(Purchase.t_dat))
        .limit(18)
        .all()
    )
    rec_rows = (
        db.query(Recommendation, Product)
        .join(Product, Recommendation.article_id == Product.article_id)
        .filter(Recommendation.customer_id == customer_id)
        .order_by(asc(Recommendation.rank))
        .all()
    )

    ml = get_ml()
    rl_offer = ml.recommend_offer(
        churn_prob=s.churn_prob,
        days_since_last=s.days_since_last_purchase,
        offers_lately=s.offers_lately,
        avg_60d_spend=s.avg_60d_spend,
    )

    return {
        "data_mode": settings.data_mode,
        "id": c.id,
        "display_label": c.display_label,
        "snapshot_date": s.snapshot_date,
        "churn_prob": round(float(s.churn_prob), 4),
        "risk_tier": s.risk_tier,
        "avg_60d_spend": round(float(s.avg_60d_spend), 4),
        "revenue_at_risk": round(float(s.revenue_at_risk), 4),
        "features": {
            "days_since_last_purchase": s.days_since_last_purchase,
            "purchase_days_30d": s.purchase_days_30d,
            "purchase_days_90d": s.purchase_days_90d,
            "purchase_days_180d": s.purchase_days_180d,
            "total_spend": round(s.total_spend, 4),
            "avg_spend": round(s.avg_spend, 4),
            "items_bought": s.items_bought,
            "avg_gap_days": s.avg_gap_days,
            "days_since_first_purchase": s.days_since_first_purchase,
            "online_share": round(s.online_share, 4),
            "unique_categories": s.unique_categories,
            "spend_trend_90v90": round(s.spend_trend_90v90, 4),
            "age": c.age,
            "fav_department": c.fav_department,
            "club_member_status": c.club_member_status,
            "fashion_news_frequency": c.fashion_news_frequency,
            "offers_lately": s.offers_lately,
        },
        "reasons": json.loads(s.reasons_json),
        "purchases": [
            {
                "t_dat": pu.t_dat,
                "price": round(float(pu.price), 4),
                "sales_channel_id": pu.sales_channel_id,
                "product": _product_to_schema(pr),
            }
            for pu, pr in purchase_rows
        ],
        "recommendations": [
            _product_to_schema(
                pr,
                score=r.score,
                visual_score=r.visual_score,
                popularity_score=r.popularity_score,
            )
            for r, pr in rec_rows
        ],
        "rl_offer": rl_offer,
    }


@app.post("/api/customers/{customer_id}/what-if", response_model=WhatIfResponse)
def customer_what_if(customer_id: int, payload: WhatIfRequest, db: Session = Depends(get_db)):
    row = (
        db.query(Customer, CustomerScore)
        .join(CustomerScore, Customer.id == CustomerScore.customer_id)
        .filter(Customer.id == customer_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Customer not found")
    c, s = row

    ml = get_ml()
    if ml.churn_booster is None:
        raise HTTPException(status_code=503, detail="Churn model is not loaded")

    merged = {
        "days_since_last_purchase": payload.days_since_last_purchase,
        "purchase_days_30d": payload.purchase_days_30d,
        "purchase_days_90d": max(payload.purchase_days_90d, payload.purchase_days_30d),
        "purchase_days_180d": max(payload.purchase_days_180d, payload.purchase_days_90d, payload.purchase_days_30d),
        "total_spend": s.total_spend,
        "avg_spend": s.avg_spend,
        "items_bought": s.items_bought,
        "avg_gap_days": s.avg_gap_days,
        "days_since_first_purchase": s.days_since_first_purchase,
        "online_share": payload.online_share,
        "unique_categories": s.unique_categories,
        "spend_trend_90v90": payload.spend_trend_90v90,
        "age": c.age,
        "avg_60d_spend": payload.avg_60d_spend,
        "offers_lately": payload.offers_lately,
    }
    extras = {
        "fav_department": c.fav_department,
        "club_member_status": c.club_member_status,
        "fashion_news_frequency": c.fashion_news_frequency,
    }
    scored = ml.score_and_explain(merged, extras)
    return WhatIfResponse(
        base_churn_prob=round(float(s.churn_prob), 4),
        new_churn_prob=scored["churn_prob"],
        delta_prob=round(scored["churn_prob"] - float(s.churn_prob), 4),
        risk_tier=scored["risk_tier"],
        revenue_at_risk=scored["revenue_at_risk"],
        reasons=scored["reasons"],
        rl_offer=scored["rl_offer"],
    )


@app.get("/api/products")
def list_sample_products(limit: int = Query(18, ge=1, le=60), db: Session = Depends(get_db)):
    items = db.query(Product).order_by(desc(Product.popularity_score)).limit(limit).all()
    return {
        "data_mode": settings.data_mode,
        "items": [_product_to_schema(p) for p in items],
    }


@app.get("/api/products/{article_id}/image")
def get_product_image(article_id: str, db: Session = Depends(get_db)):
    p = db.query(Product).filter(Product.article_id == article_id).first()
    if p is None:
        raise HTTPException(status_code=404, detail="Product not found")
    return Response(
        content=p.thumbnail_bytes,
        media_type=p.thumbnail_mime,
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/products/{article_id}/similar")
def get_similar_products(article_id: str, top_k: int = Query(6, ge=1, le=20), db: Session = Depends(get_db)):
    ml = get_ml()
    if ml.vision_svc is None:
        raise HTTPException(status_code=503, detail="Vision model is not loaded")
    ids, mat, by_id = _load_embedding_matrix(db)
    target = by_id.get(article_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Product not found")
    q_emb = np.frombuffer(target.embedding_bytes, dtype=np.float32)
    sims = ml.vision_svc.find_similar(q_emb, ids, mat, exclude_ids={article_id}, top_k=top_k)
    return {
        "data_mode": settings.data_mode,
        "product": _product_to_schema(target),
        "similar_items": [_product_to_schema(by_id[aid], similarity=sim) for aid, sim in sims],
    }


@app.post("/api/products/classify", response_model=ProductClassifyResponse)
async def classify_product_image(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = Query(6, ge=1, le=12),
    db: Session = Depends(get_db),
):
    rate_limiter.check(f"upload:{_client_ip(request)}", max_calls=settings.rate_limit_uploads_per_min, window_seconds=60.0)

    ml = get_ml()
    if ml.vision_svc is None:
        raise HTTPException(status_code=503, detail="Vision ONNX model is not loaded")

    filename = (file.filename or "").lower()
    if not any(filename.endswith(ext) for ext in ALLOWED_IMAGE_EXTS):
        raise HTTPException(status_code=400, detail="Only JPG, PNG, or WEBP images are accepted.")

    raw = await file.read(settings.max_upload_bytes + 1)
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail=f"Image exceeds the {settings.max_upload_mb} MB limit.")

    # Validate actual image bytes strictly in memory (never written to disk!)
    try:
        with Image.open(BytesIO(raw)) as im:
            fmt = (im.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(status_code=400, detail="Invalid image format. Only JPEG, PNG, and WEBP are allowed.")
            im.load()
            rgb_copy = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400, detail="Uploaded bytes could not be decoded as a valid image."
        ) from exc

    pred = ml.vision_svc.predict(rgb_copy)
    ids, mat, by_id = _load_embedding_matrix(db)
    sims = ml.vision_svc.find_similar(pred["embedding"], ids, mat, top_k=top_k)

    return ProductClassifyResponse(
        data_mode=settings.data_mode,
        predicted_category=pred["predicted_category"],
        confidence=pred["confidence"],
        top_predictions=pred["top_predictions"],
        similar_items=[_product_to_schema(by_id[aid], similarity=sim) for aid, sim in sims],
        note="Uploaded image was processed in memory and never saved. Phone photos with cluttered backgrounds may perform worse than studio catalogue images.",
    )


@app.get("/api/simulator/results")
def get_simulator_results():
    ml = get_ml()
    if not ml.rl_results:
        raise HTTPException(status_code=503, detail="RL simulation results not found")
    return ml.rl_results


@app.post("/api/simulator/run")
def run_custom_simulator(request: Request, payload: SimulatorAssumptionsOverride):
    rate_limiter.check(f"sim:{_client_ip(request)}", max_calls=settings.rate_limit_sim_per_min, window_seconds=60.0)

    train_ep = min(payload.train_episodes, settings.max_sim_train_episodes)
    eval_ep = min(payload.eval_episodes, settings.max_sim_episodes)
    n_seeds = min(payload.n_seeds, settings.max_sim_seeds)

    cfg = load_assumptions()
    cfg["economics"]["gross_margin_rate"] = payload.gross_margin_rate
    cfg["action_lift"]["rec_email"] = payload.lift_rec_email
    cfg["action_lift"]["discount_10"] = payload.lift_discount_10
    cfg["action_lift"]["discount_20"] = payload.lift_discount_20
    cfg["contact_costs"]["rec_email"] = payload.contact_cost_email
    cfg["contact_costs"]["discount_10"] = payload.contact_cost_discount
    cfg["contact_costs"]["discount_20"] = payload.contact_cost_discount
    cfg["fatigue_multiplier"] = [1.0, payload.fatigue_1, payload.fatigue_2plus]
    cfg["lapsed_lift_multiplier"] = payload.lapsed_lift_multiplier

    _, main_res = benchmark_all(
        cfg,
        lift_multiplier=1.0,
        train_episodes=train_ep,
        eval_episodes=eval_ep,
        n_seeds=n_seeds,
        base_seed=42,
    )
    return {
        "is_simulation": True,
        "disclaimer": "SIMULATION ONLY: Custom interactive run under your edited assumptions.",
        "assumptions": cfg,
        "result": main_res,
    }


@app.get("/api/models")
def get_models_report():
    ml = get_ml()
    return {
        "data_mode": settings.data_mode,
        "data_source": ml.data_source,
        "banner": (
            "Demo Mode: Models were trained and evaluated on clearly-labeled synthetic fixtures. "
            "Kaggle notebooks for the real 50k-customer H&M dataset are in notebooks/."
            if ml.data_source == "synthetic_demo"
            else "Real H&M 50k-customer training run artifacts loaded."
        ),
        "churn": ml.churn_meta,
        "vision": ml.vision_meta,
        "recommender": ml.rec_meta,
        "rl": ml.rl_results,
    }
