"""Backend API pytest suite covering all 10 endpoints, upload checks, caps, and live what-if."""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db_file = tmp_path_factory.mktemp("db") / "test_weavesignal.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    os.environ["ALLOWED_ORIGIN"] = "http://localhost:5173"
    os.environ["DATA_MODE"] = "demo"
    os.environ["MODELS_DIR"] = "models"
    os.environ["RATE_LIMIT_UPLOADS_PER_MIN"] = "100"
    os.environ["RATE_LIMIT_SIM_PER_MIN"] = "100"

    from backend.app.config import get_settings
    from backend.app.db import reset_engine_cache
    from backend.app.main import app, reset_ml_cache
    from backend.app.rate_limit import rate_limiter

    get_settings.cache_clear()
    reset_engine_cache()
    reset_ml_cache()
    rate_limiter.clear()

    from backend.app.seed import seed_database

    seed_database(database_url=os.environ["DATABASE_URL"], max_customers=120, reset=True)

    with TestClient(app) as c:
        yield c


def _png_bytes(color=(120, 60, 80)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_dashboard(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["db_counts"]["customers"] > 0

    d = client.get("/api/dashboard/summary")
    assert d.status_code == 200
    ds = d.json()
    assert ds["total_customers"] > 0
    assert len(ds["risk_histogram"]) == 10


def test_customers_list_detail_and_what_if(client):
    r = client.get("/api/customers?page=1&page_size=5&sort_by=churn_prob&order=desc")
    assert r.status_code == 200
    data = r.json()
    assert len(data["items"]) == 5
    cid = data["items"][0]["id"]

    det = client.get(f"/api/customers/{cid}")
    assert det.status_code == 200
    detail = det.json()
    assert len(detail["reasons"]) > 0
    assert detail["rl_offer"]["is_simulation"] is True
    assert len(detail["rl_offer"]["actions"]) == 4

    # Live rescoring with what-if sliders
    wi = client.post(
        f"/api/customers/{cid}/what-if",
        json={
            "days_since_last_purchase": 5,
            "purchase_days_30d": 4,
            "purchase_days_90d": 9,
            "purchase_days_180d": 15,
            "spend_trend_90v90": 0.5,
            "online_share": 0.8,
            "avg_60d_spend": 0.35,
            "offers_lately": 0,
        },
    )
    assert wi.status_code == 200
    assert 0.0 <= wi.json()["new_churn_prob"] <= 1.0

    # Missing customer -> 404
    assert client.get("/api/customers/999999").status_code == 404


def test_products_image_similar_and_classify_validation(client):
    prods = client.get("/api/products?limit=4")
    assert prods.status_code == 200
    aid = prods.json()["items"][0]["article_id"]

    img_r = client.get(f"/api/products/{aid}/image")
    assert img_r.status_code == 200
    assert img_r.headers["content-type"] == "image/png"

    sim = client.get(f"/api/products/{aid}/similar?top_k=4")
    assert sim.status_code == 200
    assert len(sim.json()["similar_items"]) == 4
    assert all(x["article_id"] != aid for x in sim.json()["similar_items"])

    # Valid upload
    sample_png = next(Path("tests/fixtures/synthetic_images").glob("*.png")).read_bytes()
    ok = client.post("/api/products/classify", files={"file": ("garment.png", sample_png, "image/png")})
    assert ok.status_code == 200
    assert len(ok.json()["similar_items"]) > 0

    # Reject bad extension
    bad_ext = client.post("/api/products/classify", files={"file": ("evil.exe", b"mz", "application/octet-stream")})
    assert bad_ext.status_code == 400

    # Reject spoofed bytes with .png extension
    spoof = client.post("/api/products/classify", files={"file": ("fake.png", b"not actually a png", "image/png")})
    assert spoof.status_code == 400

    # Reject oversized upload (>5 MB)
    huge = _png_bytes() + (b"0" * (5 * 1024 * 1024 + 10))
    too_big = client.post("/api/products/classify", files={"file": ("huge.png", huge, "image/png")})
    assert too_big.status_code == 413


def test_simulator_and_models_endpoints(client):
    sr = client.get("/api/simulator/results")
    assert sr.status_code == 200
    assert sr.json()["is_simulation"] is True
    assert "sensitivity" in sr.json()

    run = client.post(
        "/api/simulator/run",
        json={
            "gross_margin_rate": 0.45,
            "lift_rec_email": 0.04,
            "lift_discount_10": 0.09,
            "lift_discount_20": 0.14,
            "contact_cost_email": 0.001,
            "contact_cost_discount": 0.002,
            "fatigue_1": 0.7,
            "fatigue_2plus": 0.35,
            "lapsed_lift_multiplier": 0.45,
            "train_episodes": 300,
            "eval_episodes": 150,
            "n_seeds": 1,
        },
    )
    assert run.status_code == 200
    assert "q_learning" in run.json()["result"]["policies"]

    # Validation cap rejection
    bad_cap = client.post("/api/simulator/run", json={"eval_episodes": 999999})
    assert bad_cap.status_code == 422

    mr = client.get("/api/models")
    assert mr.status_code == 200
    body = mr.json()
    assert "churn" in body and "vision" in body and "recommender" in body and "rl" in body
