# WeaveSignal

An end-to-end **ML + DL + RL** fashion customer-retention platform built on a **$0 stack**.

For each customer, WeaveSignal answers three questions:
1. **Are they likely to stop buying, and why?** (**ML** — LightGBM + `pred_contrib=True` plain-English explanations + revenue at risk)
2. **What products should we show them?** (**DL** — ResNet18 fine-tuned → ONNX Runtime dual-output embeddings + hybrid recommender)
3. **What offer is worth the margin?** (**RL** — 54-state, 4-action tabular Q-learning agent inside an explicit assumption-driven simulator)

> **Honesty & Data Mode Notice (`DATA_MODE=demo`):**
> Current exported metrics and demo catalog visuals come from clearly-labeled **`synthetic_demo`** fixtures (seed `42`: 800 synthetic customers, 120 synthetic articles, 8,787 transactions, 120 repo-owned geometric garment PNGs). Real **H&M Personalized Fashion Recommendations** training notebooks (`50,000` customers, top `10,000` products, GPU ResNet18) are ready in [`notebooks/`](notebooks/) awaiting Kaggle API credentials.
>
> Prices are scaled values labeled **revenue units** (not real currency). The RL offer engine is a **SIMULATION** because H&M contains no real offer or discount logs.

---

On Windows, double-click **Start-WeaveSignal.cmd** and open **http://127.0.0.1:8765**. The first run installs dependencies and builds the dashboard.

## Live demo

Open [WeaveSignal on Render](https://weavesignal-app.onrender.com). The free service may take a minute to wake up. Render serves the dashboard and API together.

## Project background

The reference for the retail use case is [Fashion Retail Intelligence](https://github.com/basmalagamal/Fashion-Retail-Intelligence). WeaveSignal builds on the StyleLoop implementation. Explore the customer what-if analysis and campaign simulator to see how churn estimates, product matching and offer decisions fit together.

---

## Architecture

```text
Kaggle Notebooks (free GPU): data prep, training, evaluation
        │  exports models + metrics (no raw data / images in git)
        ▼
FastAPI Backend (Render Free, Docker, ≤512 MB RAM, NO PyTorch)
   ├── LightGBM booster (.txt) + pred_contrib explanations
   ├── ONNX Runtime (ResNet18 logits + 512-d L2-normalized embedding)
   ├── NumPy cosine similarity + hybrid recommender
   └── Tabular Q-learning RL policy (54 × 4) & interactive simulator
        ▲
        │  SQLAlchemy                    ▲  REST / JSON
        ▼                                │
Neon Free PostgreSQL             React + Vite + TypeScript
(local SQLite fallback)          Tailwind CSS + Recharts (Vercel Hobby)
```

---

## Measured Results (Current `synthetic_demo` Run)

*Every number below comes directly from running `python -m ml.run_demo_pipeline` (seed `42`). Zero invented values.*

### 1. Churn Prediction (ML — Strict Time-Based Split)
- Train snapshots: `2019-09-01` (n=620, churn=42.4%), `2019-11-01` (n=720, churn=44.6%), `2020-01-01` (n=741, churn=48.3%)
- Validation snapshot: `2020-03-01` (n=711, churn=55.1% — reflects early-2020 slowdown injected into synthetic fixtures)
- Test snapshot (evaluated once): `2020-07-01` (n=590, churn=53.4%)

| Model | ROC-AUC | PR-AUC | Top-10% Precision | Top-10% Recall | Brier Score |
|---|---:|---:|---:|---:|---:|
| Always Majority | 0.5000 | 0.5339 | 0.5593 | 0.1048 | 0.2554 |
| Recency-Only Rule | 0.4507 | 0.4939 | 0.4237 | 0.0794 | 0.2571 |
| Logistic Regression (`C=1.0`) | 0.5934 | 0.6415 | 0.7458 | 0.1397 | 0.2495 |
| LightGBM (All Features) | 0.6126 | 0.6639 | 0.7797 | 0.1460 | 0.2501 |
| LightGBM (No Club/News Ablation) | **0.6129** | **0.6691** | **0.8136** | **0.1524** | **0.2472** |

Temporal leakage check: `ROC-AUC ≤ 0.95` (`leakage_warning: false`), plus unit test `test_no_future_data_leakage_in_features` asserts injecting extreme rows dated `>= T` leaves every feature unchanged.

### 2. Product Vision (DL — ResNet18 → ONNX, `product_code` Split)
- 120 synthetic garment images across 12 categories (60 `product_code`s × 2 color variants; split 36 train / 12 val / 12 test codes with zero overlap).
- Note: local synthetic demo uses `pretrained=False` for offline reproducibility; Kaggle notebook `03_vision_training.ipynb` uses `pretrained=True` ImageNet weights on real H&M photos.

| Model | Test Accuracy | Test Macro-F1 | Test Samples |
|---|---:|---:|---:|
| Majority (`T-shirt`) | 0.0833 | 0.0128 | 24 |
| ResNet18 (Frozen Backbone + Head) | 0.1667 | 0.1144 | 24 |
| **ResNet18 (Fine-Tuned)** | **0.9583** | **0.9556** | 24 |

- ONNX parity vs PyTorch: `max |Δ logits| = 1.88e-6`, `max |Δ embedding| = 2.8e-7`, `L2 norm = 1.0`, file size **`42.65 MB`**.

### 3. Hybrid Recommender (Visual Similarity + Popularity)
- Validation-tuned visual weight: `α = 1.00` (test snapshot `2020-07-01`, 180 returning users, owned items excluded).

| Strategy | HitRate@12 | MAP@12 |
|---|---:|---:|
| Most Popular (Last 7 Days) | 0.1556 | 0.0186 |
| Visual Similarity Only | 0.4056 | 0.0643 |
| **Hybrid (`α = 1.00` visual)** | **0.4056** | **0.0643** |

*(Beats 7-day popularity on synthetic fixtures because customers have stable synthetic category preferences; real H&M behavior is much harder and must be evaluated via `04_recommender_eval.ipynb`.)*

### 4. RL Offer Selection (SIMULATION — 2,000 Fresh Episodes × 5 Seeds)
All assumptions live in [`ml/rl/assumptions.yaml`](ml/rl/assumptions.yaml).

| Policy (Nominal 1.0× Lifts) | Mean Discounted Profit | Std Spread |
|---|---:|---:|
| **Never Offer** *(winner)* | **0.06137** | ± 0.00129 |
| Q-Learning Agent (54 × 4) | 0.05970 | ± 0.00162 |
| 10% Off if High Risk | 0.05844 | ± 0.00139 |
| Random Policy | 0.05284 | ± 0.00135 |
| Always 10% Off | 0.04824 | ± 0.00131 |
| Always 20% Off | 0.03734 | ± 0.00082 |

**Lift Sensitivity Test (±50% Assumed Lifts):**

| Scenario | Winner | Q-Agent Mean | Best Baseline Mean | Q-Agent vs Best Baseline |
|---|---|---:|---:|---:|
| Conservative (−50% lifts) | Never Offer | 0.05489 | 0.06137 (Never Offer) | −10.56% |
| Nominal (1.0× lifts) | Never Offer | 0.05970 | 0.06137 (Never Offer) | −2.72% |
| Optimistic (+50% lifts) | **Q-Learning Agent** | **0.07224** | 0.06240 (10% Off if High Risk) | **+15.77%** |

**Takeaway:** Under conservative or nominal promo-lift assumptions, discounting erodes margin + creates fatigue, so `Never Offer` beats Q-learning. Only when lifts are +50% stronger does Q-learning clearly outperform every heuristic.

### Backend Runtime & Memory Verification
- **PyTorch installed in backend venv:** `False` (strictly LightGBM + ONNX Runtime + NumPy + FastAPI + SQLAlchemy).
- **Live uvicorn process-tree RAM (Windows, under `/health`, `/dashboard`, `/customers`, `/simulator`, and `/products/classify` ONNX inference):** `274.3 MB` Working Set (`325.1 MB` peak) — within the **512 MB** Render Free limit. *(Windows virtual commit reserve was `741 MB` due to BLAS/ORT arena reservation and local SQLite auto-seeding importing pandas; Linux Docker `--memory=512m` check pending Docker Desktop start.)*

---

## How to Run Locally

```powershell
# 1. Backend & tests (Python 3.12, PyTorch-free)
py -3.12 -m venv .venv-backend
.\.venv-backend\Scripts\pip install -r backend\requirements.txt pytest httpx ruff scikit-learn pandas
.\.venv-backend\Scripts\pytest -v tests backend\tests
.\.venv-backend\Scripts\ruff check ml backend tests

# 2. Start API (auto-seeds local SQLite demo DB on first run)
.\.venv-backend\Scripts\uvicorn backend.app.main:app --reload --port 8000

# 3. Frontend (in a second terminal)
cd frontend
npm install
npm run dev
```

To re-run the full synthetic demo training pipeline (requires PyTorch CPU + `onnx` in a separate training venv):

```powershell
py -3.12 -m venv .venv-train
.\.venv-train\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv-train\Scripts\pip install onnx onnxruntime lightgbm scikit-learn pandas Pillow PyYAML
.\.venv-train\Scripts\python -m ml.run_demo_pipeline
```

---

## Real H&M Kaggle Training & Hosting Checklist

1. **Kaggle:** Verify phone number (for free GPU), accept rules at `h-and-m-personalized-fashion-recommendations/rules`, save API token to `~/.kaggle/kaggle.json`, then run/push `notebooks/01`–`05` and replace `models/` with the exported real artifacts (keep raw data/images out of Git).
2. **Neon:** Create a free PostgreSQL project, put pooled `DATABASE_URL` in local `.env` and Render env vars, and run `python -m backend.app.seed` locally.
3. **Render:** New Web Service → connect `Onkar3009/weavesignal-app` → Docker (`render.yaml`) → Free instance → set `DATABASE_URL` and `ALLOWED_ORIGIN` → health check `/health`.
4. **Vercel:** Import `Onkar3009/weavesignal-app` → root `frontend` → Vite → set `VITE_API_URL` to Render URL → deploy (`vercel.json` handles SPA rewrites).

---

## Known Limitations

- Current artifacts are `synthetic_demo` — real H&M metrics require running the Kaggle notebooks with user credentials.
- `club_member_status` and `fashion_news_frequency` in H&M's customer table may reflect end-of-dataset state; both full and no-status ablation models are reported.
- Phone photos with cluttered backgrounds perform worse than studio catalogue images in Product Studio.
- RL offer values are **simulated** under explicit YAML assumptions, not estimated from randomized A/B tests.
- Free Render backend sleeps after 15 minutes idle (frontend shows a "waking up the server" banner automatically after 2.5 s).

---

## Resume Bullets (Measured `synthetic_demo` Numbers Only)

- Built **WeaveSignal**, an end-to-end fashion customer-retention platform (LightGBM churn, ResNet18→ONNX vision, hybrid recommender, 54-state tabular Q-learning RL) served via a PyTorch-free FastAPI + Neon PostgreSQL + React/TypeScript/Recharts app designed for a $0 free-tier stack (274 MB measured runtime working set, ≤512 MB budget).
- Implemented strict time-based churn snapshots with an automated future-leakage unit test, LightGBM `pred_contrib=True` plain-English explanations, and club/news ablation (`ROC-AUC 0.6129` vs `0.5000` majority baseline on synthetic fixtures; Kaggle H&M pipeline ready for 50k customers).
- Fine-tuned dual-output ResNet18 (`product_code`-grouped split, zero variant leakage) exported to a 42.65 MB ONNX model (`max |Δ logits| = 1.88e-6` vs PyTorch) powering in-memory image classification and 512-d cosine-similarity search (`MAP@12 0.0643` vs `0.0186` 7-day popularity on synthetic fixtures).
- Benchmarked a 54-state tabular Q-learning retention simulator against 5 baselines across 2,000 episodes × 5 seeds with ±50% lift sensitivity tests, honestly finding `Never Offer` outperforms Q-learning at nominal lifts (`0.06137` vs `0.05970`) while Q-learning leads by **+15.77%** at +50% lifts (`0.07224` vs `0.06240`).

