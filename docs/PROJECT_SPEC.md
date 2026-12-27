# WeaveSignal: full project spec and build prompt

You are the coding agent building this project with me. I am a 3rd year B.Tech IT student. Read this whole file before doing anything. It is the single source of truth.

## 0. Your working rules

1. **Build the whole project in one run.** Do not stop for approval between steps. Stop only if you truly cannot continue (a login or key is missing, or something would cost money), and keep doing all unrelated work meanwhile.
2. Start by reading this whole file, then write a short summary of the project and your plan in `docs/PROGRESS.md`, and begin.
3. Make reasonable decisions yourself and record them in `docs/DECISIONS.md` in simple words, so I can defend them in interviews.
4. Everything must cost **zero**. Never add a service, library or plan that is paid or needs a card. Check the provider's current page before using a free tier.
5. **Never invent results.** Every number in the README or UI comes from code that was actually run. If a model does badly, report it.
6. Never present simulated or synthetic data as real.
7. Never commit: dataset files, product images, customer rows, `.env`, tokens or passwords. Never ask me to paste a password or token into chat.
8. Commit and push after each build step, and keep `docs/PROGRESS.md` current (done, next, blocked). If the run is cut off (quota limit), I will say "continue": read that file and resume without redoing finished work.
9. Keep quota use low: small focused changes, no rewriting of working code.
10. You have my three old projects (churn, FrozenLake, Fashion-MNIST). Use them for reference only. Do not edit them or copy them in unchanged.

## 1. What we are building

**WeaveSignal** helps an online fashion store keep its customers. For each customer it answers:

1. Are they likely to stop buying, and why? (**ML**)
2. What products should we show them? (**DL**)
3. What should we offer them: nothing, recommendations, 10% off or 20% off? (**RL**)

It must be a working, hosted web app with real trained models. It must not depend on any other project of mine.

## 2. Architecture

```
Kaggle notebooks (free GPU): data prep, training, evaluation
        |  exports models + metrics
        v
FastAPI backend (Render)  <-->  PostgreSQL (Neon)
        ^
        |  REST/JSON
React frontend (Vercel)
```

Training happens on Kaggle. The server only runs inference. Free server has 512 MB RAM and very little CPU, so **no PyTorch on the server**.

## 3. Free stack

| Job | Tool |
|---|---|
| Coding agent | Antigravity free plan (weekly quota) |
| Code and CI | GitHub public repo, GitHub Actions |
| Training | Kaggle notebooks with free GPU (needs phone verification) |
| Data/ML | Python, pandas or Polars, scikit-learn, LightGBM |
| DL | PyTorch and torchvision (training only), ONNX Runtime (server) |
| RL | NumPy, own tabular Q-learning |
| Backend | FastAPI, SQLAlchemy, Pydantic, pytest |
| Frontend | React, Vite, TypeScript, Tailwind CSS, Recharts |
| Database | Neon free PostgreSQL |
| Backend hosting | Render free web service (Docker) |
| Frontend hosting | Vercel Hobby (non-commercial use only) |

Do **not** use Hugging Face Docker/Gradio Spaces or Render's free Postgres (expires after 30 days).

## 4. Repository layout

```
weavesignal/
  AGENTS.md
  README.md
  docs/  PROJECT_SPEC.md  PROGRESS.md  DECISIONS.md
  notebooks/
  ml/    data/  churn/  vision/  recommend/  rl/
  backend/  app/  tests/  Dockerfile  requirements.txt
  frontend/ src/
  models/
  tests/fixtures/
  .github/workflows/ci.yml
  .env.example  .gitignore  render.yaml
```

## 5. Data

- Dataset: H&M Personalized Fashion Recommendations (Kaggle). Tables: `transactions_train.csv`, `articles.csv`, `customers.csv`, plus product images. Dates: 2018-09-20 to 2020-09-22.
- Licence check: default to **demo mode** with synthetic customers and openly licensed product images if public display is unclear/restricted.
- Sampling: 50,000 customers, random seed 42, full history. Image work uses top 10,000 best-selling products among them.
- Prices are scaled — call them "revenue units" in the UI.
- Process data inside Kaggle; do not download full image set to laptop.

## 6. Model 1: churn prediction (ML)

- Definition: at snapshot `T`, active = >=1 purchase in 180 days before `T`. Churn = 0 purchases in `[T, T+60)`.
- Time-based split: Train `2019-09-01`, `2019-11-01`, `2020-01-01`; Val `2020-03-01`; Test `2020-07-01`.
- Features strictly before `T`. Record early 2020 COVID shift.
- Features: days since last purchase, purchase days in 30/90/180d, total & avg spend, items bought, avg gap, days since first purchase, online share, unique categories, fav department, spend trend (last 90d vs prior 90d), age, club status, news frequency. Also train without club status & news frequency and compare.
- Models: majority, recency-only, logistic regression, LightGBM.
- Metrics: ROC-AUC, PR-AUC, precision/recall in riskiest 10%, Brier score, calibration curve. Tune on validation only; test once at the end.
- Explanations: LightGBM `pred_contrib=True` -> plain sentences.
- Revenue at risk: churn probability × average 60-day spend.
- Flag ROC-AUC > 0.95 as potential leakage.

## 7. Model 2: product images (DL)

- Pretrained ResNet18 fine-tuned on 10–20 product categories.
- Split by `product_code`, not `article_id`.
- Compare majority, frozen backbone + new head, fine-tuned.
- Metrics: accuracy, macro-F1, confusion matrix.
- Export to ONNX with two outputs: class scores and 512-d L2-normalized embedding. Test ONNX matches PyTorch.
- Similar items via cosine similarity in NumPy.

## 8. Recommendations

- Combine visual similarity to recent purchases with recent popularity, excluding owned items.
- Evaluate HitRate@12 and MAP@12 vs "most popular in the last week".
- Tune mixing weights on validation only.

## 9. Model 3: offer selection (RL)

- Simulator clearly labeled everywhere.
- State: churn risk (3) × recency (3) × offers lately (3) × value (2) = 54 states.
- Actions: nothing, recommendation email, 10% off, 20% off.
- Time: 1 step = 2 weeks, 1 episode = 12 steps.
- Assumptions in `ml/rl/assumptions.yaml` with comments.
- Tabular Q-learning with decaying epsilon-greedy.
- Baselines: never offer, always 10%, always 20%, random, "10% off if risk is high".
- Evaluation: mean discounted profit over 2,000 fresh episodes × 5 seeds, with spread.
- Sensitivity: lifts -50% and +50%, retrain, report honestly.

## 10. Backend

Endpoints:
- `GET /health`
- `GET /api/dashboard/summary`
- `GET /api/customers`
- `GET /api/customers/{id}`
- `POST /api/customers/{id}/what-if`
- `POST /api/products/classify`
- `GET /api/products/{id}/similar`
- `GET /api/simulator/results`
- `POST /api/simulator/run`
- `GET /api/models`

Rules: validate all input; JPG/PNG/WEBP up to 5 MB, never saved; rate-limit uploads & simulator runs; strict CORS; env secrets; read-only demo no login.
DB tables: products (thumbnail bytes + embeddings bytes), customers (~2,000 from test snapshot), purchases, scores, recommendations. Total well under 1 GB. `seed` script using `DATABASE_URL`.
Memory budget: ≤ 512 MB.

## 11. Frontend

6 screens: Dashboard, Customers, Customer page, Campaign simulator, Product studio, Model report.
Clean, modern, responsive, loading/empty/error states, cold-start "waking up the server, about a minute" message.

## 12–14. Setup, Build Order, Hosting, Final Report

- One-time setup: GitHub (`gh auth login`), Kaggle (phone verification, H&M rules, API token), Neon, Render, Vercel.
- Render Free Docker (port `$PORT`, health `/health`, `DATABASE_URL`, `ALLOWED_ORIGIN`, sleeps 15 min idle).
- Vercel Hobby Vite (`VITE_API_URL`, SPA rewrite).
- Final report: live/repo links, what was built, measured metrics vs baselines, failures/skipped/uncertain, manual tasks remaining.
