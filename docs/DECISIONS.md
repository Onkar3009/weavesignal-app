# WeaveSignal — Architectural & Modeling Decisions

Plain-English log of key decisions so they are easy to defend in technical interviews.

## 1. Training vs. Serving Split (No PyTorch on Server)
- **Decision:** Train ResNet18 on Kaggle GPU, export to ONNX, and serve with `onnxruntime` + NumPy + LightGBM booster text file on Render Free.
- **Why:** Render Free only gives **512 MB RAM**. PyTorch alone adds ~200–400 MB on top of Python/FastAPI, risking out-of-memory crashes. ONNX Runtime with `intra_op_num_threads=1` and a text-format LightGBM booster keeps runtime memory well under 512 MB.

## 2. Default to Demo Mode for Public Display
- **Decision:** Run the public hosted app in `DATA_MODE=demo` using synthetic customers and original repo-owned geometric SVG/PNG product visuals rather than redistributing raw H&M competition images or customer records.
- **Why:** H&M's Kaggle competition rules restrict data use to non-commercial/academic purposes and restrict public redistribution of raw competition files. Switching to an allowed H&M sample later only requires changing the seed input source and `DATA_MODE`.

## 3. Time-Based Splits for Churn (No Random Split)
- **Decision:** Train snapshots `2019-09-01`, `2019-11-01`, `2020-01-01`; validation `2020-03-01`; test `2020-07-01`. Every feature strictly filters `t_dat < T`.
- **Why:** Random splitting lets future purchases leak into the past, inflating metrics. We also enforce an explicit unit test checking zero rows with `t_dat >= T` are ever touched during feature computation, and we flag ROC-AUC > 0.95 as suspected leakage.

## 4. Customer Table Ablation (`club_member_status`, `fashion_news_frequency`)
- **Decision:** Train LightGBM both **with** and **without** `club_member_status` and `fashion_news_frequency` and report both side-by-side.
- **Why:** In H&M's dataset, `customers.csv` may reflect each customer's status at the **end** of the dataset (after the snapshot date `T`), which is a subtle form of temporal leakage.

## 5. Product Vision Split by `product_code`, Not `article_id`
- **Decision:** Group images by `product_code` when splitting train/val/test.
- **Why:** One garment sold in 5 colors has 5 different `article_id` values sharing the same `product_code`. Splitting by `article_id` would put a red shirt in train and the exact same blue shirt in test, artificially inflating accuracy.

## 6. LightGBM Native Text Format Instead of Pickle
- **Decision:** Export the LightGBM model with `booster.save_model("models/churn_lgbm.txt")` instead of `pickle`.
- **Why:** Pickle files are unsafe to load across untrusted boundaries and brittle across Python/scikit-learn versions. LightGBM's `.txt` booster is tiny, human-inspectable, fast to load, and natively supports `pred_contrib=True` for exact per-customer SHAP-style feature contributions.

## 7. Tabular Q-Learning Over Deep RL (54 States, 4 Actions)
- **Decision:** Keep RL as tabular Q-learning on 54 discrete states (3 churn risk × 3 recency × 3 offers lately × 2 value) and 4 actions (`nothing`, `rec_email`, `discount_10`, `discount_20`).
- **Why:** The dataset has no real offer/discount logs, so we must build a simulator on stated assumptions (`ml/rl/assumptions.yaml`). With 54 states × 4 actions = 216 Q-values, tabular Q-learning is fast, exact to inspect in the UI (we can show every action's Q-value), reproducible with fixed seeds, and easy to stress-test at −50% and +50% lift assumptions. Deep RL would add complexity without fixing simulator uncertainty.

## 8. SQLite Locally, Neon Pooled Postgres in Production
- **Decision:** Use SQLAlchemy with `DATABASE_URL` defaulting to local SQLite for CI/development and Neon pooled PostgreSQL in production.
- **Why:** CI and unit tests stay completely zero-setup and offline without touching any real database. Render's free Postgres expires after 30 days, while Neon Free provides permanent serverless Postgres with 1 GB storage.

## 9. Original Geometric SVG/PNG Catalog Assets for Demo Mode
- **Decision:** Generate clean, crisp, repo-owned product illustrations (saved into DB as PNG thumbnail bytes) instead of hotlinking third-party stock sites.
- **Why:** Zero copyright ambiguity, zero broken external URLs, zero CDN limits, and exact color/shape category correspondence so the visual similarity engine and Product Studio work deterministically even in offline/demo environments.

## 10. Custom Sliding-Window Rate Limiter & Magic-Byte Upload Checks
- **Decision:** Validate uploads by extension, size (≤5 MB), AND actual Pillow image header decoding (never writing uploads to disk), plus an in-memory per-IP sliding-window rate limiter on `/api/products/classify` and `/api/simulator/run`.
- **Why:** Prevents spoofed file uploads, disk bloat on ephemeral Render containers, and abuse of CPU-heavy endpoints with zero extra dependencies.

## 11. Synthetic Fixture Runs Always Clearly Tagged
- **Decision:** Until the Kaggle H&M notebooks run with real credentials, every model artifact and API response carries `data_source: "synthetic_demo"`, and the frontend displays a persistent Demo Mode banner.
- **Why:** Strict honesty—never present synthetic numbers as real H&M performance. Note: Python 3.12 is used locally instead of 3.14 because ML packages (`lightgbm`, `onnxruntime`, `torch`) have reliable prebuilt wheels on 3.12.
WeaveSignal reuses the existing project implementation and offline model exports. A separate project directory, SQLite database name and Git history keep the two projects independent.
