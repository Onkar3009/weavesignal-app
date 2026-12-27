# WeaveSignal — 2.5-Minute Demo Video Script

*(Update exact numeric callouts from `models/metrics_summary.json` after each Kaggle real-data run.)*

## 0:00 – 0:25 · Hook & Problem
> "Online fashion stores lose repeat buyers quietly. Most dashboards stop at telling you *who* might leave. **WeaveSignal** closes the full retention loop in one free, deployed web app: **who** is churning and why (ML), **what** items match their style (DL), and **which offer** is worth the margin (RL)."

## 0:25 – 0:50 · Architecture & Free Constraints
- Show the **Demo Mode** banner (honesty about synthetic vs H&M competition licensing).
- Mention the architecture: Kaggle GPU for training → exports LightGBM `.txt` + dual-output ResNet18 ONNX + Q-table → FastAPI + ONNX Runtime (**no PyTorch on the server**, fits under 512 MB RAM on Render Free) → Neon PostgreSQL → React/Vite/Tailwind on Vercel Hobby.

## 0:50 – 1:25 · Dashboard, Customers & What-If (ML)
- Open **Dashboard**: point out active cohort, high-risk share, total revenue at risk (`revenue units`), risk histogram, and top LightGBM `pred_contrib=True` reasons.
- Open **Customers → Customer page**: show the SVG risk gauge, plain-English explanations, move the **What-If sliders** (e.g., drop `days_since_last_purchase` from high to 5 days, bump 30d purchases), click **Rescore with Live LightGBM Model** — risk and suggested offer update instantly.

## 1:25 – 1:50 · Product Studio (DL) & Recommendations
- Open **Product Studio**: click a catalog item or upload a photo (processed in memory, never saved). Show predicted category, confidence, and cosine-similar items from 512-d L2-normalized ONNX embeddings. Mention the phone-photo vs studio-catalogue caveat.

## 1:50 – 2:15 · Campaign Simulator (RL)
- Open **Campaign Simulator**: highlight the **SIMULATION ONLY** tag. Explain the 54-state MDP, 4 actions, fatigue, and discount habit penalty. Compare the Q-learning agent against all 5 baselines + the −50% / +50% sensitivity tests, then adjust gross margin or lift and click **Run Simulation**.

## 2:15 – 2:35 · Model Report & Honesty Wrap-Up
- Open **Model Report**: walk through baselines, LightGBM ablation without end-of-dataset club/news status, `product_code` vision split & ONNX parity diff, recommender vs 7-day popularity baseline, and limitations.
