# WeaveSignal Agent Working Rules

Read `docs/PROJECT_SPEC.md` before making changes. It is the single source of truth.

1. **Build in one run.** Do not pause for approval between steps. Only stop if truly blocked (missing login/key or something that costs money), and keep completing unrelated work meanwhile.
2. **Track progress.** Keep `docs/PROGRESS.md` updated (done, next, blocked) after each step so work can resume cleanly if interrupted.
3. **Record decisions.** Log engineering and modeling decisions in `docs/DECISIONS.md` in plain language so they can be explained in interviews.
4. **Zero cost.** Never introduce a paid service, library, or plan requiring a credit card.
5. **Never invent results.** Every metric in docs, UI, or README must come from code actually executed. Label synthetic fixture runs explicitly as synthetic.
6. **Never misrepresent synthetic data.** Always label simulated/synthetic data and the RL simulator clearly in both API responses and UI.
7. **Secrets & data safety.** Never commit dataset files, real product images, customer rows, `.env`, tokens, passwords, or raw CSVs (only tiny `tests/fixtures/synthetic_*.csv` and `synthetic_images/*.png` are allowed). Never ask the user to paste passwords or tokens into chat.
8. **Commit and push after each build step.**
9. **Keep changes focused.** Do not rewrite working code unnecessarily.
10. **Reference only.** Do not edit or copy unchanged code from the sibling `customer-churn-ml`, `fashion-mnist-cnn-dl`, or `frozenlake-qlearning-rl` folders.
11. **Server constraint.** No PyTorch in `backend/` or Docker image. Server inference uses LightGBM + ONNX Runtime + NumPy only, staying under 512 MB RAM.
