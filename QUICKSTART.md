# Quickstart — running the v2 pipeline locally

For your meeting today. All steps in a VS Code terminal inside the `ML_XLPA` folder.

## 1. Get the new script

Only one new file was added: `run_v2_pipeline.py`. Everything else it needs (`hcp_generator_v2.py`, `augmentation.py`, `preprocessor.py`) is already in the repo on GitHub.

- Download `run_v2_pipeline.py` from this chat (attached).
- Drop it into the ML_XLPA folder, next to `hcp_generator_v2.py`.

If your local repo is older than the Oct 21 commit, also pull the rest:
```bash
git pull
```

## 2. Install dependencies

If you haven't already:
```bash
pip install numpy scipy scikit-learn xgboost pybaselines optuna matplotlib pytest torch
```
`torch` is the only heavy one (~1 GB). If it's already installed, skip.

## 3. Verify the forward model

Quick sanity check that the physics tests still pass on your machine:
```bash
pytest -q test_forward_model.py
```
Expected: `17 passed in <2s`.

## 4. Smoke test — 5 seconds

Run the full pipeline on 1000 patterns. Should finish in under a minute and produce test R² around:
- log⟨x⟩_area ≈ 0.80–0.90
- rho ≈ 0.95+
- alpha, beta ≈ 0.85+

```bash
python run_v2_pipeline.py --n 1000 --epochs 5 --out results_v2_smoke
```

Check `results_v2_smoke/summary.md` and `results_v2_smoke/xgb_scatter.png`.

## 5. Full run — ~25 minutes on CPU

Reproduces the numbers in the Beamer briefing.
```bash
python run_v2_pipeline.py --n 50000 --epochs 25 --out results_v2
```

Output files:
- `results_v2/summary.md` — R² table (XGBoost + CNN) vs v1 baseline
- `results_v2/xgb_scatter.png` — XGBoost scatter, all 4 targets
- `results_v2/cnn_scatter.png` — CNN scatter, all 4 targets
- `results_v2/compare_v2_vs_v1.png` — bar chart against v1
- `results_v2/dataset.npz` — the 50k patterns (~140 MB; delete if space is tight)

### Options

- `--skip-cnn` — XGBoost only (~3 minutes total instead of ~25). Useful if the meeting is soon.
- `--n 10000` — faster run (~5 min, slightly lower R²).
- `--seed 42` — change the random seed; results should be qualitatively the same.

## 6. If something fails

- **`ImportError: hcp_generator_v2`** — `run_v2_pipeline.py` is not in the same folder as `hcp_generator_v2.py`. Move it.
- **`ImportError: xgboost` or similar** — repeat step 2.
- **CNN step hangs or crashes** — rerun with `--skip-cnn`; XGBoost alone already beats the v1 baseline by orders of magnitude.
- **Long CNN training** — reduce `--epochs 10`; the R² numbers drop by at most ~0.01.

## What to show the professor

- `briefing.pdf` (also attached)
- `results_v2/compare_v2_vs_v1.png` (on slide 5 of the briefing)
- `results_v2/xgb_scatter.png` (on slide 6 of the briefing)

The questions at the end of the briefing (real data? R* fix OK? CMWP setup?) are what to discuss.
