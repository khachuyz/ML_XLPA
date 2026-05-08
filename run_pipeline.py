"""
run_pipeline.py
===============
End-to-end ML-XLPA pipeline for HCP materials.

Stages
------
  1. Generate synthetic dataset              (generate_dataset.py)
  2. Train XGBoost + hyperparameter search   (train_xgb.py)
  3. Train 1D-CNN + optional grid search     (train_cnn.py)
  4. Compare models and produce final report (evaluate.py)

All outputs are placed in a timestamped results directory.

Usage
-----
  # Full pipeline, small dataset (quick test)
  python run_pipeline.py --n 2000 --xgb-trials 10 --cnn-epochs 30

  # Full pipeline, production scale
  python run_pipeline.py --n 100000 --optuna --xgb-trials 50 --cnn-grid

  # Skip data generation (use existing file)
  python run_pipeline.py --data hcp_dataset.npz
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def banner(msg: str):
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"  {msg}")
    print(bar)


def elapsed_str(t0: float) -> str:
    import time as _t
    sec = _t.time() - t0
    m, s = divmod(int(sec), 60)
    return f"{m}m {s}s"


# -------------------------------------------------------------------
# Main pipeline
# -------------------------------------------------------------------

def run_pipeline(
        # Data
        n_patterns:   int   = 10_000,
        data_path:    str | None = None,
        kappa_max:    float = 14.0,
        augment:      bool  = True,
        # XGBoost
        use_optuna:   bool  = False,
        xgb_trials:   int   = 30,
        # CNN
        cnn_grid:     bool  = False,
        cnn_epochs:   int   = 150,
        cnn_patience: int   = 25,
        # General
        out_root:     str   = "runs",
        seed:         int   = 42,
):
    ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_root) / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    log = {"timestamp": ts, "n_patterns": n_patterns, "seed": seed}
    t_pipeline = time.time()

    # ------------------------------------------------------------------
    # Stage 1: Dataset
    # ------------------------------------------------------------------
    banner("Stage 1 — Synthetic dataset generation")
    from generate_dataset import generate_dataset

    if data_path is None:
        data_path = str(out_dir / "hcp_dataset.npz")
        t0 = time.time()
        generate_dataset(
            n=n_patterns,
            out_path=data_path,
            kappa_max=kappa_max,
            augment=augment,
            seed=seed,
            verbose=True,
        )
        log["data_gen_time"] = elapsed_str(t0)
        print(f"  → {elapsed_str(t0)}")
    else:
        print(f"  Reusing existing dataset: {data_path}")
        log["data_path"] = data_path

    # ------------------------------------------------------------------
    # Stage 2: XGBoost
    # ------------------------------------------------------------------
    banner("Stage 2 — XGBoost training")
    from train_xgb import train_xgb

    xgb_dir = str(out_dir / "xgb")
    t0 = time.time()
    _, xgb_scores = train_xgb(
        data_path=data_path,
        use_optuna=use_optuna,
        n_trials=xgb_trials,
        out_dir=xgb_dir,
        seed=seed,
    )
    log["xgb_time"] = elapsed_str(t0)
    log["xgb_test_r2"] = {k: round(v["r2"], 4) for k, v in xgb_scores.items()}
    print(f"  → {elapsed_str(t0)}")

    # ------------------------------------------------------------------
    # Stage 3: CNN
    # ------------------------------------------------------------------
    banner("Stage 3 — 1D-CNN training")
    from train_cnn import train_cnn

    cnn_dir = str(out_dir / "cnn")
    t0 = time.time()
    _, cnn_scores = train_cnn(
        data_path=data_path,
        do_grid_search=cnn_grid,
        n_epochs=cnn_epochs,
        patience=cnn_patience,
        out_dir=cnn_dir,
        seed=seed,
    )
    log["cnn_time"] = elapsed_str(t0)
    log["cnn_test_r2"] = {k: round(v["r2"], 4) for k, v in cnn_scores.items()}
    print(f"  → {elapsed_str(t0)}")

    # ------------------------------------------------------------------
    # Stage 4: Comparison
    # ------------------------------------------------------------------
    banner("Stage 4 — Model comparison")
    from evaluate import compare_from_json, compare_models, print_scores

    compare_dir = str(out_dir / "comparison")
    Path(compare_dir).mkdir(exist_ok=True)

    compare_from_json(
        f"{xgb_dir}/scores_xgb.json",
        f"{cnn_dir}/scores_cnn.json",
        metric="r2",
        out_dir=compare_dir,
    )
    compare_from_json(
        f"{xgb_dir}/scores_xgb.json",
        f"{cnn_dir}/scores_cnn.json",
        metric="rmse",
        out_dir=compare_dir,
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    banner("Pipeline complete")
    log["total_time"] = elapsed_str(t_pipeline)

    print("\n  XGBoost test R²:")
    for k, v in log["xgb_test_r2"].items():
        print(f"    {k:<10} {v:.4f}")
    print("\n  CNN test R²:")
    for k, v in log["cnn_test_r2"].items():
        print(f"    {k:<10} {v:.4f}")
    print(f"\n  Total elapsed: {log['total_time']}")
    print(f"  Results → {out_dir}/")

    with open(out_dir / "pipeline_log.json", "w") as f:
        json.dump(log, f, indent=2)

    return log


# -------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="End-to-end ML-XLPA pipeline for HCP materials"
    )
    # Data
    parser.add_argument("--n",      type=int, default=10_000,
                        help="number of synthetic patterns to generate")
    parser.add_argument("--data",   type=str, default=None,
                        help="path to existing .npz (skip generation)")
    parser.add_argument("--kmax",   type=float, default=14.0)
    parser.add_argument("--no-augment", action="store_true")
    # XGBoost
    parser.add_argument("--optuna",     action="store_true",
                        help="run Optuna hyperparam search for XGBoost")
    parser.add_argument("--xgb-trials", type=int, default=30)
    # CNN
    parser.add_argument("--cnn-grid",     action="store_true",
                        help="run grid search for CNN hyperparams")
    parser.add_argument("--cnn-epochs",   type=int, default=150)
    parser.add_argument("--cnn-patience", type=int, default=25)
    # General
    parser.add_argument("--out",  type=str, default="runs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_pipeline(
        n_patterns=args.n,
        data_path=args.data,
        kappa_max=args.kmax,
        augment=not args.no_augment,
        use_optuna=args.optuna,
        xgb_trials=args.xgb_trials,
        cnn_grid=args.cnn_grid,
        cnn_epochs=args.cnn_epochs,
        cnn_patience=args.cnn_patience,
        out_root=args.out,
        seed=args.seed,
    )
