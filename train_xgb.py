"""
train_xgb.py
============
Train the XGBoost ML-XLPA model, with optional Optuna hyperparameter search.

Workflow
--------
  TRAIN set  (70 %) → model fitting  (+ early stopping on VAL)
  VAL   set  (10 %) → used for early stopping and Optuna metric
  TEST  set  (20 %) → held-out evaluation reported at the end

Usage
-----
  # Default run (fixed hyperparams)
  python train_xgb.py --data hcp_dataset.npz

  # With Optuna search (50 trials)
  python train_xgb.py --data hcp_dataset.npz --optuna --n-trials 50

  # Only specific output parameters (e.g., crystallite size + rho)
  python train_xgb.py --data hcp_dataset.npz --params m rho
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from xgb_model import XGBMultiRegressor, run_optuna_search
from evaluate import print_scores, plot_scatter, plot_residuals

PARAM_NAMES = ["m", "sigma", "rho", "R_star", "alpha", "beta"]


# -------------------------------------------------------------------
# Data loading helper
# -------------------------------------------------------------------

def load_data(path: str, target_params: list[str] | None = None):
    """
    Load patterns and labels from NPZ.

    Returns X (N, M), y (N, P), selected param names.
    """
    data = np.load(path)
    X = data["patterns"].astype(np.float32)

    all_labels = data["labels"].astype(np.float32)
    stored_names = (list(data["param_names"])
                    if "param_names" in data
                    else PARAM_NAMES[:all_labels.shape[1]])

    if target_params is not None:
        idxs = [stored_names.index(p) for p in target_params]
        y = all_labels[:, idxs]
        names = target_params
    else:
        y = all_labels
        names = stored_names

    print(f"Loaded: X {X.shape}, y {y.shape}  params: {names}")
    return X, y, names


# -------------------------------------------------------------------
# Main training routine
# -------------------------------------------------------------------

def train_xgb(
        data_path: str,
        target_params: list[str] | None = None,
        use_optuna: bool = False,
        n_trials: int = 50,
        train_frac: float = 0.70,
        val_frac: float = 0.10,
        out_dir: str = "results_xgb",
        xgb_params: dict | None = None,
        seed: int = 42,
):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # ---------- load data ----------
    X, y, names = load_data(data_path, target_params)
    n = len(X)
    n_val  = int(n * val_frac)
    n_test = int(n * 0.20)
    n_train= n - n_val - n_test

    X_tmp,  X_test, y_tmp,  y_test  = train_test_split(
        X, y, test_size=n_test, random_state=seed)
    X_train, X_val, y_train, y_val   = train_test_split(
        X_tmp, y_tmp, test_size=n_val, random_state=seed)

    print(f"\nSplit → train: {len(X_train)}  val: {len(X_val)}  "
          f"test: {len(X_test)}")

    # ---------- hyperparameter search ----------
    best_params = xgb_params or {}
    if use_optuna:
        print(f"\n[Optuna] Starting search with {n_trials} trials…")
        best_params = run_optuna_search(
            X_train, y_train, X_val, y_val,
            n_trials=n_trials,
        )
        with open(f"{out_dir}/best_xgb_params.json", "w") as f:
            json.dump(best_params, f, indent=2)
        print(f"Saved best params → {out_dir}/best_xgb_params.json")

    # ---------- final training ----------
    print("\n[Train] Fitting XGBoost with best params…")
    model = XGBMultiRegressor(best_params)
    model.fit(X_train, y_train, X_val, y_val)

    # ---------- evaluation ----------
    print("\n=== Validation set scores ===")
    val_scores = model.score(X_val, y_val)
    print_scores(val_scores)

    print("\n=== Test set scores ===")
    test_scores = model.score(X_test, y_test)
    print_scores(test_scores)

    # ---------- plots ----------
    y_pred = model.predict(X_test)
    for j, name in enumerate(names):
        plot_scatter(y_test[:, j], y_pred[:, j],
                     label=name,
                     path=f"{out_dir}/scatter_{name}.png")
        plot_residuals(y_test[:, j], y_pred[:, j],
                       label=name,
                       path=f"{out_dir}/residuals_{name}.png")

    # ---------- save model ----------
    model_path = f"{out_dir}/xgb_model.pkl"
    model.save(model_path)
    print(f"\n✓ Model saved → {model_path}")

    # Save score summary
    summary = {
        "val":  {k: {m: float(v) for m, v in s.items()}
                 for k, s in val_scores.items()},
        "test": {k: {m: float(v) for m, v in s.items()}
                 for k, s in test_scores.items()},
    }
    with open(f"{out_dir}/scores_xgb.json", "w") as f:
        json.dump(summary, f, indent=2)

    return model, test_scores


# -------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train XGBoost ML-XLPA model")
    parser.add_argument("--data",      type=str, required=True)
    parser.add_argument("--params",    nargs="+", default=None,
                        help="subset of param names to predict")
    parser.add_argument("--optuna",    action="store_true")
    parser.add_argument("--n-trials",  type=int, default=50)
    parser.add_argument("--out-dir",   type=str, default="results_xgb")
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    train_xgb(
        data_path=args.data,
        target_params=args.params,
        use_optuna=args.optuna,
        n_trials=args.n_trials,
        out_dir=args.out_dir,
        seed=args.seed,
    )
