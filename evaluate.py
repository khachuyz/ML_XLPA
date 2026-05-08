"""
evaluate.py
===========
Evaluation utilities for ML-XLPA models.

Functions
---------
  print_scores      – pretty-print RMSE / R² table
  plot_scatter      – predicted vs. true scatter plot (one parameter)
  plot_scatter_all  – 2×3 grid of all six parameters
  plot_residuals    – histogram of prediction errors
  plot_loss_curve   – train / val MSE over epochs (CNN)
  compare_models    – side-by-side bar chart: XGBoost vs CNN

"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless rendering
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

PARAM_LABELS = {
    "m":      "Crystallite size median $m$ [nm]",
    "sigma":  r"Log-normal variance $\sigma$",
    "rho":    r"Dislocation density $\rho$ [nm$^{-2}$]",
    "R_star": r"Outer cut-off radius $R^*$ [nm]",
    "alpha":  r"Stacking fault prob. $\alpha$",
    "beta":   r"Twin fault prob. $\beta$",
}


# -------------------------------------------------------------------
# Console output
# -------------------------------------------------------------------

def print_scores(scores: dict, title: str = ""):
    """Pretty-print a scores dict returned by model.score()."""
    if title:
        print(f"\n{'='*50}")
        print(f"  {title}")
        print(f"{'='*50}")
    header = f"{'Parameter':<12}  {'RMSE':>12}  {'R²':>8}"
    print(header)
    print("-" * len(header))
    mean_r2 = 0.0
    for name, s in scores.items():
        print(f"{name:<12}  {s['rmse']:>12.5f}  {s['r2']:>8.4f}")
        mean_r2 += s["r2"]
    print("-" * len(header))
    print(f"{'Mean R²':<12}  {'':>12}  {mean_r2/len(scores):>8.4f}")


# -------------------------------------------------------------------
# Individual scatter plot
# -------------------------------------------------------------------

def plot_scatter(y_true: np.ndarray, y_pred: np.ndarray,
                 label: str = "param",
                 path: str | None = None,
                 max_points: int = 3000):
    """Scatter plot: true vs. predicted, with identity line and R²."""
    r2   = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # Subsample for readability
    if len(y_true) > max_points:
        idx = np.random.choice(len(y_true), max_points, replace=False)
        yt, yp = y_true[idx], y_pred[idx]
    else:
        yt, yp = y_true, y_pred

    lo = min(yt.min(), yp.min())
    hi = max(yt.max(), yp.max())

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(yt, yp, s=6, alpha=0.4, edgecolors="none", color="steelblue")
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Identity")
    xlabel = PARAM_LABELS.get(label, label)
    ax.set_xlabel(f"True  {xlabel}", fontsize=10)
    ax.set_ylabel(f"Predicted  {xlabel}", fontsize=10)
    ax.set_title(f"{label}  |  R² = {r2:.4f}  RMSE = {rmse:.4f}", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()

    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------
# All-parameters scatter grid
# -------------------------------------------------------------------

def plot_scatter_all(y_true: np.ndarray, y_pred: np.ndarray,
                     param_names: list[str],
                     path: str | None = None):
    """2×3 grid of scatter plots for all predicted parameters."""
    n = len(param_names)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()

    for j, name in enumerate(param_names):
        ax = axes[j]
        yt = y_true[:, j]
        yp = y_pred[:, j]
        r2 = r2_score(yt, yp)

        # Subsample
        idx = (np.random.choice(len(yt), min(2000, len(yt)), replace=False)
               if len(yt) > 2000 else np.arange(len(yt)))
        ax.scatter(yt[idx], yp[idx], s=5, alpha=0.3, edgecolors="none",
                   color="steelblue")
        lo = min(yt.min(), yp.min())
        hi = max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_xlabel(f"True {name}", fontsize=8)
        ax.set_ylabel(f"Pred {name}", fontsize=8)
        ax.set_title(f"R² = {r2:.3f}", fontsize=9)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("ML-XLPA: Predicted vs. True (test set)", fontsize=12, y=1.01)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------------
# Residual histogram
# -------------------------------------------------------------------

def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray,
                   label: str = "param",
                   path: str | None = None):
    """Histogram of (predicted − true) residuals."""
    residuals = y_pred - y_true
    mu = residuals.mean()
    sd = residuals.std()

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(residuals, bins=50, color="steelblue", edgecolor="white",
            alpha=0.8, density=True)
    ax.axvline(0, color="red", lw=1.5, ls="--")
    ax.set_xlabel(f"Residual  (predicted − true)  [{label}]", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title(f"{label}  |  μ={mu:.4f}  σ={sd:.4f}", fontsize=10)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------
# Loss curve (CNN)
# -------------------------------------------------------------------

def plot_loss_curve(train_losses: list[float], val_losses: list[float],
                    path: str | None = None):
    """Train and validation loss over epochs."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    epochs = np.arange(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train", color="steelblue")
    ax.plot(epochs, val_losses,   label="Val",   color="tomato")
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("MSE Loss", fontsize=10)
    ax.set_title("CNN Training Curve", fontsize=11)
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------
# Model comparison bar chart
# -------------------------------------------------------------------

def compare_models(scores_xgb: dict, scores_cnn: dict,
                   metric: str = "r2",
                   path: str | None = None):
    """Bar chart comparing XGBoost vs CNN per parameter."""
    params = list(scores_xgb.keys())
    vals_xgb = [scores_xgb[p][metric] for p in params]
    vals_cnn = [scores_cnn[p][metric] for p in params if p in scores_cnn]

    x = np.arange(len(params))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - w/2, vals_xgb, w, label="XGBoost", color="steelblue")
    if len(vals_cnn) == len(params):
        ax.bar(x + w/2, vals_cnn, w, label="1D-CNN", color="tomato")
    ax.set_xticks(x)
    ax.set_xticklabels(params, fontsize=10)
    ax.set_ylabel(metric.upper(), fontsize=11)
    ax.set_title(f"Model comparison — {metric.upper()} (test set)", fontsize=11)
    ax.legend()
    ax.axhline(0.88, color="grey", ls="--", lw=1, label="R²=0.88 target")
    if metric == "r2":
        ax.set_ylim(0, 1.05)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------
# Load saved score JSON files and compare
# -------------------------------------------------------------------

def compare_from_json(xgb_json: str, cnn_json: str,
                       metric: str = "r2",
                       out_dir: str = "."):
    """Read saved score JSON files and produce comparison plot."""
    with open(xgb_json) as f:
        sx = json.load(f)["test"]
    with open(cnn_json) as f:
        sc = json.load(f)["test"]

    compare_models(sx, sc, metric=metric,
                   path=f"{out_dir}/compare_{metric}.png")
    print(f"Saved comparison plot → {out_dir}/compare_{metric}.png")
