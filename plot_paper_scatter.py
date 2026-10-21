"""
plot_paper_scatter.py
=====================
Publication-quality scatter plots of Predicted vs. Real values
for all six HCP microstructural parameters, styled after
Figure 5 of Nagy et al. (Nanomaterials 2022, 12, 4407).

Usage
-----
  # From a saved dataset + model predictions:
  python plot_paper_scatter.py --data hcp_dataset.npz --pred predictions.npz

  # Quick demo (generates small dataset, trains fast XGBoost, plots):
  python plot_paper_scatter.py --demo --n 5000

Output
------
  paper_scatter_all.png   – 3×2 grid, one panel per parameter
  paper_scatter_<param>.png – individual high-res panels
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

# ── Aesthetic constants matching the Nanomaterials paper ──────────

PARAM_INFO = {
    "m":      {"label": r"Crystallite size median $m$ [nm]",
               "short": r"$m$ [nm]"},
    "sigma":  {"label": r"Log-normal variance $\sigma$",
               "short": r"$\sigma$"},
    "rho":    {"label": r"Dislocation density $\rho$ [nm$^{-2}$]",
               "short": r"$\rho$ [nm$^{-2}$]"},
    "R_star": {"label": r"Outer cut-off $R^*$ [nm]",
               "short": r"$R^*$ [nm]"},
    "alpha":  {"label": r"Stacking fault prob. $\alpha$",
               "short": r"$\alpha$"},
    "beta":   {"label": r"Twin fault prob. $\beta$",
               "short": r"$\beta$"},
}
PARAM_ORDER = ["m", "sigma", "rho", "R_star", "alpha", "beta"]


# ── Single scatter panel ──────────────────────────────────────────

def _scatter_panel(ax, y_true, y_pred, name, letter=None):
    """Draw one scatter panel styled like Figure 5."""
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # Subsample for readability
    n = len(y_true)
    if n > 2500:
        idx = np.random.default_rng(0).choice(n, 2500, replace=False)
        yt, yp = y_true[idx], y_pred[idx]
    else:
        yt, yp = y_true, y_pred

    lo = min(yt.min(), yp.min())
    hi = max(yt.max(), yp.max())
    margin = 0.06 * (hi - lo)

    # Identity line (orange, like the paper)
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
            color="#E8792B", lw=1.8, zorder=1)

    # Scatter dots (blue, semi-transparent)
    ax.scatter(yt, yp, s=10, alpha=0.45, edgecolors="none",
               color="#3C78B4", zorder=2)

    # Axis labels
    info = PARAM_INFO[name]
    ax.set_xlabel(f"Real {info['short']}", fontsize=11)
    ax.set_ylabel(f"Predicted {info['short']}", fontsize=11)

    # R² and RMSE annotation
    ax.text(0.05, 0.92, f"R² = {r2:.3f}\nRMSE = {rmse:.4f}",
            transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    # Subplot letter label (a), (b), …
    if letter:
        ax.text(0.02, 1.03, f"({letter})", transform=ax.transAxes,
                fontsize=13, fontweight="bold")

    ax.set_xlim(lo - margin, hi + margin)
    ax.set_ylim(lo - margin, hi + margin)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=9)


# ── Full 3×2 grid ────────────────────────────────────────────────

def plot_paper_scatter_all(y_true: np.ndarray,
                           y_pred: np.ndarray,
                           param_names: list[str],
                           out_dir: str = "."):
    """
    Create a publication-style 3×2 scatter grid and individual panels.

    Parameters
    ----------
    y_true, y_pred : (N, 6) arrays
    param_names    : list of 6 parameter name strings
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    letters = "abcdef"

    # ── Big grid figure ──
    fig, axes = plt.subplots(3, 2, figsize=(9, 12.5))
    axes = axes.flatten()

    for j, name in enumerate(param_names):
        _scatter_panel(axes[j], y_true[:, j], y_pred[:, j],
                       name, letter=letters[j])

    fig.suptitle("ML-XLPA (HCP): Predicted vs. Real — Test set",
                 fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    grid_path = out / "paper_scatter_all.png"
    fig.savefig(grid_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {grid_path}")

    # ── Individual high-res panels ──
    for j, name in enumerate(param_names):
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        _scatter_panel(ax, y_true[:, j], y_pred[:, j],
                       name, letter=letters[j])
        fig.tight_layout()
        p = out / f"paper_scatter_{name}.png"
        fig.savefig(p, dpi=250, bbox_inches="tight")
        plt.close(fig)
        print(f"  ✓ {p}")


# ── Demo mode: generate data → train fast XGBoost → plot ─────────

def _run_demo(n: int, out_dir: str):
    """Quick end-to-end: generate, train, predict, plot."""
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))

    from generate_dataset import generate_dataset
    from xgb_model import XGBMultiRegressor

    os.makedirs(out_dir, exist_ok=True)

    print("Step 1/3  Generating dataset …")
    patterns, labels = generate_dataset(
        n=n, out_path=f"{out_dir}/demo_dataset.npz",
        chunk=500, augment=True, verbose=True,
    )

    # Train / test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        patterns, labels, test_size=0.2, random_state=0,
    )

    print("\nStep 2/3  Training XGBoost …")
    model = XGBMultiRegressor(params={
        "n_estimators": 300, "max_depth": 6, "learning_rate": 0.1,
    })
    model.fit(X_train, y_train, X_test, y_test)

    print("\nStep 3/3  Plotting …")
    y_pred = model.predict(X_test)
    plot_paper_scatter_all(y_test, y_pred, PARAM_ORDER, out_dir=out_dir)
    print(f"\nDone — plots saved in {out_dir}/")


# ── CLI ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Publication-quality scatter plots (Figure 5 style)"
    )
    parser.add_argument("--data", type=str, default=None,
                        help="Path to .npz dataset")
    parser.add_argument("--pred", type=str, default=None,
                        help="Path to .npz with 'y_true' and 'y_pred'")
    parser.add_argument("--demo", action="store_true",
                        help="Run full demo: generate → train → plot")
    parser.add_argument("--n", type=int, default=5000,
                        help="Number of patterns for demo mode")
    parser.add_argument("--out-dir", type=str, default="paper_plots",
                        help="Output directory")
    args = parser.parse_args()

    if args.demo:
        _run_demo(args.n, args.out_dir)
    elif args.pred:
        d = np.load(args.pred)
        yt = d["y_true"]
        yp = d["y_pred"]
        names = list(d.get("param_names", PARAM_ORDER))
        plot_paper_scatter_all(yt, yp, names, out_dir=args.out_dir)
    else:
        parser.print_help()
        print("\nTip: use --demo for a quick end-to-end run.")