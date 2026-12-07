"""
run_v2_pipeline.py
==================
End-to-end v2 pipeline for the final-semester synthetic study.

Design choices (steps 1-3 of the Oct 2026 plan):
  * hcp_generator_v2 (Bragg peaks present; 17/17 physics tests pass)
  * Realistic augmentation (cubic-paper level):
        pos_jitter = 0.002   (0.2% relative peak shift)
        int_jitter = 0.02    (2% intensity perturbation; via V2.generate)
        noise      = 1e-4    (0.01% Gaussian, 100x lower than v1 baseline)
  * Reduced output set with R* fixed:
        targets = [log <x>_area, rho, alpha, beta]
        (<x>_area = m exp(2.5 sigma^2); R* = 8 nm, as in the prototype)
  * XGBoost and 1D-CNN trained on the SAME train/test split for fair
    model-to-model comparison and against last semester's baseline
    (v1, 6 params, N=100k, R2: m=0.114, sigma=0.756, rho=0.084,
                              R*=0.085, alpha=0.145, beta=0.010).

Outputs land in results_v2/.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from hcp_generator_v2 import HCPPatternGeneratorV2, area_weighted_size


# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------
TARGETS = ["log<x>_area", "rho", "alpha", "beta"]
R_STAR_FIXED = 8.0          # nm; same as prototype
POS_JITTER   = 0.002
INT_JITTER   = 0.02
NOISE        = 1e-4

# For reference in the writeup
V1_BASELINE_R2 = {
    "m":     0.114,
    "sigma": 0.756,
    "rho":   0.084,
    "R_star":0.085,
    "alpha": 0.145,
    "beta":  0.010,
}


# -----------------------------------------------------------------------
# Dataset generation
# -----------------------------------------------------------------------
def generate_dataset(n: int, seed: int = 0, n_out: int = 768) -> tuple[np.ndarray, np.ndarray]:
    """Generate N v2 patterns and the matching 4-target label matrix."""
    rng = np.random.default_rng(seed)

    # Draw physical parameters (log-uniform sigma to span its scale)
    m      = rng.uniform(8.0, 60.0, n)
    sigma  = np.exp(rng.uniform(np.log(0.01), np.log(0.8), n))
    rho    = rng.uniform(0.001, 0.06, n)
    R_star = np.full(n, R_STAR_FIXED)
    alpha  = rng.uniform(0.0, 0.08, n)
    beta   = rng.uniform(0.0, 0.05, n)
    P      = np.column_stack([m, sigma, rho, R_star, alpha, beta])

    gen = HCPPatternGeneratorV2(n_out=n_out)
    X   = np.empty((n, len(gen.kappa_grid)), np.float32)

    t0 = time.time()
    for i in range(n):
        y = gen.generate(*P[i], rng=rng,
                         pos_jitter=POS_JITTER, int_jitter=INT_JITTER)
        y = y / y.max()
        X[i] = y + rng.normal(0.0, NOISE, y.shape)
        if (i + 1) % 2000 == 0 or i == n - 1:
            dt = time.time() - t0
            rate = (i + 1) / dt
            eta  = (n - i - 1) / rate
            print(f"  generated {i+1}/{n}  ({rate:.0f}/s, ETA {eta:.0f}s)", flush=True)

    # Four-target label matrix
    T = np.column_stack([
        np.log(area_weighted_size(P[:, 0], P[:, 1])),
        P[:, 2],   # rho
        P[:, 4],   # alpha
        P[:, 5],   # beta
    ])
    return X, T, P, gen.kappa_grid


# -----------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------
def train_xgb(Xtr, Ttr, Xte, Tte) -> tuple[np.ndarray, dict]:
    """One XGBoost per target; reports test R^2."""
    preds = np.empty_like(Tte)
    r2s   = {}
    for j, name in enumerate(TARGETS):
        m = XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.08,
                         subsample=0.8, colsample_bytree=0.6,
                         tree_method="hist", n_jobs=-1, random_state=0)
        m.fit(Xtr, Ttr[:, j])
        preds[:, j] = m.predict(Xte)
        r2s[name] = float(r2_score(Tte[:, j], preds[:, j]))
        print(f"  XGB {name:12s} R2 = {r2s[name]:.3f}", flush=True)
    return preds, r2s


def train_cnn(Xtr, Ttr, Xte, Tte, epochs: int = 40, batch: int = 256) -> tuple[np.ndarray, dict]:
    """Small 1D-CNN; multi-output. Falls back to sklearn MLP if torch missing."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        print("  [torch unavailable, using sklearn MLPRegressor fallback]")
        from sklearn.neural_network import MLPRegressor
        m = MLPRegressor(hidden_layer_sizes=(256, 128), max_iter=200,
                         early_stopping=True, random_state=0)
        m.fit(Xtr, Ttr)
        preds = m.predict(Xte)
        r2s = {n: float(r2_score(Tte[:, j], preds[:, j]))
               for j, n in enumerate(TARGETS)}
        for n, v in r2s.items():
            print(f"  MLP {n:12s} R2 = {v:.3f}", flush=True)
        return preds, r2s

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  CNN device: {device}")

    class CNN(nn.Module):
        def __init__(self, n_in: int, n_out: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1, 32, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(16),
                nn.Flatten(),
                nn.Linear(128 * 16, 256), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(256, n_out),
            )

        def forward(self, x):
            return self.net(x)

    # Standardise targets for stable training
    mu, sd = Ttr.mean(0), Ttr.std(0).clip(1e-6)
    Ttr_s = (Ttr - mu) / sd

    Xtr_t = torch.from_numpy(Xtr).float().unsqueeze(1)
    Ttr_t = torch.from_numpy(Ttr_s).float()
    Xte_t = torch.from_numpy(Xte).float().unsqueeze(1).to(device)

    loader = DataLoader(TensorDataset(Xtr_t, Ttr_t), batch_size=batch, shuffle=True)

    model = CNN(Xtr.shape[1], Ttr.shape[1]).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            l = loss_fn(model(xb), yb)
            l.backward(); opt.step()
            ep_loss += l.item() * len(xb)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"    epoch {ep+1:3d}/{epochs}  train MSE = {ep_loss/len(Xtr_t):.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        preds_s = model(Xte_t).cpu().numpy()
    preds = preds_s * sd + mu

    r2s = {n: float(r2_score(Tte[:, j], preds[:, j])) for j, n in enumerate(TARGETS)}
    for n, v in r2s.items():
        print(f"  CNN {n:12s} R2 = {v:.3f}", flush=True)
    return preds, r2s


# -----------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------
def scatter_plot(Tte, preds, out_path: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(4 * len(TARGETS), 4))
    for ax, j, name in zip(axes, range(len(TARGETS)), TARGETS):
        y, yh = Tte[:, j], preds[:, j]
        ax.scatter(y, yh, s=4, alpha=0.3)
        lo, hi = y.min(), y.max()
        ax.plot([lo, hi], [lo, hi], "r-", lw=1)
        ax.set_xlabel(f"true {name}"); ax.set_ylabel(f"pred {name}")
        ax.set_title(f"{name}  R² = {r2_score(y, yh):.3f}")
    fig.suptitle(title); fig.tight_layout()
    fig.savefig(out_path, dpi=120); plt.close(fig)
    print(f"  wrote {out_path}")


def comparison_bar(xgb_r2: dict, cnn_r2: dict, out_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # v1 vs v2 for shared targets (rho, alpha, beta); <x>_area is new
    labels = list(TARGETS)
    xgb_v = [xgb_r2[k] for k in labels]
    cnn_v = [cnn_r2[k] for k in labels]
    v1_v  = [None, V1_BASELINE_R2["rho"], V1_BASELINE_R2["alpha"], V1_BASELINE_R2["beta"]]

    import numpy as np
    x = np.arange(len(labels)); w = 0.27
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w, xgb_v, w, label="v2 XGBoost", color="#4C78A8")
    ax.bar(x,     cnn_v, w, label="v2 CNN",     color="#59A14F")
    ax.bar(x + w, [v if v is not None else 0 for v in v1_v], w,
           label="v1 XGBoost (baseline)", color="#E15759", alpha=0.75)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Test R²"); ax.set_ylim(0, 1.0)
    ax.axhline(0.8, color="gray", ls="--", lw=0.8, label="target (0.80)")
    ax.legend(); ax.set_title("v2 vs v1 baseline (shared parameters only)")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)
    print(f"  wrote {out_path}")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results_v2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--skip-cnn", action="store_true")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(exist_ok=True)

    print(f"[1/4] Generating {args.n} v2 patterns…")
    X, T, P_full, kappa = generate_dataset(args.n, args.seed)
    np.savez_compressed(out / "dataset.npz",
                        X=X.astype(np.float32), T=T.astype(np.float32),
                        P_full=P_full.astype(np.float32),
                        kappa=kappa.astype(np.float32),
                        targets=np.array(TARGETS))
    print(f"  saved {out}/dataset.npz  (X {X.shape}, T {T.shape})")

    Xtr, Xte, Ttr, Tte = train_test_split(X, T, test_size=0.2, random_state=1)
    print(f"  train {Xtr.shape}, test {Xte.shape}")

    print("[2/4] Training XGBoost…")
    xgb_preds, xgb_r2 = train_xgb(Xtr, Ttr, Xte, Tte)
    np.savez_compressed(out / "xgb_preds.npz", preds=xgb_preds, truth=Tte)
    scatter_plot(Tte, xgb_preds, str(out / "xgb_scatter.png"),
                 f"v2 XGBoost  (N={args.n})")

    cnn_r2 = {}
    if not args.skip_cnn:
        print("[3/4] Training CNN…")
        cnn_preds, cnn_r2 = train_cnn(Xtr, Ttr, Xte, Tte, epochs=args.epochs)
        np.savez_compressed(out / "cnn_preds.npz", preds=cnn_preds, truth=Tte)
        scatter_plot(Tte, cnn_preds, str(out / "cnn_scatter.png"),
                     f"v2 CNN  (N={args.n}, epochs={args.epochs})")
    else:
        cnn_r2 = {k: None for k in TARGETS}

    print("[4/4] Comparison vs v1 baseline…")
    if cnn_r2 and all(v is not None for v in cnn_r2.values()):
        comparison_bar(xgb_r2, cnn_r2, str(out / "compare_v2_vs_v1.png"))

    summary = {
        "n": args.n, "seed": args.seed,
        "augmentation": {"pos_jitter": POS_JITTER, "int_jitter": INT_JITTER,
                         "noise": NOISE},
        "R_star_fixed_nm": R_STAR_FIXED,
        "targets": TARGETS,
        "r2_xgb_v2": xgb_r2,
        "r2_cnn_v2": cnn_r2,
        "r2_xgb_v1_baseline_6param_N100k": V1_BASELINE_R2,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  wrote {out}/summary.json")

    # Markdown summary for the writeup
    lines = [
        "# v2 pipeline — results summary",
        "",
        f"- N patterns: **{args.n}**, train/test 80/20",
        f"- R* fixed at {R_STAR_FIXED} nm; 4 identifiable targets",
        f"- Augmentation: pos_jitter={POS_JITTER}, int_jitter={INT_JITTER}, noise={NOISE}",
        "",
        "## Test R² (v2)",
        "",
        "| Target | XGBoost | CNN |",
        "|---|---|---|",
    ]
    for k in TARGETS:
        xv = f"{xgb_r2[k]:.3f}"
        cv = f"{cnn_r2[k]:.3f}" if cnn_r2.get(k) is not None else "—"
        lines.append(f"| {k} | {xv} | {cv} |")
    lines += [
        "",
        "## v1 baseline (last semester, N=100k, 6 free params, XGBoost)",
        "",
        "| Target | R² | Target R² |",
        "|---|---|---|",
        "| m      | 0.114 | > 0.88 |",
        "| sigma  | 0.756 | > 0.90 |",
        "| rho    | 0.084 | > 0.80 |",
        "| R_star | 0.085 | > 0.75 |",
        "| alpha  | 0.145 | > 0.85 |",
        "| beta   | 0.010 | > 0.85 |",
    ]
    (out / "summary.md").write_text("\n".join(lines))
    print(f"  wrote {out}/summary.md")

    print("\nDone.")


if __name__ == "__main__":
    main()