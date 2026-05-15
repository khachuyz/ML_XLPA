"""
plot_example_diffractograms.py
==============================
Visualise how each microstructural parameter changes the synthetic
HCP diffractogram shape (after preprocessing = what the ML model sees).

Generates two figures:
  - diffractogram_overview.png     – three example patterns at different regimes
  - diffractogram_variations.png   – 3×2 grid, each parameter swept individually

Usage
-----
  python plot_example_diffractograms.py                 # defaults
  python plot_example_diffractograms.py --out-dir figs  # custom output
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ── Default baseline parameters (Ti-like HCP) ───────────────────

BASELINE = dict(m=20.0, sigma=0.2, rho=0.015, R_star=10.0,
                alpha=0.02, beta=0.01)

# Sweep ranges for each parameter
SWEEPS = {
    "m":      {"values": [8, 15, 30, 55],
               "label": r"$m$ [nm]", "unit": "nm"},
    "sigma":  {"values": [0.05, 0.2, 0.5, 0.8],
               "label": r"$\sigma$", "unit": ""},
    "rho":    {"values": [0.002, 0.01, 0.03, 0.06],
               "label": r"$\rho$ [nm$^{-2}$]", "unit": "nm⁻²"},
    "R_star": {"values": [3, 8, 15, 25],
               "label": r"$R^*$ [nm]", "unit": "nm"},
    "alpha":  {"values": [0.0, 0.02, 0.05, 0.08],
               "label": r"$\alpha$", "unit": ""},
    "beta":   {"values": [0.0, 0.01, 0.03, 0.05],
               "label": r"$\beta$", "unit": ""},
}

KAPPA_MIN = 1.0
KAPPA_MAX = 14.0
N_OUT     = 1024


# ── Helper: generate + preprocess one pattern ────────────────────

def _make_preprocessed(gen, pp, **overrides):
    """Generate and preprocess one pattern using BASELINE with overrides."""
    p = {**BASELINE, **overrides}
    raw = gen.generate(p["m"], p["sigma"], p["rho"],
                       p["R_star"], p["alpha"], p["beta"])
    return pp.process_one(raw)


# ── Plot 1: Three example full diffractograms ────────────────────

def plot_overview(gen, pp, kappa_out, out_dir: str):
    """Three preprocessed diffractograms with very different parameters."""

    configs = [
        {"m": 50, "sigma": 0.05, "rho": 0.003, "R_star": 20,
         "alpha": 0.0, "beta": 0.0,
         "desc": "Large crystallites, low defects"},
        {"m": 20, "sigma": 0.2, "rho": 0.02, "R_star": 10,
         "alpha": 0.02, "beta": 0.01,
         "desc": "Medium crystallites, moderate defects"},
        {"m": 9, "sigma": 0.5, "rho": 0.05, "R_star": 5,
         "alpha": 0.06, "beta": 0.04,
         "desc": "Small crystallites, heavy defects"},
    ]
    colors = ["#2166AC", "#4DAF4A", "#D62728"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    for i, cfg in enumerate(configs):
        desc = cfg.pop("desc")
        raw = gen.generate(**cfg)
        processed = pp.process_one(raw)

        ax = axes[i]
        ax.plot(kappa_out, processed, color=colors[i], lw=1.0)
        ax.fill_between(kappa_out, 0, processed, color=colors[i], alpha=0.15)
        ax.set_ylabel("Intensity (norm.)", fontsize=10)
        ax.set_title(desc, fontsize=10, loc="left", style="italic")
        ax.text(0.02, 0.88, f"({chr(97+i)})", transform=ax.transAxes,
                fontsize=13, fontweight="bold")
        ax.set_xlim(kappa_out[0], kappa_out[-1])
        ax.set_ylim(bottom=0)

    axes[-1].set_xlabel(r"$\kappa = 1/d$ [nm$^{-1}$]", fontsize=11)
    fig.suptitle("Synthetic HCP diffractograms (preprocessed)",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    p = Path(out_dir) / "diffractogram_overview.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {p}")


# ── Plot 2: Sensitivity — one panel per parameter ────────────────

def plot_variations(gen, pp, kappa_out, out_dir: str):
    """
    3×2 grid.  In each panel one parameter is swept while the rest
    stay at BASELINE.  Overlaid curves show the effect.
    """
    param_order = ["m", "sigma", "rho", "R_star", "alpha", "beta"]
    letters = "abcdef"

    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    axes = axes.flatten()

    for j, name in enumerate(param_order):
        ax = axes[j]
        sweep = SWEEPS[name]
        vals = sweep["values"]
        cmap = matplotlib.colormaps.get_cmap("viridis").resampled(len(vals))

        for vi, v in enumerate(vals):
            processed = _make_preprocessed(gen, pp, **{name: v})
            lbl = f"{sweep['label']} = {v}"
            ax.plot(kappa_out, processed, color=cmap(vi), lw=1.0,
                    label=lbl)

        ax.set_xlim(kappa_out[0], kappa_out[-1])
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"$\kappa$ [nm$^{-1}$]", fontsize=9)
        ax.set_ylabel("Intensity (norm.)", fontsize=9)
        ax.set_title(f"Effect of {sweep['label']}", fontsize=10)
        ax.legend(fontsize=7, loc="upper right", framealpha=0.85)
        ax.text(0.02, 0.93, f"({letters[j]})", transform=ax.transAxes,
                fontsize=12, fontweight="bold")

    fig.suptitle("Sensitivity of HCP diffractogram to each parameter",
                 fontsize=13, y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    p = Path(out_dir) / "diffractogram_variations.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {p}")


# ── Entry point ──────────────────────────────────────────────────

def main(out_dir: str = "paper_plots"):
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from hcp_generator import HCPPatternGenerator
    from preprocessor import XRDPreprocessor

    print("Initialising HCP generator …")
    gen = HCPPatternGenerator()

    # Use the same preprocessing as the training pipeline
    pp = XRDPreprocessor(gen.kappa_grid, n_out=N_OUT,
                          kappa_min=KAPPA_MIN, kappa_max=KAPPA_MAX,
                          do_arpls=False)
    kappa_out = pp.kappa_out

    print("Plotting overview …")
    plot_overview(gen, pp, kappa_out, out_dir)

    print("Plotting parameter variations …")
    plot_variations(gen, pp, kappa_out, out_dir)

    print(f"\nDone — figures saved in {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot example synthetic HCP diffractograms"
    )
    parser.add_argument("--out-dir", type=str, default="paper_plots")
    args = parser.parse_args()
    main(args.out_dir)
