"""
train_cnn.py
============
Train the 1-D CNN ML-XLPA model with optional hyperparameter grid search.

Workflow
--------
  TRAIN set (70 %) → gradient updates
  VAL   set (10 %) → early stopping + LR scheduler
  TEST  set (20 %) → final held-out evaluation

Hyperparameter grid search sweeps over:
  - learning rate
  - dropout
  - channel widths
  - fc_dim

Usage
-----
  # Default training
  python train_cnn.py --data hcp_dataset.npz

  # Grid search over key hyperparameters
  python train_cnn.py --data hcp_dataset.npz --grid-search

  # Adjust architecture
  python train_cnn.py --data hcp_dataset.npz --channels 32 64 128 256 --dropout 0.4
"""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np  
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from cnn_model import XRD1DCNN, CNNTrainer
from evaluate import print_scores, plot_scatter, plot_loss_curve

PARAM_NAMES = ["m", "sigma", "rho", "R_star", "alpha", "beta"]


# -------------------------------------------------------------------
# Data helpers
# -------------------------------------------------------------------

def load_split(data_path: str, seed: int = 42):
    """Load NPZ and return train/val/test splits as numpy arrays."""
    data = np.load(data_path)
    X = data["patterns"].astype(np.float32)
    y = data["labels"].astype(np.float32)

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.125, random_state=seed)   # 0.125 × 0.80 ≈ 0.10
    print(f"Loaded: {X.shape}  →  "
          f"train {X_train.shape[0]}  val {X_val.shape[0]}  test {X_test.shape[0]}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def to_loader(X, y, batch_size=256, shuffle=True):
    ds = TensorDataset(torch.tensor(X), torch.tensor(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# -------------------------------------------------------------------
# Single training run
# -------------------------------------------------------------------

def train_one(X_train, y_train, X_val, y_val,
               n_input, n_out,
               channels=(32, 64, 128, 256),
               fc_dim=512,
               dropout=0.3,
               lr=1e-3,
               weight_decay=1e-4,
               n_epochs=150,
               patience=25,
               batch_size=256,
               checkpoint="best_cnn.pt",
               verbose=True):
    """Train a single CNN configuration. Returns (trainer, val_loss)."""
    model   = XRD1DCNN(n_input=n_input, n_out=n_out,
                        channels=channels, fc_dim=fc_dim, dropout=dropout)
    trainer = CNNTrainer(model, lr=lr, weight_decay=weight_decay,
                          patience=patience, checkpoint=checkpoint)

    train_dl = to_loader(X_train, y_train, batch_size, shuffle=True)
    val_dl   = to_loader(X_val,   y_val,   batch_size, shuffle=False)

    trainer.fit(train_dl, val_dl, n_epochs=n_epochs, verbose=verbose)
    return trainer, trainer.best_val


# -------------------------------------------------------------------
# Hyperparameter grid search
# -------------------------------------------------------------------

def grid_search_cnn(X_train, y_train, X_val, y_val,
                     n_input, n_out, out_dir, seed=42):
    """
    Sweep a small hyperparameter grid and return best config.
    Metric: validation MSE loss.
    """
    GRID = {
        "lr":       [1e-3, 3e-4],
        "dropout":  [0.2, 0.4],
        "channels": [(32, 64, 128, 256), (64, 128, 256, 512)],
        "fc_dim":   [256, 512],
    }

    keys   = list(GRID.keys())
    combos = list(product(*[GRID[k] for k in keys]))

    print(f"\n[Grid search] {len(combos)} configurations to try…")
    results = []

    for i, vals in enumerate(combos):
        cfg = dict(zip(keys, vals))
        ckpt = f"{out_dir}/gs_ckpt_{i}.pt"
        print(f"\n  Config {i+1}/{len(combos)}: {cfg}")
        t0 = time.time()
        _, val_loss = train_one(
            X_train, y_train, X_val, y_val,
            n_input=n_input, n_out=n_out,
            channels=cfg["channels"], fc_dim=cfg["fc_dim"],
            dropout=cfg["dropout"], lr=cfg["lr"],
            n_epochs=80, patience=15, verbose=False,
            checkpoint=ckpt,
        )
        elapsed = time.time() - t0
        print(f"    val_loss={val_loss:.5f}  ({elapsed:.1f} s)")
        results.append({"config": cfg, "val_loss": val_loss, "ckpt": ckpt})

    results.sort(key=lambda r: r["val_loss"])
    best = results[0]
    print(f"\n[Grid search] Best config: {best['config']}")
    print(f"  val_loss = {best['val_loss']:.5f}")
    return best["config"]


# -------------------------------------------------------------------
# Main routine
# -------------------------------------------------------------------

def train_cnn(
        data_path: str,
        do_grid_search: bool = False,
        channels: tuple = (32, 64, 128, 256),
        fc_dim: int = 512,
        dropout: float = 0.3,
        lr: float = 1e-3,
        n_epochs: int = 200,
        patience: int = 30,
        batch_size: int = 256,
        out_dir: str = "results_cnn",
        seed: int = 42,
):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    X_train, X_val, X_test, y_train, y_val, y_test = load_split(data_path, seed)

    n_input = X_train.shape[1]
    n_out   = y_train.shape[1]

    # ---------- optional grid search ----------
    if do_grid_search:
        best_cfg = grid_search_cnn(X_train, y_train, X_val, y_val,
                                    n_input, n_out, out_dir, seed)
        channels = best_cfg["channels"]
        fc_dim   = best_cfg["fc_dim"]
        dropout  = best_cfg["dropout"]
        lr       = best_cfg["lr"]
        with open(f"{out_dir}/best_cnn_config.json", "w") as f:
            json.dump({k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in best_cfg.items()}, f, indent=2)

    # ---------- final training ----------
    print(f"\n[Train] Final CNN  channels={channels}  fc={fc_dim}  "
          f"drop={dropout}  lr={lr}")
    checkpoint = f"{out_dir}/best_cnn.pt"
    trainer, _ = train_one(
        X_train, y_train, X_val, y_val,
        n_input=n_input, n_out=n_out,
        channels=channels, fc_dim=fc_dim,
        dropout=dropout, lr=lr,
        n_epochs=n_epochs, patience=patience,
        batch_size=batch_size,
        checkpoint=checkpoint, verbose=True,
    )

    # ---------- evaluation ----------
    test_dl = to_loader(X_test, y_test, batch_size, shuffle=False)

    print("\n=== Val scores ===")
    val_dl = to_loader(X_val, y_val, batch_size, shuffle=False)
    val_scores = trainer.score(val_dl, PARAM_NAMES[:n_out])
    print_scores(val_scores)

    print("\n=== Test scores ===")
    test_scores = trainer.score(test_dl, PARAM_NAMES[:n_out])
    print_scores(test_scores)

    # ---------- plots ----------
    y_pred, y_true = trainer.predict(test_dl)
    for j, name in enumerate(PARAM_NAMES[:n_out]):
        plot_scatter(y_true[:, j], y_pred[:, j],
                     label=name, path=f"{out_dir}/scatter_{name}.png")

    plot_loss_curve(trainer.train_losses, trainer.val_losses,
                    path=f"{out_dir}/loss_curve.png")

    # ---------- save ----------
    torch.save(trainer.model.state_dict(), f"{out_dir}/cnn_final.pt")

    summary = {
        "val":  {k: {m: float(v) for m, v in s.items()}
                 for k, s in val_scores.items()},
        "test": {k: {m: float(v) for m, v in s.items()}
                 for k, s in test_scores.items()},
    }
    with open(f"{out_dir}/scores_cnn.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n✓ Results saved → {out_dir}/")
    return trainer, test_scores


# -------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 1D-CNN ML-XLPA model")
    parser.add_argument("--data",        type=str,  required=True)
    parser.add_argument("--grid-search", action="store_true")
    parser.add_argument("--channels",    nargs="+", type=int,
                        default=[32, 64, 128, 256])
    parser.add_argument("--fc-dim",      type=int,  default=512)
    parser.add_argument("--dropout",     type=float, default=0.3)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--epochs",      type=int,  default=200)
    parser.add_argument("--patience",    type=int,  default=30)
    parser.add_argument("--batch",       type=int,  default=256)
    parser.add_argument("--out-dir",     type=str,  default="results_cnn")
    parser.add_argument("--seed",        type=int,  default=42)
    args = parser.parse_args()

    train_cnn(
        data_path=args.data,
        do_grid_search=args.grid_search,
        channels=tuple(args.channels),
        fc_dim=args.fc_dim,
        dropout=args.dropout,
        lr=args.lr,
        n_epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch,
        out_dir=args.out_dir,
        seed=args.seed,
    )
