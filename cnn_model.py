"""
models/cnn_model.py
===================
Neural network regressor for ML-XLPA.

Primary:  1-D CNN (PyTorch) — 4 × ConvBlock → FC head
Fallback: sklearn MLPRegressor — used when PyTorch is unavailable
"""

from __future__ import annotations
import numpy as np
from pathlib import Path

try:
    import torch, torch.nn as nn, torch.optim as optim
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
except (ImportError, OSError):
    TORCH_AVAILABLE = False

from sklearn.neural_network import MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

PARAM_NAMES = ["m", "sigma", "rho", "R_star", "alpha", "beta"]

# ---- PyTorch CNN (optional) ----
if TORCH_AVAILABLE:
    class ConvBlock(nn.Module):
        def __init__(self, in_ch, out_ch, kernel=7, pool=2):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=kernel//2),
                nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True), nn.MaxPool1d(pool))
        def forward(self, x): return self.block(x)

    class XRD1DCNN(nn.Module):
        def __init__(self, n_input=1024, n_out=6,
                     channels=(32,64,128,256), fc_dim=512, dropout=0.3):
            super().__init__()
            in_ch = 1
            layers = []
            for out_ch in channels:
                layers.append(ConvBlock(in_ch, out_ch)); in_ch = out_ch
            self.conv_body = nn.Sequential(*layers)
            with torch.no_grad():
                flat = self.conv_body(torch.zeros(1,1,n_input)).numel()
            self.head = nn.Sequential(
                nn.Flatten(), nn.Linear(flat, fc_dim), nn.ReLU(inplace=True),
                nn.Dropout(dropout), nn.Linear(fc_dim, fc_dim//2),
                nn.ReLU(inplace=True), nn.Linear(fc_dim//2, n_out))
        def forward(self, x):
            if x.dim()==2: x = x.unsqueeze(1)
            return self.head(self.conv_body(x))

    class CNNTrainer:
        def __init__(self, model, lr=1e-3, weight_decay=1e-4,
                     patience=20, checkpoint="best_cnn.pt", device=None):
            self.model = model; self.checkpoint = checkpoint; self.patience = patience
            device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.device = device; model.to(device)
            self.criterion = nn.MSELoss()
            self.optimiser = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimiser, factor=0.5, patience=patience//3, min_lr=1e-6)
            self.train_losses=[]; self.val_losses=[]; self.best_val=float("inf")
            self.epochs_no_improve=0

        def _epoch(self, loader, train):
            self.model.train(train); total=0.
            with torch.set_grad_enabled(train):
                for X,y in loader:
                    X,y = X.to(self.device), y.to(self.device)
                    pred = self.model(X); loss = self.criterion(pred,y)
                    if train: self.optimiser.zero_grad(); loss.backward(); self.optimiser.step()
                    total += loss.item()*len(X)
            return total/len(loader.dataset)

        def fit(self, train_dl, val_dl, n_epochs=200, verbose=True):
            for ep in range(1, n_epochs+1):
                tr=self._epoch(train_dl,True); va=self._epoch(val_dl,False)
                self.scheduler.step(va)
                self.train_losses.append(tr); self.val_losses.append(va)
                if va<self.best_val:
                    self.best_val=va; self.epochs_no_improve=0
                    torch.save(self.model.state_dict(), self.checkpoint)
                else: self.epochs_no_improve+=1
                if verbose and ep%10==0:
                    print(f"  Epoch {ep:4d}  train={tr:.5f}  val={va:.5f}")
                if self.epochs_no_improve>=self.patience:
                    if verbose: print(f"  Early stop ep {ep}.")
                    break
            self.model.load_state_dict(torch.load(self.checkpoint, map_location=self.device))
            return self

        @torch.no_grad()
        def predict(self, loader):
            self.model.eval(); preds,trues=[],[]
            for X,y in loader:
                preds.append(self.model(X.to(self.device)).cpu().numpy())
                trues.append(y.numpy())
            return np.vstack(preds), np.vstack(trues)

        def score(self, loader, param_names=None):
            yp,yt = self.predict(loader)
            names = param_names or [f"p{j}" for j in range(yt.shape[1])]
            return {n: {"rmse": float(np.sqrt(mean_squared_error(yt[:,j],yp[:,j]))),
                        "r2":   float(r2_score(yt[:,j],yp[:,j]))}
                    for j,n in enumerate(names)}
else:
    class XRD1DCNN:
        def __init__(self,*a,**kw): raise RuntimeError("PyTorch unavailable.")
    class CNNTrainer:
        def __init__(self,*a,**kw): raise RuntimeError("PyTorch unavailable.")


# ---- sklearn MLP (always available) ----

class XRDMLPRegressor:
    """Multi-output MLP regressor (sklearn). Works without PyTorch."""
    PARAM_NAMES = PARAM_NAMES

    def __init__(self, hidden_layer_sizes=(512,256,128), activation="relu",
                 max_iter=300, learning_rate_init=1e-3, random_state=42,
                 early_stopping=True, validation_fraction=0.1,
                 n_iter_no_change=20, **kwargs):
        hp = dict(hidden_layer_sizes=hidden_layer_sizes, activation=activation,
                  max_iter=max_iter, learning_rate_init=learning_rate_init,
                  random_state=random_state, early_stopping=early_stopping,
                  validation_fraction=validation_fraction,
                  n_iter_no_change=n_iter_no_change, solver="adam", **kwargs)
        self.model = MultiOutputRegressor(MLPRegressor(**hp), n_jobs=-1)
        self.train_losses = []

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.model.fit(X_train, y_train)
        self.train_losses = [e.loss_curve_ for e in self.model.estimators_]
        return self

    def predict(self, X): return self.model.predict(X)

    def score(self, X, y):
        yp = self.predict(X)
        return {n: {"rmse": float(np.sqrt(mean_squared_error(y[:,j],yp[:,j]))),
                    "r2":   float(r2_score(y[:,j],yp[:,j]))}
                for j,n in enumerate(self.PARAM_NAMES[:y.shape[1]])}

    def save(self, path): joblib.dump(self, path)
    @classmethod
    def load(cls, path): return joblib.load(path)


def mlp_grid_search(X_train, y_train, X_val, y_val) -> dict:
    """Grid search over key MLP hyperparameters."""
    from itertools import product as iprod
    GRID = {"hidden_layer_sizes": [(256,128),(512,256,128),(512,256)],
            "learning_rate_init": [1e-3,3e-4], "max_iter": [200,400]}
    keys = list(GRID.keys())
    combos = list(iprod(*[GRID[k] for k in keys]))
    print(f"\n[MLP Grid] {len(combos)} configs…")
    best_r2, best_cfg = -np.inf, {}
    for i,vals in enumerate(combos):
        cfg = dict(zip(keys,vals))
        m = XRDMLPRegressor(**cfg); m.fit(X_train,y_train)
        s = m.score(X_val,y_val)
        r2 = np.mean([v["r2"] for v in s.values()])
        print(f"  [{i+1}/{len(combos)}] mean R²={r2:.4f}  {cfg}")
        if r2>best_r2: best_r2,best_cfg=r2,cfg
    print(f"\n  Best: {best_cfg}  R²={best_r2:.4f}")
    return best_cfg
