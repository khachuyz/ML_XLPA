"""
Reproduce the briefing's R^2 table with hcp_generator_v2 + XGBoost.

  python run_prototype_experiment.py --n 20000 --noise 0.0001            # 6 free parameters
  python run_prototype_experiment.py --n 20000 --noise 0.0001 --fix-rstar
  python run_prototype_experiment.py --n 20000 --noise 0.01   --fix-rstar

One XGBoost model per target; also reports log of the area-weighted size.
Note: the numbers in the briefing were produced with an earlier prototype of
the same corrections (coincident reflections merged into one peak), so
results from this script may differ slightly.
"""
import argparse
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from hcp_generator_v2 import HCPPatternGeneratorV2, area_weighted_size

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--noise", type=float, default=1e-4, help="Gaussian noise, fraction of max")
ap.add_argument("--fix-rstar", action="store_true")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

rng = np.random.default_rng(args.seed)
N = args.n
P = np.column_stack([
    rng.uniform(8, 60, N),
    np.exp(rng.uniform(np.log(0.01), np.log(0.8), N)),
    rng.uniform(0.001, 0.06, N),
    np.full(N, 8.0) if args.fix_rstar else rng.uniform(3, 25, N),
    rng.uniform(0, 0.08, N),
    rng.uniform(0, 0.05, N),
])
gen = HCPPatternGeneratorV2(n_out=768)
X = np.empty((N, len(gen.kappa_grid)), np.float32)
for i in range(N):
    y = gen.generate(*P[i], rng=rng, pos_jitter=0.002, int_jitter=0.02)
    y /= y.max()
    X[i] = y + rng.normal(0, args.noise, y.shape)
    if i % 2000 == 0:
        print(f"generated {i}/{N}", flush=True)

T = np.column_stack([P, np.log(area_weighted_size(P[:, 0], P[:, 1]))])
names = ["m", "sigma", "rho", "R_star", "alpha", "beta", "log<x>_area"]
Xtr, Xte, Ttr, Tte = train_test_split(X, T, test_size=0.2, random_state=1)
for j, name in enumerate(names):
    if T[:, j].std() == 0:
        continue
    model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.5, tree_method="hist")
    model.fit(Xtr, Ttr[:, j])
    print(f"{name:12s} R2 = {r2_score(Tte[:, j], model.predict(Xte)):.3f}", flush=True)
