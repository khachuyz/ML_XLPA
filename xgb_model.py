"""
models/xgb_model.py
===================
XGBoost multi-output regressor for ML-XLPA.

Supports two modes:
  1. Direct training with fixed hyperparameters.
  2. Optuna-based Bayesian hyperparameter optimisation.

All six microstructural parameters are predicted simultaneously via
scikit-learn's MultiOutputRegressor wrapper.
"""

from __future__ import annotations

import numpy as np
import joblib
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor


# -------------------------------------------------------------------
# Default hyperparameters (reasonable starting point for HCP XLPA)
# -------------------------------------------------------------------

DEFAULT_PARAMS = dict(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    reg_alpha=0.05,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=42,
    tree_method="hist",
    early_stopping_rounds=30,
)


# -------------------------------------------------------------------
# Model wrapper
# -------------------------------------------------------------------

class XGBMultiRegressor:
    """
    Wrapper around XGBoost + MultiOutputRegressor for XRD parameter prediction.

    Parameters
    ----------
    params : dict of XGBRegressor hyperparameters (merged with DEFAULT_PARAMS)
    """

    PARAM_NAMES = ["m", "sigma", "rho", "R_star", "alpha", "beta"]

    def __init__(self, params: dict | None = None):
        hp = {**DEFAULT_PARAMS, **(params or {})}
        # extract early-stopping separately (not a constructor arg of MOR)
        self._early_stop = hp.pop("early_stopping_rounds", None)
        base = XGBRegressor(**hp)
        self.model = MultiOutputRegressor(base, n_jobs=1)
        self.params = hp

    # ------------------------------------------------------------------
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None) -> "XGBMultiRegressor":
        """
        Train the model.

        If X_val / y_val are provided the underlying XGBRegressors use
        them for early stopping.
        """
        if X_val is not None and y_val is not None and self._early_stop:
            # Manual per-output early stopping via direct XGBRegressor fit
            n_out = y_train.shape[1]
            estimators = []
            for j in range(n_out):
                xgb = XGBRegressor(
                    **{**self.params,
                       "early_stopping_rounds": self._early_stop},
                )
                xgb.fit(
                    X_train, y_train[:, j],
                    eval_set=[(X_val, y_val[:, j])],
                    verbose=False,
                )
                estimators.append(xgb)
            # Monkey-patch the MultiOutputRegressor's estimators list
            self.model.estimators_ = estimators
            self.model.n_features_in_ = X_train.shape[1]
            # Store the fitted attribute sklearn checks
            import sklearn
            if hasattr(sklearn, '__version__'):
                pass
        else:
            self.model.fit(X_train, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    # ------------------------------------------------------------------
    def score(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Return per-parameter RMSE and R²."""
        y_pred = self.predict(X)
        results = {}
        for j, name in enumerate(self.PARAM_NAMES[:y.shape[1]]):
            rmse = np.sqrt(mean_squared_error(y[:, j], y_pred[:, j]))
            r2   = r2_score(y[:, j], y_pred[:, j])
            results[name] = {"rmse": rmse, "r2": r2}
        return results

    def save(self, path: str):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "XGBMultiRegressor":
        return joblib.load(path)


# -------------------------------------------------------------------
# Optuna hyperparameter search
# -------------------------------------------------------------------

def run_optuna_search(X_train: np.ndarray, y_train: np.ndarray,
                       X_val: np.ndarray, y_val: np.ndarray,
                       n_trials: int = 50,
                       study_name: str = "xgb_xlpa",
                       direction: str = "minimize",
                       metric: str = "mean_rmse") -> dict:
    """
    Bayesian hyperparameter optimisation with Optuna.

    Optimises the mean RMSE (or mean 1-R²) across all output parameters
    on the validation set.

    Parameters
    ----------
    n_trials : number of Optuna trials
    metric   : "mean_rmse" or "mean_neg_r2"

    Returns
    -------
    best_params : dict of best hyperparameters found
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        raise ImportError("Install optuna: pip install optuna")

    def objective(trial):
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 200, 1000),
            "max_depth":       trial.suggest_int("max_depth", 3, 10),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight":trial.suggest_int("min_child_weight", 1, 10),
            "gamma":           trial.suggest_float("gamma", 0.0, 0.5),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
            "n_jobs": -1,
            "random_state": 42,
            "tree_method": "hist",
        }
        model = XGBMultiRegressor(params)
        model.fit(X_train, y_train)
        scores = model.score(X_val, y_val)

        if metric == "mean_rmse":
            return np.mean([v["rmse"] for v in scores.values()])
        else:  # mean_neg_r2
            return -np.mean([v["r2"] for v in scores.values()])

    study = optuna.create_study(direction="minimize",
                                 study_name=study_name,
                                 sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[Optuna] Best trial value: {study.best_value:.5f}")
    print(f"[Optuna] Best params: {study.best_params}")
    return study.best_params
