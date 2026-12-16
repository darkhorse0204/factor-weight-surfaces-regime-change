"""Surrogate models of the weight -> performance response surface.

Every model exposes ``fit_predict(Xtr, ytr, Xte, level) -> Prediction`` so that all models are
evaluated by exactly the same code path. Hyper-parameters of the flexible learners are tuned by
an inner cross-validation that only ever sees the training fold (nested CV).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .bart import BART
from .design import scheffe_features


@dataclass
class Prediction:
    mean: np.ndarray
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    extra: dict | None = None


def _ols_interval(F, y, Ft, level):
    """OLS fit with classical prediction intervals."""
    beta, *_ = np.linalg.lstsq(F, y, rcond=None)
    n, k = F.shape
    rank = np.linalg.matrix_rank(F)
    dof = max(n - rank, 1)
    resid = y - F @ beta
    s2 = resid @ resid / dof
    G = np.linalg.pinv(F.T @ F)
    mean = Ft @ beta
    se = np.sqrt(s2 * (1.0 + np.einsum("ij,jk,ik->i", Ft, G, Ft)))
    tq = stats.t.ppf(0.5 + level / 2, dof)
    return mean, mean - tq * se, mean + tq * se, beta


class NullModel:
    name = "Mean"

    def __init__(self, seed=0):
        pass

    def fit_predict(self, Xtr, ytr, Xte, level=0.9):
        m = np.full(len(Xte), ytr.mean())
        s = ytr.std(ddof=1) * np.sqrt(1 + 1 / len(ytr))
        tq = stats.t.ppf(0.5 + level / 2, len(ytr) - 1)
        return Prediction(m, m - tq * s, m + tq * s)


class ScheffeOLS:
    def __init__(self, order="linear", seed=0):
        self.order = order
        self.name = {"linear": "Scheffe-L", "quadratic": "Scheffe-Q"}[order]

    def fit_predict(self, Xtr, ytr, Xte, level=0.9):
        F, Ft = scheffe_features(Xtr, self.order), scheffe_features(Xte, self.order)
        m, lo, hi, beta = _ols_interval(F, ytr, Ft, level)
        return Prediction(m, lo, hi, {"coef": beta})


class ScheffeCubicRidge:
    name = "Scheffe-SC-Ridge"

    def __init__(self, seed=0):
        pass

    def fit_predict(self, Xtr, ytr, Xte, level=0.9):
        F, Ft = scheffe_features(Xtr, "special_cubic"), scheffe_features(Xte, "special_cubic")
        r = RidgeCV(alphas=np.logspace(-6, 2, 41), fit_intercept=True).fit(F, ytr)
        return Prediction(r.predict(Ft))


class GPModel:
    name = "GP"

    def __init__(self, seed=0):
        self.seed = seed

    def fit_predict(self, Xtr, ytr, Xte, level=0.9):
        p = Xtr.shape[1]
        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.full(p, 0.5), (1e-2, 1e2))
                  + WhiteKernel(1e-1, (1e-6, 1e1)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=5,
                                          random_state=self.seed).fit(Xtr, ytr)
        m, s = gp.predict(Xte, return_std=True)   # std includes the fitted noise (WhiteKernel)
        z = stats.norm.ppf(0.5 + level / 2)
        return Prediction(m, m - z * s, m + z * s, {"kernel": str(gp.kernel_)})


class BARTModel:
    name = "BART"

    def __init__(self, seed=0, m=50, n_burn=1000, n_draws=1000):
        self.seed, self.m, self.n_burn, self.n_draws = seed, m, n_burn, n_draws

    def fit_predict(self, Xtr, ytr, Xte, level=0.9):
        r = BART(m=self.m, n_burn=self.n_burn, n_draws=self.n_draws, seed=self.seed).fit(Xtr, ytr, Xte)
        lo, hi = r.predictive_interval(level, "test", rng=self.seed)
        return Prediction(r.test_mean, lo, hi,
                          {"var_counts": r.var_counts, "sigma": float(r.sigma_draws.mean()),
                           "accept": r.accept_rate, "test_draws_sd": r.test_draws.std(0)})


class MLPModel:
    """Feed-forward network (one or two hidden layers), hyper-parameters by inner 5-fold CV,
    final prediction = average of 5 networks with different initialisations."""
    name = "ANN"
    grid = {"regressor__mlpregressor__hidden_layer_sizes": [(4,), (8,), (16,)],
            "regressor__mlpregressor__alpha": [1e-3, 1e-1, 1.0]}

    def __init__(self, seed=0, n_ens=5):
        self.seed, self.n_ens = seed, n_ens

    def _est(self, seed):
        net = make_pipeline(StandardScaler(), MLPRegressor(solver="lbfgs", max_iter=3000, random_state=seed))
        return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())

    def fit_predict(self, Xtr, ytr, Xte, level=0.9):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gs = GridSearchCV(self._est(self.seed), self.grid, cv=KFold(5, shuffle=True, random_state=self.seed),
                              scoring="neg_mean_squared_error").fit(Xtr, ytr)
            preds = []
            for k in range(self.n_ens):
                e = self._est(self.seed + 1000 * (k + 1)).set_params(**gs.best_params_).fit(Xtr, ytr)
                preds.append(e.predict(Xte))
        return Prediction(np.mean(preds, 0), extra={"best": gs.best_params_})


class SVRModel:
    name = "SVR"
    grid = {"regressor__svr__C": [0.1, 1, 10, 100], "regressor__svr__gamma": ["scale", 0.3, 3, 30],
            "regressor__svr__epsilon": [0.01, 0.1, 0.3]}

    def __init__(self, seed=0):
        self.seed = seed

    def fit_predict(self, Xtr, ytr, Xte, level=0.9):
        est = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), SVR()), transformer=StandardScaler())
        gs = GridSearchCV(est, self.grid, cv=KFold(5, shuffle=True, random_state=self.seed),
                          scoring="neg_mean_squared_error").fit(Xtr, ytr)
        return Prediction(gs.predict(Xte), extra={"best": gs.best_params_})


class RFModel:
    name = "RF"

    def __init__(self, seed=0):
        self.seed = seed

    def fit_predict(self, Xtr, ytr, Xte, level=0.9):
        rf = RandomForestRegressor(500, random_state=self.seed, n_jobs=1).fit(Xtr, ytr)
        return Prediction(rf.predict(Xte))


class GBDTModel:
    """Gradient-boosted trees (LightGBM), hyper-parameters by inner 5-fold CV. Added at the revision stage as a
    robustness check; it is reported separately and is not part of the pre-specified MODEL_ORDER comparison."""
    name = "GBDT"
    grid = {"n_estimators": [100, 300, 600], "learning_rate": [0.03, 0.1], "num_leaves": [4, 8],
            "min_child_samples": [3, 6]}

    def __init__(self, seed=0):
        self.seed = seed

    def fit_predict(self, Xtr, ytr, Xte, level=0.9):
        from lightgbm import LGBMRegressor
        est = LGBMRegressor(random_state=self.seed, n_jobs=1, verbose=-1, subsample=1.0, colsample_bytree=1.0,
                            min_child_weight=1e-3, reg_lambda=1e-3)
        gs = GridSearchCV(est, self.grid, cv=KFold(5, shuffle=True, random_state=self.seed),
                          scoring="neg_mean_squared_error").fit(Xtr, ytr)
        return Prediction(gs.predict(Xte), extra={"best": gs.best_params_})


MODEL_ORDER = ["Mean", "Scheffe-L", "Scheffe-Q", "Scheffe-SC-Ridge", "RF", "SVR", "ANN", "GP", "BART"]


def make_model(name: str, seed: int = 0, **kw):
    return {
        "Mean": lambda: NullModel(seed),
        "Scheffe-L": lambda: ScheffeOLS("linear", seed),
        "Scheffe-Q": lambda: ScheffeOLS("quadratic", seed),
        "Scheffe-SC-Ridge": lambda: ScheffeCubicRidge(seed),
        "GP": lambda: GPModel(seed),
        "BART": lambda: BARTModel(seed, **kw),
        "ANN": lambda: MLPModel(seed),
        "SVR": lambda: SVRModel(seed),
        "RF": lambda: RFModel(seed),
        "GBDT": lambda: GBDTModel(seed),
    }[name]()
