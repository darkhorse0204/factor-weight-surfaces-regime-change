"""Independent validation of the NumPy BART against an established implementation, and convergence on every task.

  reference  all 108 within-regime tasks (UCI 4 periods x 6 indicators, French 12 regimes x 7 indicators): identical
             5-fold splits, our BART vs stochtree (He & Hahn's C++ BART library) with the same priors
             (m = 50 trees, alpha = 0.95, beta = 2, k = 2, nu = 3, q = 0.90, 1,000 burn-in + 1,000 retained draws)
  benchmark  common benchmark data: Friedman #1 (n = 100, 10 replicates, Chipman et al., 2010) and the scikit-learn
             diabetes data (n = 442, 5-fold CV)
  rhat       4 independent chains of our BART on the full data of every within-regime task; split R-hat of f(w) at the
             63 design points and of sigma

Outputs: results/bart_validation_oof.csv, results/tables/bart_validation_*.csv, results/tables/bart_rhat_all.csv
Usage: python scripts/bart_validation.py [part ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from wss.bart import BART  # noqa: E402
from wss.data import FACTORS, PERIODS, RESPONSES, design_matrix, load_uci  # noqa: E402

RES, TAB = ROOT / "results", ROOT / "results" / "tables"
FR_RESP = RESPONSES + ["Sharpe"]
M, NB, ND, LEVEL, JOBS = 50, 1000, 1000, 0.9, 11


# ------------------------------------------------------------------ the two implementations
def ours(Xtr, ytr, Xte, seed):
    r = BART(m=M, n_burn=NB, n_draws=ND, seed=seed).fit(Xtr, ytr, Xte)
    lo, hi = r.predictive_interval(LEVEL, "test", rng=seed)
    return r.test_mean, lo, hi


def reference(Xtr, ytr, Xte, seed, k=2.0, nu=3.0, q=0.90):
    """stochtree BART with the Chipman et al. (2010) priors used by our implementation: y rescaled to [-0.5, 0.5],
    leaf prior N(0, (0.5 / (k sqrt m))^2), sigma^2 ~ nu * lambda / chi2_nu with lambda calibrated from a least-squares fit."""
    from stochtree import BARTModel
    ymin, ymax = ytr.min(), ytr.max()
    span = ymax - ymin if ymax > ymin else 1.0
    z = (ytr - ymin) / span - 0.5
    A = np.column_stack([np.ones(len(z)), Xtr])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    resid = z - A @ coef
    sig_hat = np.sqrt(resid @ resid / max(len(z) - np.linalg.matrix_rank(A), 1))
    if not np.isfinite(sig_hat) or sig_hat <= 1e-8:
        sig_hat = z.std() if z.std() > 0 else 0.1
    lam = sig_hat ** 2 * stats.chi2.ppf(1 - q, nu) / nu
    b = BARTModel()
    b.sample(X_train=Xtr, y_train=z, X_test=Xte, num_gfr=0, num_burnin=NB, num_mcmc=ND,
             general_params={"random_seed": int(seed) + 1, "standardize": False, "sigma2_init": float(sig_hat ** 2),
                             "sigma2_global_shape": nu / 2, "sigma2_global_scale": nu * lam / 2},
             mean_forest_params={"num_trees": M, "alpha": 0.95, "beta": 2.0, "min_samples_leaf": 1,
                                 "sigma2_leaf_init": float((0.5 / (k * np.sqrt(M))) ** 2), "sample_sigma2_leaf": False})
    f = (b.y_hat_test.T + 0.5) * span + ymin                       # (draws, n_test), original scale
    sg = np.sqrt(b.global_var_samples) * span
    rng = np.random.default_rng(seed)
    ysim = f + rng.standard_normal(f.shape) * sg[:, None]
    a = (1 - LEVEL) / 2
    return f.mean(0), np.quantile(ysim, a, 0), np.quantile(ysim, 1 - a, 0)


# ------------------------------------------------------------------ tasks
def tasks():
    out = []
    U = load_uci()
    for p in PERIODS:
        X, d = design_matrix(U, p)
        for r in RESPONSES:
            out.append(("UCI", p, r, X, d[r].to_numpy()))
    F = pd.read_csv(RES / "fr_blocks_data.csv")
    for b, g in F.groupby("block"):
        g = g.sort_values("id")
        for r in FR_RESP:
            out.append(("French", b, r, g[FACTORS].to_numpy(), g[r].to_numpy()))
    return out


def fold_job(data, unit, resp, X, y, fold, tr, te, impl):
    fn = ours if impl == "ours" else reference
    mu, lo, hi = fn(X[tr], y[tr], X[te], seed=fold)
    return pd.DataFrame({"data": data, "unit": unit, "response": resp, "impl": impl, "fold": fold, "row": te,
                         "y": y[te], "pred": mu, "lo": lo, "hi": hi})


def q2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def run_reference():
    jobs = []
    for data, unit, resp, X, y in tasks():
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
            for impl in ("ours", "stochtree"):
                jobs.append(delayed(fold_job)(data, unit, resp, X, y, fold, tr, te, impl))
    O = pd.concat(Parallel(n_jobs=JOBS, verbose=2)(jobs), ignore_index=True)
    O.to_csv(RES / "bart_validation_oof.csv", index=False)
    summarise_reference(O)


def summarise_reference(O=None):
    O = pd.read_csv(RES / "bart_validation_oof.csv") if O is None else O
    rows = []
    for (data, unit, resp), g in O.groupby(["data", "unit", "response"]):
        a = g[g.impl == "ours"].sort_values("row")
        b = g[g.impl == "stochtree"].sort_values("row")
        sd = a.y.std(ddof=1)
        rows.append({"data": data, "unit": unit, "response": resp,
                     "q2_ours": q2(a.y.values, a.pred.values), "q2_ref": q2(b.y.values, b.pred.values),
                     "cov_ours": float(((a.y >= a.lo) & (a.y <= a.hi)).mean()),
                     "cov_ref": float(((b.y >= b.lo) & (b.y <= b.hi)).mean()),
                     "width_ratio": float((a.hi - a.lo).mean() / (b.hi - b.lo).mean()),
                     "pred_corr": float(np.corrcoef(a.pred.values, b.pred.values)[0, 1]),
                     "pred_mad_sd": float(np.mean(np.abs(a.pred.values - b.pred.values)) / sd)})
    T = pd.DataFrame(rows)
    T.to_csv(TAB / "bart_validation_tasks.csv", index=False)
    S = T.groupby("data").agg(n_tasks=("q2_ours", "size"), q2_ours=("q2_ours", "mean"), q2_ref=("q2_ref", "mean"),
                              cov_ours=("cov_ours", "mean"), cov_ref=("cov_ref", "mean"),
                              width_ratio=("width_ratio", "median"), pred_corr=("pred_corr", "median"),
                              pred_mad_sd=("pred_mad_sd", "median"))
    d = T.q2_ours - T.q2_ref
    for data, g in T.groupby("data"):
        dd = g.q2_ours - g.q2_ref
        S.loc[data, "q2_diff"] = dd.mean()
        S.loc[data, "q2_diff_wilcoxon_p"] = stats.wilcoxon(dd).pvalue
        S.loc[data, "abs_q2_diff_max"] = dd.abs().max()
    S.loc["All"] = [len(T), T.q2_ours.mean(), T.q2_ref.mean(), T.cov_ours.mean(), T.cov_ref.mean(),
                    T.width_ratio.median(), T.pred_corr.median(), T.pred_mad_sd.median(), d.mean(),
                    stats.wilcoxon(d).pvalue, d.abs().max()]
    S.to_csv(TAB / "bart_validation_summary.csv")
    print(S.round(3).to_string())


# ------------------------------------------------------------------ common benchmarks
def friedman(n, rng, p=10, noise=1.0):
    X = rng.uniform(size=(n, p))
    f = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
    return X, f, f + noise * rng.standard_normal(n)


def bench_job(name, rep, Xtr, ytr, Xte, fte, yte, impl):
    fn = ours if impl == "ours" else reference
    mu, lo, hi = fn(Xtr, ytr, Xte, seed=rep)
    return {"dataset": name, "rep": rep, "impl": impl, "rmse_f": float(np.sqrt(np.mean((mu - fte) ** 2))),
            "q2": q2(yte, mu), "cov90": float(np.mean((yte >= lo) & (yte <= hi))), "width": float(np.mean(hi - lo)),
            "n_test": len(yte)}


def run_benchmark():
    from sklearn.datasets import load_diabetes
    jobs = []
    for rep in range(10):
        rng = np.random.default_rng(100 + rep)
        Xtr, _, ytr = friedman(100, rng)
        Xte, fte, yte = friedman(1000, rng)
        for impl in ("ours", "stochtree"):
            jobs.append(delayed(bench_job)("Friedman #1", rep, Xtr, ytr, Xte, fte, yte, impl))
    X, y = load_diabetes(return_X_y=True)
    for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
        for impl in ("ours", "stochtree"):
            jobs.append(delayed(bench_job)("Diabetes", fold, X[tr], y[tr], X[te], y[te], y[te], impl))
    B = pd.DataFrame(Parallel(n_jobs=JOBS, verbose=2)(jobs))
    B.to_csv(TAB / "bart_validation_benchmark_runs.csv", index=False)
    S = B.groupby(["dataset", "impl"])[["rmse_f", "q2", "cov90", "width"]].mean().unstack("impl")
    S.to_csv(TAB / "bart_validation_benchmark.csv")
    print(S.round(3).to_string())


# ------------------------------------------------------------------ convergence on every task
def split_rhat(chains):
    c = np.asarray(chains)
    h = c.shape[1] // 2
    s = np.vstack([c[:, :h], c[:, h:2 * h]])
    n = s.shape[1]
    W = s.var(axis=1, ddof=1).mean()
    B = n * s.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W)) if W > 0 else 1.0


def chain_job(data, unit, resp, X, y, seed):
    r = BART(m=M, n_burn=NB, n_draws=ND, seed=seed).fit(X, y)
    return data, unit, resp, seed, r.train_draws.astype(np.float32), r.sigma_draws


def run_rhat():
    T = tasks()
    out = Parallel(n_jobs=JOBS, verbose=2)(delayed(chain_job)(d, u, r, X, y, s) for d, u, r, X, y in T for s in range(4))
    rows = []
    for d, u, r, X, y in T:
        ch = [o for o in out if o[:3] == (d, u, r)]
        f = np.stack([o[4] for o in ch])
        sg = np.stack([o[5] for o in ch])
        rh = np.array([split_rhat(f[:, :, k]) for k in range(f.shape[2])])
        rows.append({"data": d, "unit": u, "response": r, "rhat_f_median": float(np.median(rh)),
                     "rhat_f_max": float(rh.max()), "share_f_rhat_lt_1.05": float(np.mean(rh < 1.05)),
                     "share_f_rhat_lt_1.1": float(np.mean(rh < 1.1)), "rhat_sigma": split_rhat(sg)})
    R = pd.DataFrame(rows)
    R.to_csv(TAB / "bart_rhat_all.csv", index=False)
    print(R.groupby("data")[["rhat_f_median", "rhat_f_max", "share_f_rhat_lt_1.05", "share_f_rhat_lt_1.1", "rhat_sigma"]]
          .describe().T.round(3).to_string())


PARTS = {"reference": run_reference, "benchmark": run_benchmark, "rhat": run_rhat, "summary": summarise_reference}

if __name__ == "__main__":
    for p in sys.argv[1:] or ["benchmark", "reference", "rhat"]:
        print(f"===== {p}", flush=True)
        PARTS[p]()
