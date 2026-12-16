"""External validation on the Kenneth R. French Data Library (1963-07 onward).

  within  : 5-fold CV inside each 5-year block (63 design points)        -> results/fr_within_oof.csv
  cross   : fit on each block, predict the 63 design points               -> results/fr_cross_pred.csv
  rolling : annual walk-forward backtest of weight-selection strategies   -> results/fr_rolling_weights.csv
                                                                             results/fr_rolling_returns.csv
Usage: python scripts/run_french.py within|cross|rolling [--jobs N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wss.data import FACTORS, load_french_concepts  # noqa: E402
from wss.design import simplex_centroid, simplex_lattice  # noqa: E402
from wss.french import block_datasets, quarterly, indicators, sharpe_monthly  # noqa: E402
from wss.models import MODEL_ORDER, make_model  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
FR_RESP = ["AnnRet", "ExcRet", "SysRisk", "TotRisk", "AbsWin", "RelWin", "Sharpe"]
W = simplex_centroid(6)


def _within_one(block, resp, fold, model, X, y, tr, te):
    p = make_model(model, 31 * fold + 5).fit_predict(X[tr], y[tr], X[te], 0.9)
    return pd.DataFrame({"block": block, "response": resp, "fold": fold, "model": model,
                         "id": te + 1, "y": y[te], "pred": p.mean,
                         "lo": np.nan if p.lo is None else p.lo, "hi": np.nan if p.hi is None else p.hi})


def within(jobs):
    fd, _ = block_datasets(W)
    tasks = []
    for b, g in fd.groupby("block"):
        g = g.sort_values("id")
        X = g[FACTORS].to_numpy()
        for r in FR_RESP:
            y = g[r].to_numpy()
            for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
                for m in MODEL_ORDER:
                    tasks.append((b, r, f, m, X, y, tr, te))
    tasks.sort(key=lambda t: {"BART": 0, "ANN": 1, "SVR": 2}.get(t[3], 9))
    print(len(tasks), "fits", flush=True)
    out = Parallel(n_jobs=jobs, verbose=5)(delayed(_within_one)(*t) for t in tasks)
    pd.concat(out).to_csv(RES / "fr_within_oof.csv", index=False)


def _cross_one(block, resp, model, X, y):
    p = make_model(model, 2024).fit_predict(X, y, X, 0.9)
    return pd.DataFrame({"train": block, "response": resp, "model": model, "id": np.arange(1, 64),
                         "pred": p.mean, "lo": np.nan if p.lo is None else p.lo,
                         "hi": np.nan if p.hi is None else p.hi})


def cross(jobs):
    fd, blocks = block_datasets(W)
    fd.to_csv(RES / "fr_blocks_data.csv", index=False)
    blocks.to_csv(RES / "fr_blocks.csv", index=False)
    tasks = []
    for b, g in fd.groupby("block"):
        g = g.sort_values("id")
        for r in FR_RESP:
            for m in MODEL_ORDER:
                tasks.append((b, r, m, g[FACTORS].to_numpy(), g[r].to_numpy()))
    tasks.sort(key=lambda t: {"BART": 0, "ANN": 1}.get(t[2], 9))
    print(len(tasks), "fits", flush=True)
    out = Parallel(n_jobs=jobs, verbose=5)(delayed(_cross_one)(*t) for t in tasks)
    pd.concat(out).to_csv(RES / "fr_cross_pred.csv", index=False)


# ------------------------------------------------------------------------- rolling backtest
LATTICE = simplex_lattice(6, 10)            # 3003 candidate weight vectors
CAP = 1.0                                   # maximum weight per concept (robustness check: --cap 0.5)


def _design_indicators(window: pd.DataFrame, Wd: np.ndarray) -> dict:
    rm = window[FACTORS].to_numpy() @ Wd.T
    q = quarterly(pd.DataFrame(rm, index=window.index)).to_numpy()
    qm = quarterly(window[["MKT", "RF"]])
    ind = indicators(q, qm["MKT"].to_numpy(), qm["RF"].to_numpy())
    ind["Sharpe"] = sharpe_monthly(rm, window["RF"].to_numpy())
    return ind


def _max_sharpe(mu, S, cap=1.0):
    k = len(mu)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    f = lambda w: -(w @ mu) / np.sqrt(w @ S @ w)
    best = None
    for s in range(5):
        w0 = np.random.default_rng(s).dirichlet(np.ones(k))
        w0 = np.full(k, 1 / k) if cap < 1 else w0
        r = minimize(f, w0, bounds=[(0, cap)] * k, constraints=cons, method="SLSQP")
        if r.success and (best is None or r.fun < best.fun):
            best = r
    return np.clip(best.x, 0, None) / np.clip(best.x, 0, None).sum()


def _min_var(S, cap=1.0):
    k = S.shape[0]
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    r = minimize(lambda w: w @ S @ w, np.full(k, 1 / k), bounds=[(0, cap)] * k, constraints=cons, method="SLSQP")
    return np.clip(r.x, 0, None) / np.clip(r.x, 0, None).sum()


def _rebalance(date, window, seed, cap=1.0):
    """Choose weights at `date` from the trailing 60-month `window` only (no look-ahead).
    Surrogates are always fitted on all 63 design points; with cap < 1 only candidates whose largest weight
    is at most `cap` may be chosen (diversification-constrained robustness check)."""
    ind = _design_indicators(window, W)
    okW = W.max(1) <= cap + 1e-9
    lat = LATTICE[LATTICE.max(1) <= cap + 1e-9]
    out = {}
    out["EW"] = np.full(6, 1 / 6)
    out["BestDesign-Sharpe"] = W[okW][np.argmax(ind["Sharpe"][okW])]
    out["BestDesign-MinRisk"] = W[okW][np.argmin(ind["TotRisk"][okW])]
    ex = window[FACTORS].to_numpy() - window["RF"].to_numpy()[:, None]
    mu, S = ex.mean(0), np.cov(ex.T)
    out["MV-MaxSharpe"] = _max_sharpe(mu, S, cap)
    out["MV-MinVar"] = _min_var(np.cov(window[FACTORS].to_numpy().T), cap)
    for m in ["Scheffe-Q", "GP", "BART"]:
        ps = make_model(m, seed).fit_predict(W, ind["Sharpe"], lat, 0.9).mean
        out[f"{m}-Sharpe"] = lat[np.argmax(ps)]
        pr = make_model(m, seed).fit_predict(W, ind["TotRisk"], lat, 0.9).mean
        out[f"{m}-MinRisk"] = lat[np.argmin(pr)]
    return [{"date": str(date), "strategy": k, **{f: float(v[i]) for i, f in enumerate(FACTORS)}}
            for k, v in out.items()]


def rolling(jobs):
    data = load_french_concepts("1963-07")
    dates = [p for p in data.index if p.month == 7 and p >= pd.Period("1968-07", "M")]
    tasks = []
    for k, d in enumerate(dates):
        i = data.index.get_loc(d)
        tasks.append((d, data.iloc[i - 60:i], 777 + k, CAP))
    print(len(tasks), "rebalancing dates", flush=True)
    out = Parallel(n_jobs=jobs, verbose=5)(delayed(_rebalance)(*t) for t in tasks)
    wts = pd.DataFrame([r for rows in out for r in rows])
    wts.to_csv(RES / "fr_rolling_weights.csv", index=False)
    # realised monthly returns
    rets = {}
    for s, g in wts.groupby("strategy"):
        g = g.assign(date=pd.PeriodIndex(g["date"], freq="M")).set_index("date")[FACTORS]
        w = g.reindex(data.loc[dates[0]:].index).ffill()
        rets[s] = (w.to_numpy() * data.loc[w.index, FACTORS].to_numpy()).sum(1)
    R = pd.DataFrame(rets, index=data.loc[dates[0]:].index)
    for f in FACTORS + ["MKT", "RF"]:
        R[f] = data.loc[R.index, f]
    R.index = R.index.astype(str)
    R.to_csv(RES / "fr_rolling_returns.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["within", "cross", "rolling"])
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--models", nargs="+", help="run only these models (e.g. GBDT); requires --tag")
    ap.add_argument("--tag", help="write results to results/<tag>/ instead of results/")
    ap.add_argument("--cap", type=float, default=1.0, help="rolling: maximum weight per concept")
    a = ap.parse_args()
    if a.models:
        MODEL_ORDER = a.models
    if a.tag:
        RES = RES / a.tag
        RES.mkdir(exist_ok=True)
    CAP = a.cap
    t = time.time()
    {"within": within, "cross": cross, "rolling": rolling}[a.what](a.jobs)
    print(f"done in {(time.time() - t) / 60:.1f} min", flush=True)
