"""Experiments on the UCI Stock Portfolio Performance data (Liu & Yeh, 2017).

Protocols
  within : repeated (4 x 5-fold) cross-validation inside each period sheet          -> results/uci_within_oof.csv
  cross  : fit on all 63 design points of one (or several pooled) period(s) and
           predict the 63 design points of every period                              -> results/uci_cross_pred.csv
  control: replication of the draft's in-sample evaluation + permutation controls    -> results/uci_controls.csv

Usage:  python scripts/run_uci.py within|cross|control [--jobs N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wss.data import FACTORS, PERIODS, RESPONSES, design_matrix, load_uci  # noqa: E402
from wss.models import MODEL_ORDER, make_model  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
N_REPEATS, N_FOLDS, LEVEL = 4, 5, 0.9


def _one_within(period, resp, rep, fold, model, X, y, ids, tr, te):
    seed = 10_000 * rep + 100 * fold + 7
    t0 = time.time()
    p = make_model(model, seed).fit_predict(X[tr], y[tr], X[te], LEVEL)
    return pd.DataFrame({
        "period": period, "response": resp, "repeat": rep, "fold": fold, "model": model,
        "id": ids[te], "y": y[te], "pred": p.mean,
        "lo": np.nan if p.lo is None else p.lo, "hi": np.nan if p.hi is None else p.hi,
        "train_mean": y[tr].mean(), "seconds": time.time() - t0,
    })


def within(jobs):
    df = load_uci()
    tasks = []
    for period in PERIODS + ["ALL"]:
        X, d = design_matrix(df, period)
        ids = d["id"].to_numpy()
        for resp in RESPONSES:
            y = d[resp].to_numpy()
            for rep in range(N_REPEATS):
                for fold, (tr, te) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=rep).split(X)):
                    for model in MODEL_ORDER:
                        tasks.append((period, resp, rep, fold, model, X, y, ids, tr, te))
    # schedule slow models first for better load balance
    slow = {"BART": 0, "ANN": 1, "SVR": 2, "GP": 3}
    tasks.sort(key=lambda t: slow.get(t[4], 9))
    print(f"{len(tasks)} fits", flush=True)
    out = Parallel(n_jobs=jobs, verbose=5)(delayed(_one_within)(*t) for t in tasks)
    pd.concat(out).to_csv(RES / "uci_within_oof.csv", index=False)


def _one_cross(train_label, train_periods, resp, model, df):
    Xs, ys = [], []
    for p in train_periods:
        X, d = design_matrix(df, p)
        Xs.append(X)
        ys.append(d[resp].to_numpy())
    Xtr, ytr = np.vstack(Xs), np.concatenate(ys)
    Xte, dte = design_matrix(df, "P1")          # identical 63 design points in every period
    t0 = time.time()
    p = make_model(model, 2024).fit_predict(Xtr, ytr, Xte, LEVEL)
    rows = pd.DataFrame({"train": train_label, "response": resp, "model": model,
                         "id": dte["id"].to_numpy(), "pred": p.mean,
                         "lo": np.nan if p.lo is None else p.lo, "hi": np.nan if p.hi is None else p.hi,
                         "seconds": time.time() - t0})
    extra = {}
    if p.extra and "var_counts" in p.extra:
        extra = {f"vc_{f}": v for f, v in zip(FACTORS, p.extra["var_counts"])}
    if p.extra and "coef" in p.extra and model == "Scheffe-L":
        extra = {f"coef_{f}": v for f, v in zip(FACTORS, p.extra["coef"])}
    for k, v in extra.items():
        rows[k] = v
    return rows


def cross(jobs):
    df = load_uci()
    trains = {p: [p] for p in PERIODS}
    trains.update({"P1-P2": ["P1", "P2"], "P1-P3": ["P1", "P2", "P3"]})   # expanding windows
    tasks = [(lab, ps, r, m, df) for lab, ps in trains.items() for r in RESPONSES for m in MODEL_ORDER]
    tasks.sort(key=lambda t: {"BART": 0, "ANN": 1}.get(t[3], 9))
    print(f"{len(tasks)} fits", flush=True)
    out = Parallel(n_jobs=jobs, verbose=5)(delayed(_one_cross)(*t) for t in tasks)
    pd.concat(out).to_csv(RES / "uci_cross_pred.csv", index=False)


def _one_control(kind, period, resp, model, rep, df):
    """kind = 'insample_norm' : replicate the draft (fit & score on the same normalised data)
              'perm_insample' : same, but y randomly permuted (pure-noise target)
              'perm_cv'       : 5-fold CV on the permuted target
              'uniform_insample': i.i.d. U(0,1) inputs and target, as in the draft's 'RNG simulation'"""
    rng = np.random.default_rng(1000 * rep + 17)
    X, d = design_matrix(df, period)
    y = d[resp + "_n"].to_numpy()
    if kind.startswith("perm"):
        y = rng.permutation(y)
    if kind == "uniform_insample":
        X = rng.random((1000, 6))
        y = rng.random(1000)
    if kind.endswith("insample"):
        p = make_model(model, rep).fit_predict(X, y, X, LEVEL).mean
        err = y - p
    else:
        err = np.empty_like(y)
        for tr, te in KFold(5, shuffle=True, random_state=rep).split(X):
            err[te] = y[te] - make_model(model, rep).fit_predict(X[tr], y[tr], X[te], LEVEL).mean
    return {"kind": kind, "period": period, "response": resp, "model": model, "rep": rep,
            "rmse": float(np.sqrt(np.mean(err ** 2))), "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))}


def control(jobs):
    df = load_uci()
    models = ["Scheffe-L", "SVR", "ANN", "BART", "RF", "GP"]
    tasks = []
    for m in models:
        for resp in RESPONSES:
            tasks.append(("insample_norm", "ALL", resp, m, 0, df))
            for rep in range(3):
                tasks.append(("perm_insample", "ALL", resp, m, rep, df))
                tasks.append(("perm_cv", "ALL", resp, m, rep, df))
        tasks.append(("uniform_insample", "ALL", "AnnRet", m, 0, df))
    tasks.sort(key=lambda t: {"BART": 0, "ANN": 1}.get(t[3], 9))
    print(f"{len(tasks)} fits", flush=True)
    out = Parallel(n_jobs=jobs, verbose=5)(delayed(_one_control)(*t) for t in tasks)
    pd.DataFrame(out).to_csv(RES / "uci_controls.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["within", "cross", "control"])
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--models", nargs="+", help="run only these models (e.g. GBDT); requires --tag")
    ap.add_argument("--tag", help="write results to results/<tag>/ instead of results/")
    a = ap.parse_args()
    if a.models:
        MODEL_ORDER = a.models
    if a.tag:
        RES = RES / a.tag
        RES.mkdir(exist_ok=True)
    t = time.time()
    {"within": within, "cross": cross, "control": control}[a.what](a.jobs)
    print(f"done in {(time.time() - t) / 60:.1f} min", flush=True)
