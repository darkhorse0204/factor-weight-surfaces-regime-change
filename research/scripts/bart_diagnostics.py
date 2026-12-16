"""BART MCMC diagnostics: 4 independent chains per task; split-R-hat (Gelman & Rubin, 1992) of the
posterior draws of f(w) at the 63 design points and of sigma; sensitivity to the number of trees.
-> results/tables/bart_rhat.csv, results/tables/bart_trees_sensitivity.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wss.bart import BART  # noqa: E402
from wss.data import RESPONSES, design_matrix, load_uci  # noqa: E402
from wss.metrics import q2  # noqa: E402


def split_rhat(chains):
    """chains: (n_chains, n_draws) -> split R-hat."""
    c = np.asarray(chains)
    h = c.shape[1] // 2
    s = np.vstack([c[:, :h], c[:, h:2 * h]])
    m, n = s.shape
    W = s.var(axis=1, ddof=1).mean()
    B = n * s.mean(axis=1).var(ddof=1)
    var = (n - 1) / n * W + B / n
    return float(np.sqrt(var / W)) if W > 0 else 1.0


def chain(period, resp, seed):
    df = load_uci()
    X, d = design_matrix(df, period)
    r = BART(m=50, n_burn=1000, n_draws=1000, seed=seed).fit(X, d[resp].to_numpy())
    return period, resp, seed, r.train_draws, r.sigma_draws


def trees(period, resp, m):
    df = load_uci()
    X, d = design_matrix(df, period)
    y = d[resp].to_numpy()
    p = np.empty_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        p[te] = BART(m=m, n_burn=1000, n_draws=1000, seed=3).fit(X[tr], y[tr], X[te]).test_mean
    return {"period": period, "response": resp, "m": m, "q2": q2(y, p)}


if __name__ == "__main__":
    out = Parallel(n_jobs=11)(delayed(chain)(p, r, s) for p in ["P1", "P3"] for r in RESPONSES for s in range(4))
    rows = []
    for p in ["P1", "P3"]:
        for r in RESPONSES:
            f = np.stack([o[3] for o in out if o[0] == p and o[1] == r])      # (4, draws, 63)
            sg = np.stack([o[4] for o in out if o[0] == p and o[1] == r])
            rh = [split_rhat(f[:, :, k]) for k in range(f.shape[2])]
            rows.append({"period": p, "response": r, "rhat_f_median": float(np.median(rh)),
                         "rhat_f_max": float(np.max(rh)), "share_f_rhat_lt_1.1": float(np.mean(np.array(rh) < 1.1)),
                         "rhat_sigma": split_rhat(sg)})
    pd.DataFrame(rows).to_csv(ROOT / "results/tables/bart_rhat.csv", index=False)
    print(pd.DataFrame(rows).round(3))
    sens = Parallel(n_jobs=11)(delayed(trees)(p, r, m) for p in ["P1", "P3"] for r in RESPONSES for m in (20, 50, 200))
    S = pd.DataFrame(sens)
    S.to_csv(ROOT / "results/tables/bart_trees_sensitivity.csv", index=False)
    print(S.pivot_table(index=["period", "response"], columns="m", values="q2").round(3))
