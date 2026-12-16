"""Tables and statistics for the French-library external validation. -> results/tables/fr_*.csv, results/stats_fr.json"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wss.metrics import (block_bootstrap_sharpe_diff, coverage, friedman_nemenyi, q2, rmse, sharpe,  # noqa: E402
                         spearman)
from wss.models import MODEL_ORDER  # noqa: E402
from wss.transfer import decision_table, transfer_table  # noqa: E402

RES, TAB = ROOT / "results", ROOT / "results" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
RESP = ["AnnRet", "ExcRet", "SysRisk", "TotRisk", "AbsWin", "RelWin", "Sharpe"]
STATS = {}


def blocks():
    fd = pd.read_csv(RES / "fr_blocks_data.csv")
    bl = sorted(fd.block.unique())
    return fd, bl


def within():
    oof = pd.read_csv(RES / "fr_within_oof.csv")
    fd, _ = blocks()
    mean_y = fd.groupby("block")[RESP].mean()
    rows = []
    for (b, r, m), g in oof.groupby(["block", "response", "model"]):
        y, p = g.y.to_numpy(), g.pred.to_numpy()
        d = {"block": b, "response": r, "model": m, "q2": q2(y, p, mean_y.loc[b, r]), "spearman": spearman(y, p)}
        if g.lo.notna().all():
            d["cov90"] = coverage(y, g.lo, g.hi)
        rows.append(d)
    A = pd.DataFrame(rows)
    A.to_csv(TAB / "fr_within_by_task.csv", index=False)
    A.pivot_table(index="model", columns="response", values="q2").reindex(MODEL_ORDER)[RESP].to_csv(TAB / "fr_within_q2.csv")
    A.pivot_table(index="model", columns="response", values="spearman").reindex(MODEL_ORDER)[RESP].to_csv(TAB / "fr_within_spearman.csv")
    A.pivot_table(index="model", columns="response", values="cov90")[RESP].to_csv(TAB / "fr_within_cov90.csv")
    models = [m for m in MODEL_ORDER if m != "Mean"]
    S = A.pivot_table(index=["block", "response"], columns="model", values="q2")[models]
    chi2, p, ranks, cd = friedman_nemenyi(S.to_numpy())
    STATS["fr_within_friedman"] = {"chi2": chi2, "p": p, "n_tasks": int(S.shape[0]), "cd": cd,
                                   "avg_rank": dict(zip(models, map(float, ranks)))}


def cross():
    fd, bl = blocks()
    obs = fd.rename(columns={"block": "period"})
    pred = pd.read_csv(RES / "fr_cross_pred.csv")
    fwd = [(bl[i], bl[i + 1], [bl[i]]) for i in range(len(bl) - 1)]
    ins = [(b, b, [b]) for b in bl]
    T = transfer_table(obs, pred, fwd + ins, RESP)
    T["kind"] = np.where(T.train == T.target, "in-sample", "forward")
    T.to_csv(TAB / "fr_transfer_all.csv", index=False)
    for k in ["in-sample", "forward"]:
        T[T.kind == k].pivot_table(index="model", columns="response", values="spearman")[RESP].to_csv(TAB / f"fr_transfer_spearman_{k}.csv")
    T[T.kind == "forward"].pivot_table(index="model", columns="response", values="coverage90")[RESP].to_csv(TAB / "fr_transfer_coverage_forward.csv")
    T[T.kind == "forward"].pivot_table(index="model", columns="response", values="shape_r2")[RESP].to_csv(TAB / "fr_transfer_shape_r2_forward.csv")
    # is rank persistence positive? one-sample Wilcoxon over the 11 transitions, per response (Persistence = raw data)
    P = T[(T.kind == "forward") & (T.model == "Persistence")]
    test = {}
    for r in RESP:
        x = P[P.response == r].spearman.to_numpy()
        w = stats.wilcoxon(x)
        test[r] = {"mean_rho": float(x.mean()), "median_rho": float(np.median(x)), "n_pos": int((x > 0).sum()),
                   "n": int(x.size), "wilcoxon_p": float(w.pvalue),
                   "t_p": float(stats.ttest_1samp(x, 0).pvalue)}
    STATS["fr_rank_persistence"] = test
    # does any model transfer better than the raw data? paired Wilcoxon vs Persistence, return & risk
    comp = {}
    F = T[T.kind == "forward"]
    for r in ["AnnRet", "Sharpe", "TotRisk", "SysRisk"]:
        base = F[(F.model == "Persistence") & (F.response == r)].set_index("train").spearman
        comp[r] = {}
        for m in MODEL_ORDER:
            if m == "Mean":
                continue
            x = F[(F.model == m) & (F.response == r)].set_index("train").spearman.reindex(base.index)
            d = x - base
            comp[r][m] = {"mean_diff": float(d.mean()),
                          "p": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}
    STATS["fr_model_vs_persistence"] = comp
    D = decision_table(obs, pred, fwd, ew_id=63)
    D.to_csv(TAB / "fr_decisions.csv", index=False)
    D.pivot_table(index="model", columns="objective", values="percentile").to_csv(TAB / "fr_decision_percentile.csv")
    D.pivot_table(index="model", columns="objective", values="gain_vs_EW").to_csv(TAB / "fr_decision_gain_vs_ew.csv")
    dec = {}
    for obj in D.objective.unique():
        dec[obj] = {}
        for m in D.model.unique():
            if m == "EW":
                continue
            g = D[(D.objective == obj) & (D.model == m)].gain_vs_EW.to_numpy()
            dec[obj][m] = {"mean_gain": float(g.mean()), "n_beat": int((g > 0).sum()), "n": int(g.size),
                           "p": float(stats.wilcoxon(g).pvalue) if np.any(g != 0) else 1.0}
    STATS["fr_decision_vs_ew"] = dec


def rolling():
    R = pd.read_csv(RES / "fr_rolling_returns.csv", index_col=0)
    W = pd.read_csv(RES / "fr_rolling_weights.csv")
    strategies = [c for c in W.strategy.unique()]
    rf = R["RF"].to_numpy()
    rows = []
    for s in strategies + ["MKT"] + ["BP", "ROE", "SP", "RET", "MV", "SR"]:
        r = R[s].to_numpy()
        wealth = np.cumprod(1 + r)
        dd = 1 - wealth / np.maximum.accumulate(wealth)
        row = {"strategy": s, "ann_return": float(wealth[-1] ** (12 / r.size) - 1),
               "ann_vol": float(r.std(ddof=1) * np.sqrt(12)), "sharpe": sharpe(r - rf),
               "max_drawdown": float(dd.max())}
        if s in strategies:
            g = W[W.strategy == s].sort_values("date")[["BP", "ROE", "SP", "RET", "MV", "SR"]].to_numpy()
            row["turnover_per_rebalance"] = float(np.abs(np.diff(g, axis=0)).sum(1).mean() / 2)
            row["avg_max_weight"] = float(g.max(1).mean())
        if s != "EW":
            d, p, ci = block_bootstrap_sharpe_diff(r - rf, R["EW"].to_numpy() - rf, n_boot=4000, block=12, seed=11)
            row.update({"sharpe_diff_vs_EW": d, "p_vs_EW": p, "ci_lo": ci[0], "ci_hi": ci[1]})
            # variance-ratio test vs EW (HAC-robust would be preferable; here a block-bootstrap of log vol ratio)
            rng = np.random.default_rng(5)
            T_ = r.size
            e = R["EW"].to_numpy()
            obs = np.log(r.std() / e.std())
            bs = []
            for _ in range(2000):
                st = rng.integers(0, T_, int(np.ceil(T_ / 12)))
                idx = (st[:, None] + np.arange(12)).ravel()[:T_] % T_
                bs.append(np.log(r[idx].std() / e[idx].std()))
            bs = np.array(bs)
            row["vol_ratio_vs_EW"] = float(np.exp(obs))
            row["p_vol_vs_EW"] = float(np.mean(np.abs(bs - bs.mean()) >= abs(obs)))
        rows.append(row)
    P = pd.DataFrame(rows)
    P.to_csv(TAB / "fr_rolling_performance.csv", index=False)
    STATS["fr_rolling_period"] = [str(R.index[0]), str(R.index[-1]), int(len(R))]


if __name__ == "__main__":
    what = sys.argv[1:] or ["within", "cross", "rolling"]
    for w in what:
        f = {"within": (within, "fr_within_oof.csv"), "cross": (cross, "fr_cross_pred.csv"),
             "rolling": (rolling, "fr_rolling_returns.csv")}[w]
        if (RES / f[1]).exists():
            f[0]()
    old = json.loads((RES / "stats_fr.json").read_text()) if (RES / "stats_fr.json").exists() else {}
    old.update(STATS)
    (RES / "stats_fr.json").write_text(json.dumps(old, indent=2))
    print("ok")
