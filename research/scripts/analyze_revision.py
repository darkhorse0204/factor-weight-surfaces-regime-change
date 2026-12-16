"""Analyses added in response to reviewers (all from stored predictions and returns unless noted).

  costs       walk-forward turnover including monthly re-weighting to the target mix; net-of-cost Sharpe ratios
  dependence  dependence-aware inference: circular block bootstrap over overlapping regime transitions, TOST
              equivalence of each surrogate with persistence, regime-clustered within-regime comparisons
  sensitivity equivalence margins 0.025/0.05/0.10, block lengths 2/3/4, leave-one-transition-out and the six
              transitions that share no regime; includes the GBDT check
  iscore      Gneiting-Raftery interval scores within and across regimes (scaled by the outcome's cross-sectional SD)
  regret      standardised regret of the decisions (French laboratory)
  capdec      decisions restricted to diversified design points (largest weight <= 0.5)
  gbdt        gradient-boosted trees (LightGBM) robustness check        [needs results/gbdt/]
  capwf       walk-forward with a 0.5 cap on every concept weight      [needs results/cap50/]

Outputs: results/tables/rev_*.csv and results/stats_rev.json.
Usage: python scripts/analyze_revision.py [part ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wss.data import FACTORS, PERIODS, load_uci  # noqa: E402
from wss.metrics import block_bootstrap_sharpe_diff, interval_score, sharpe  # noqa: E402
from wss.transfer import OBJECTIVES  # noqa: E402

RES, TAB = ROOT / "results", ROOT / "results" / "tables"
STATS: dict = {}
FR_RESP = ["AnnRet", "ExcRet", "SysRisk", "TotRisk", "AbsWin", "RelWin", "Sharpe"]
RET_TYPE = ["AnnRet", "ExcRet", "Sharpe", "AbsWin", "RelWin"]
RISK_TYPE = ["TotRisk", "SysRisk"]
COSTS_BP = [0, 10, 25, 50]
DELTA = 0.05          # equivalence margin in Spearman rho
BLOCK_T = 3           # block length (transitions) for the circular block bootstrap over regime transitions


# ------------------------------------------------------------------ helpers
def cbb_means(x, block=BLOCK_T, n_boot=20000, seed=0):
    """Circular block bootstrap distribution of the mean of a short, serially dependent sequence."""
    x = np.asarray(x, float)
    T = x.size
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    st = rng.integers(0, T, (n_boot, nb))
    idx = ((st[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :T]) % T
    return x[idx].mean(1)


def ci(dist, level=0.95):
    a = (1 - level) / 2
    return float(np.quantile(dist, a)), float(np.quantile(dist, 1 - a))


def p_two_sided(dist, obs):
    c = dist - dist.mean()
    return float(np.mean(np.abs(c) >= abs(obs)))


# ------------------------------------------------------------------ costs
def simulate_turnover(W: pd.DataFrame, R: pd.DataFrame, strategy: str):
    """Constant-mix implementation used in the walk-forward test: the portfolio is reset to the target weights at the
    start of every month; targets change every July. Returns monthly traded value sum|dw| (buys + sells)."""
    tw = W[W.strategy == strategy].assign(date=lambda d: d.date.astype(str)).set_index("date")[FACTORS]
    tgt = tw.reindex(R.index).ffill().to_numpy()
    r = R[FACTORS].to_numpy()
    traded = np.zeros(len(R))
    for t in range(1, len(R)):
        w = tgt[t - 1]
        gross = w * (1 + r[t - 1])
        drift = gross / gross.sum()
        traded[t] = np.abs(tgt[t] - drift).sum()
    return traded


def costs():
    R = pd.read_csv(RES / "fr_rolling_returns.csv", index_col=0)
    W = pd.read_csv(RES / "fr_rolling_weights.csv")
    rf = R["RF"].to_numpy()
    july = np.array([d.endswith("-07") for d in R.index])
    strategies = list(W.strategy.unique())
    traded = {s: simulate_turnover(W, R, s) for s in strategies}
    rows = []
    for s in strategies:
        tr = traded[s]
        years = len(R) / 12
        row = {"strategy": s,
               "oneway_turnover_pa": float(tr.sum() / 2 / years),
               "oneway_turnover_july_pa": float(tr[july].sum() / 2 / years),
               "oneway_turnover_drift_pa": float(tr[~july].sum() / 2 / years)}
        for c in COSTS_BP:
            net = R[s].to_numpy() - c / 1e4 * tr
            row[f"sharpe_{c}bp"] = sharpe(net - rf)
        rows.append(row)
    T = pd.DataFrame(rows).set_index("strategy")
    # net-of-cost Sharpe difference vs EW at 25 and 50 bp (paired circular block bootstrap, 12-month blocks)
    for c in (25, 50):
        ew = R["EW"].to_numpy() - c / 1e4 * traded["EW"] - rf
        for s in strategies:
            if s == "EW":
                continue
            net = R[s].to_numpy() - c / 1e4 * traded[s] - rf
            d, p, (lo, hi) = block_bootstrap_sharpe_diff(net, ew, n_boot=4000, block=12, seed=11)
            T.loc[s, f"dsharpe_{c}bp"] = d
            T.loc[s, f"p_{c}bp"] = p
    T.to_csv(TAB / "rev_costs.csv")
    STATS["costs"] = {"n_months": int(len(R)), "first": R.index[0], "last": R.index[-1],
                      "n_rebalances": int(july.sum()), "last_holding_months": int(len(R) - np.where(july)[0][-1])}
    print(T.round(3).to_string())


# ------------------------------------------------------------------ dependence-aware inference
def dependence():
    A = pd.read_csv(TAB / "fr_transfer_all.csv")
    A = A[A.kind == "forward"]
    out = {}
    # (1) rank persistence by response with block-bootstrap CIs over the 11 overlapping transitions
    pers = A[A.model == "Persistence"].pivot_table(index="train", columns="response", values="spearman")
    rows = []
    for r in FR_RESP:
        x = pers[r].to_numpy()
        dist = cbb_means(x, seed=1)
        lo, hi = ci(dist)
        rows.append({"response": r, "mean_rho": x.mean(), "ci_lo": lo, "ci_hi": hi, "n_positive": int((x > 0).sum()),
                     "n": int(x.size)})
    P = pd.DataFrame(rows)
    P.to_csv(TAB / "rev_persistence_ci.csv", index=False)
    out["persistence"] = P.set_index("response").to_dict("index")
    # (2) surrogate minus persistence, averaged over indicator groups within each transition; TOST at margin DELTA
    piv = A.pivot_table(index=["train", "response"], columns="model", values="spearman")
    rows = []
    for m in [c for c in piv.columns if c not in ("Persistence", "Mean")]:
        for grp, resp in (("return-type", RET_TYPE), ("risk-type", RISK_TYPE)):
            d = (piv[m] - piv["Persistence"]).unstack("response")[resp].mean(axis=1).to_numpy()
            dist = cbb_means(d, seed=2)
            lo90, hi90 = ci(dist, 0.90)
            lo95, hi95 = ci(dist, 0.95)
            rows.append({"model": m, "group": grp, "mean_diff": d.mean(), "ci90_lo": lo90, "ci90_hi": hi90,
                         "ci95_lo": lo95, "ci95_hi": hi95, "p_diff": p_two_sided(dist, d.mean()),
                         "equivalent": bool(lo90 > -DELTA and hi90 < DELTA)})
    E = pd.DataFrame(rows)
    E.to_csv(TAB / "rev_equivalence.csv", index=False)
    out["equivalence"] = {f"{r.model}|{r.group}": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
                                                    for k, v in r._asdict().items() if k not in ("model", "group", "Index")}
                          for r in E.itertuples()}
    out["delta"] = DELTA
    out["block_transitions"] = BLOCK_T
    # (3) within-regime ANN vs BART, regime-clustered
    U = pd.read_csv(TAB / "uci_within_by_task.csv")
    U = U[U.period.isin(PERIODS)].groupby(["period", "response", "model"]).q2.mean().unstack("model")
    F = pd.read_csv(TAB / "fr_within_by_task.csv").groupby(["block", "response", "model"]).q2.mean().unstack("model")
    rows = []
    for name, D, lev in (("UCI", U, "period"), ("French", F, "block")):
        for a, b in (("ANN", "BART"), ("GP", "BART"), ("Scheffe-SC-Ridge", "BART")):
            per = (D[a] - D[b]).groupby(level=lev).mean().to_numpy()
            rng = np.random.default_rng(3)
            boot = np.array([rng.choice(per, per.size).mean() for _ in range(20000)])
            lo, hi = ci(boot)
            rows.append({"data": name, "a": a, "b": b, "mean_diff": per.mean(), "ci_lo": lo, "ci_hi": hi,
                         "n_regimes_a_better": int((per > 0).sum()), "n_regimes": int(per.size),
                         "sign_test_p": float(stats.binomtest(int((per > 0).sum()), per.size).pvalue)})
    C = pd.DataFrame(rows)
    C.to_csv(TAB / "rev_within_clustered.csv", index=False)
    out["within_clustered"] = {f"{r.data}|{r.a}-{r.b}": {k: float(v) for k, v in r._asdict().items()
                                                        if k in ("mean_diff", "ci_lo", "ci_hi", "n_regimes_a_better",
                                                                 "n_regimes", "sign_test_p")} for r in C.itertuples()}
    # (4) BART decision gains vs EW per transition, block-bootstrap CI
    D = pd.read_csv(TAB / "fr_decisions.csv")
    rows = []
    for obj in OBJECTIVES:
        g = D[(D.model == "BART") & (D.objective == obj)].sort_values("train").gain_vs_EW.to_numpy()
        dist = cbb_means(g, seed=4)
        lo, hi = ci(dist)
        rows.append({"objective": obj, "mean_gain": g.mean(), "ci_lo": lo, "ci_hi": hi, "p": p_two_sided(dist, g.mean())})
    G = pd.DataFrame(rows)
    G.to_csv(TAB / "rev_decision_gain_ci.csv", index=False)
    out["decision_gain"] = G.set_index("objective").to_dict("index")
    STATS["dependence"] = out
    print(P.round(3).to_string()); print(E.round(3).to_string()); print(C.round(3).to_string()); print(G.round(4).to_string())


# ------------------------------------------------------------------ sensitivity of the dependence-aware inference
MARGINS = (0.025, 0.05, 0.10)
BLOCKS = (2, 3, 4)


def _french_forward_rho():
    """Forward rank correlations per transition x response x model, including the GBDT check if it has been run."""
    from wss.metrics import spearman
    A = pd.read_csv(TAB / "fr_transfer_all.csv")
    A = A[A.kind == "forward"][["train", "response", "model", "spearman"]]
    gp = RES / "gbdt" / "fr_cross_pred.csv"
    if gp.exists():
        Fd = pd.read_csv(RES / "fr_blocks_data.csv")
        G = pd.read_csv(gp)
        G = G[G.model == "GBDT"]
        blocks = sorted(Fd.block.unique())
        rows = []
        for a, b in zip(blocks[:-1], blocks[1:]):
            tgt = Fd[Fd.block == b].sort_values("id")
            for r in FR_RESP:
                g = G[(G.train == a) & (G.response == r)].sort_values("id")
                rows.append({"train": a, "response": r, "model": "GBDT", "spearman": spearman(tgt[r].to_numpy(), g.pred.to_numpy())})
        A = pd.concat([A, pd.DataFrame(rows)], ignore_index=True)
    return A


def _bound(x, block, seed):
    """Smallest equivalence margin supported by the 90% block-bootstrap CI of the mean of x."""
    lo, hi = ci(cbb_means(x, block=block, seed=seed), 0.90)
    return max(abs(lo), abs(hi)), lo, hi


def _t_bound(x):
    lo, hi = stats.t.interval(0.90, x.size - 1, loc=x.mean(), scale=x.std(ddof=1) / np.sqrt(x.size))
    return max(abs(lo), abs(hi)), lo, hi


def sensitivity():
    A = _french_forward_rho()
    piv = A.pivot_table(index=["train", "response"], columns="model", values="spearman")
    trans = sorted(A.train.unique())                       # 11 forward transitions, B01->B02 ... B11->B12
    disjoint = trans[::2]                                   # B01->B02, B03->B04, ..., B11->B12: no regime shared
    rows = []
    for m in [c for c in piv.columns if c not in ("Persistence", "Mean")]:
        for grp, resp in (("return-type", RET_TYPE), ("risk-type", RISK_TYPE)):
            s = (piv[m] - piv["Persistence"]).unstack("response")[resp].mean(axis=1)
            x = s.to_numpy()
            row = {"model": m, "group": grp, "mean_diff": float(x.mean())}
            for b in BLOCKS:
                row[f"bound_b{b}"] = _bound(x, b, seed=2 if b == BLOCK_T else 20 + b)[0]   # primary = same draws as dependence()
            loto = [_bound(s.drop(t).to_numpy(), BLOCK_T, seed=30)[0] for t in trans]
            row["bound_loto_max"] = float(max(loto))
            row["loto_mean_min"] = float(min(s.drop(t).mean() for t in trans))
            row["loto_mean_max"] = float(max(s.drop(t).mean() for t in trans))
            row["bound_disjoint_t"] = _t_bound(s.loc[disjoint].to_numpy())[0]
            schemes = [f"bound_b{b}" for b in BLOCKS] + ["bound_loto_max", "bound_disjoint_t"]
            row["bound_worst"] = float(max(row[k] for k in schemes))
            for d in MARGINS:
                row[f"equiv_{d}_primary"] = bool(row[f"bound_b{BLOCK_T}"] < d)
                row[f"equiv_{d}_all"] = bool(row["bound_worst"] < d)
            rows.append(row)
    E = pd.DataFrame(rows)
    E.to_csv(TAB / "rev_equivalence_sensitivity.csv", index=False)
    # rank persistence itself: block lengths, leave-one-transition-out, disjoint transitions
    pers = piv["Persistence"].unstack("response")
    prow = []
    for r in FR_RESP:
        s = pers[r]
        row = {"response": r, "mean_rho": float(s.mean())}
        for b in BLOCKS:
            lo, hi = ci(cbb_means(s.to_numpy(), block=b, seed=1 if b == BLOCK_T else 40 + b))
            row[f"ci_b{b}_lo"], row[f"ci_b{b}_hi"] = lo, hi
        loto = [s.drop(t).mean() for t in trans]
        row["loto_min"], row["loto_max"] = float(min(loto)), float(max(loto))
        x = s.loc[disjoint].to_numpy()
        lo, hi = stats.t.interval(0.95, x.size - 1, loc=x.mean(), scale=x.std(ddof=1) / np.sqrt(x.size))
        row["disjoint_mean"], row["disjoint_lo"], row["disjoint_hi"] = float(x.mean()), float(lo), float(hi)
        prow.append(row)
    P = pd.DataFrame(prow)
    P.to_csv(TAB / "rev_persistence_sensitivity.csv", index=False)
    summ = {f"n_equiv_{d}_{k}": int(E[f"equiv_{d}_{k}"].sum()) for d in MARGINS for k in ("primary", "all")}
    summ.update({"n_tests": int(len(E)), "n_models": int(E.model.nunique()), "max_bound_primary": float(E[f"bound_b{BLOCK_T}"].max()),
                 "max_bound_worst": float(E.bound_worst.max()), "n_transitions": len(trans), "n_disjoint": len(disjoint),
                 "fail_0.025_primary": sorted(set(E.loc[~E["equiv_0.025_primary"], "model"])),
                 "fail_0.05_all": sorted(set(E.loc[~E["equiv_0.05_all"], "model"])),
                 "fail_0.10_all": sorted(set(E.loc[~E["equiv_0.1_all"], "model"]))})
    STATS["sensitivity"] = {"summary": summ,
                            "equivalence": {f"{r.model}|{r.group}": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
                                                                    for k, v in r._asdict().items() if k not in ("model", "group", "Index")}
                                            for r in E.itertuples()},
                            "persistence": P.set_index("response").to_dict("index")}
    print(E.round(3).to_string()); print(P.round(3).to_string()); print(summ)


# ------------------------------------------------------------------ interval scores
def _scaled_is(y, lo, hi, sd):
    return interval_score(y, lo, hi) / sd


def iscore():
    rows = []
    # within regime: out-of-fold intervals
    Uo = pd.read_csv(RES / "uci_within_oof.csv")
    Uo = Uo[Uo.period.isin(PERIODS) & Uo.lo.notna()]
    for (per, r, m, rep), g in Uo.groupby(["period", "response", "model", "repeat"]):
        rows.append({"data": "UCI", "protocol": "within", "model": m, "unit": per, "response": r,
                     "is": _scaled_is(g.y.to_numpy(), g.lo.to_numpy(), g.hi.to_numpy(), g.y.std(ddof=1))})
    Fo = pd.read_csv(RES / "fr_within_oof.csv")
    Fo = Fo[Fo.lo.notna()]
    for (b, r, m), g in Fo.groupby(["block", "response", "model"]):
        rows.append({"data": "French", "protocol": "within", "model": m, "unit": b, "response": r,
                     "is": _scaled_is(g.y.to_numpy(), g.lo.to_numpy(), g.hi.to_numpy(), g.y.std(ddof=1))})
    # next regime
    U = load_uci()
    Uc = pd.read_csv(RES / "uci_cross_pred.csv")
    for a, b in zip(PERIODS[:-1], PERIODS[1:]):
        tgt = U[U.period == b].set_index("id")
        for (r, m), g in Uc[(Uc.train == a) & Uc.lo.notna()].groupby(["response", "model"]):
            g = g.sort_values("id")
            y = tgt.loc[g.id, r].to_numpy()
            rows.append({"data": "UCI", "protocol": "next", "model": m, "unit": a, "response": r,
                         "is": _scaled_is(y, g.lo.to_numpy(), g.hi.to_numpy(), y.std(ddof=1))})
    Fd = pd.read_csv(RES / "fr_blocks_data.csv")
    Fc = pd.read_csv(RES / "fr_cross_pred.csv")
    blocks = sorted(Fd.block.unique())
    for a, b in zip(blocks[:-1], blocks[1:]):
        tgt = Fd[Fd.block == b].set_index("id")
        for (r, m), g in Fc[(Fc.train == a) & Fc.lo.notna()].groupby(["response", "model"]):
            g = g.sort_values("id")
            y = tgt.loc[g.id, r].to_numpy()
            rows.append({"data": "French", "protocol": "next", "model": m, "unit": a, "response": r,
                         "is": _scaled_is(y, g.lo.to_numpy(), g.hi.to_numpy(), y.std(ddof=1))})
    I = pd.DataFrame(rows)
    S = I.groupby(["data", "protocol", "model"])["is"].median().unstack(["data", "protocol"])
    S.to_csv(TAB / "rev_interval_score.csv")
    STATS["iscore"] = {f"{d}|{p}|{m}": float(v) for (d, p), col in S.items() for m, v in col.dropna().items()}
    print(S.round(2).to_string())


# ------------------------------------------------------------------ regret
def regret():
    D = pd.read_csv(TAB / "fr_decisions.csv")
    Fd = pd.read_csv(RES / "fr_blocks_data.csv")
    sd = {}
    for b, g in Fd.groupby("block"):
        for obj, (fn, _) in OBJECTIVES.items():
            sd[(b, obj)] = float(np.std(fn(g.sort_values("id")).to_numpy(), ddof=1))
    D["std_regret"] = [r.regret / sd[(r.target, r.objective)] for r in D.itertuples()]
    T = D.groupby(["model", "objective"]).std_regret.mean().unstack("objective")[list(OBJECTIVES)]
    T.to_csv(TAB / "rev_regret.csv")
    STATS["regret"] = {m: {o: float(v) for o, v in row.items()} for m, row in T.iterrows()}
    print(T.round(2).to_string())


# ------------------------------------------------------------------ capped decisions (design points)
def capdec():
    Fd = pd.read_csv(RES / "fr_blocks_data.csv")
    Fc = pd.read_csv(RES / "fr_cross_pred.csv")
    blocks = sorted(Fd.block.unique())
    Wd = Fd[Fd.block == blocks[0]].sort_values("id")[FACTORS].to_numpy()
    ok = Wd.max(1) <= 0.5 + 1e-9
    ew_id = int(np.where((Wd > 0).all(1))[0][0]) + 1
    rows = []
    for a, b in zip(blocks[:-1], blocks[1:]):
        tgt = Fd[Fd.block == b].sort_values("id")
        hist = Fd[Fd.block == a].sort_values("id")
        cands = {"Persistence": hist.reset_index(drop=True)}
        p = Fc[Fc.train == a].pivot_table(index=["model", "id"], columns="response", values="pred")
        for m in ("Scheffe-SC-Ridge", "ANN", "GP", "BART"):
            cands[m] = p.loc[m].sort_index().reset_index(drop=True)
        for obj, (fn, maximise) in OBJECTIVES.items():
            sgn = 1 if maximise else -1
            real = sgn * fn(tgt).to_numpy()
            pct = stats.rankdata(real) / len(real)
            for m, tab in cands.items():
                for capname, mask in (("all", np.ones_like(ok)), ("cap50", ok)):
                    score = np.where(mask, sgn * fn(tab).to_numpy(), -np.inf)
                    j = int(np.argmax(score))
                    rows.append({"train": a, "objective": obj, "model": m, "set": capname, "percentile": pct[j],
                                 "beat_EW": bool(real[j] > real[ew_id - 1]), "chosen_max_w": float(Wd[j].max()),
                                 "chosen_id": j + 1})
            rows.append({"train": a, "objective": obj, "model": "EW", "set": "cap50", "percentile": pct[ew_id - 1],
                         "beat_EW": False, "chosen_max_w": 1 / 6})
    D = pd.DataFrame(rows)
    T = D.groupby(["set", "model", "objective"]).agg(percentile=("percentile", "mean"), wins=("beat_EW", "sum")).unstack("objective")
    T.to_csv(TAB / "rev_capped_decisions.csv")
    share_vertex = D[(D.set == "all") & (D.model != "EW") & D.objective.isin(["AnnRet", "ExcRet", "RelWin", "RetRisk"])]
    cap = D[D.set == "cap50"].pivot_table(index=["train", "objective"], columns="model", values="chosen_id")
    agree = {m: float((cap[m] == cap["Persistence"]).mean()) for m in ("Scheffe-SC-Ridge", "ANN", "GP", "BART")}
    STATS["capdec"] = {"share_vertex_return_choices_all": float((share_vertex.chosen_max_w > 0.99).mean()),
                       "agree_with_persistence_cap50": agree,
                       "pct": {f"{s}|{m}|{o}": float(v) for (s, m), row in T["percentile"].iterrows() for o, v in row.items()},
                       "wins": {f"{s}|{m}|{o}": int(v) for (s, m), row in T["wins"].iterrows() for o, v in row.items()}}
    print(T["percentile"].round(2).to_string())


# ------------------------------------------------------------------ GBDT robustness check
def gbdt():
    gdir = RES / "gbdt"
    out = {}
    # within-regime Q2 (UCI: per period x response x repeat, pooled out-of-fold; French: per block x response)
    def q2(g):
        y, p = g.y.to_numpy(), g.pred.to_numpy()
        return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    rows = []
    U = pd.concat([pd.read_csv(RES / "uci_within_oof.csv"), pd.read_csv(gdir / "uci_within_oof.csv")])
    U = U[U.period.isin(PERIODS)]
    uq = U.groupby(["period", "response", "repeat", "model"]).apply(q2, include_groups=False).groupby(["period", "response", "model"]).mean()
    F = pd.concat([pd.read_csv(RES / "fr_within_oof.csv"), pd.read_csv(gdir / "fr_within_oof.csv")])
    fq = F.groupby(["block", "response", "model"]).apply(q2, include_groups=False)
    for name, s in (("UCI", uq), ("French", fq)):
        m = s.groupby("model").mean()
        rk = s.unstack("model").rank(axis=1, ascending=False).mean()
        for mod in m.index:
            rows.append({"data": name, "model": mod, "mean_q2": float(m[mod]), "avg_rank": float(rk[mod])})
    Wq = pd.DataFrame(rows)
    # transfer: forward Spearman, French and UCI
    from wss.metrics import spearman
    Ud = load_uci()
    Uc = pd.concat([pd.read_csv(RES / "uci_cross_pred.csv"), pd.read_csv(gdir / "uci_cross_pred.csv")])
    Fd = pd.read_csv(RES / "fr_blocks_data.csv")
    Fc = pd.concat([pd.read_csv(RES / "fr_cross_pred.csv"), pd.read_csv(gdir / "fr_cross_pred.csv")])
    trows = []
    for name, obs, pred, unit, units in (("UCI", Ud, Uc, "period", PERIODS), ("French", Fd, Fc, "block", sorted(Fd.block.unique()))):
        for a, b in zip(units[:-1], units[1:]):
            tgt = obs[obs[unit] == b].set_index("id")
            src = obs[obs[unit] == a].set_index("id")
            for r in (["AnnRet", "ExcRet", "TotRisk", "SysRisk"] if name == "UCI" else FR_RESP):
                y = tgt.sort_index()[r].to_numpy()
                trows.append({"data": name, "train": a, "response": r, "model": "Persistence",
                              "rho": spearman(y, src.sort_index()[r].to_numpy())})
                for mod in ("GBDT", "RF", "ANN", "BART"):
                    g = pred[(pred.train == a) & (pred.response == r) & (pred.model == mod)].sort_values("id")
                    trows.append({"data": name, "train": a, "response": r, "model": mod, "rho": spearman(y, g.pred.to_numpy())})
    Tr = pd.DataFrame(trows).groupby(["data", "model", "response"]).rho.mean().unstack("response")
    Wq.to_csv(TAB / "rev_gbdt_within.csv", index=False)
    Tr.to_csv(TAB / "rev_gbdt_transfer.csv")
    out["within"] = {f"{r.data}|{r.model}": {"mean_q2": r.mean_q2, "avg_rank": r.avg_rank} for r in Wq.itertuples()}
    out["transfer"] = {f"{d}|{m}": {k: float(v) for k, v in row.dropna().items()} for (d, m), row in Tr.iterrows()}
    STATS["gbdt"] = out
    print(Wq.round(3).to_string()); print(Tr.round(2).to_string())


# ------------------------------------------------------------------ capped walk-forward
def capwf():
    cdir = RES / "cap50"
    R = pd.read_csv(cdir / "fr_rolling_returns.csv", index_col=0)
    W = pd.read_csv(cdir / "fr_rolling_weights.csv")
    rf = R["RF"].to_numpy()
    rows = []
    for s in W.strategy.unique():
        r = R[s].to_numpy()
        tr = simulate_turnover(W, R, s)
        row = {"strategy": s, "sharpe": sharpe(r - rf), "ann_vol": float(r.std(ddof=1) * np.sqrt(12)),
               "ann_return": float(np.prod(1 + r) ** (12 / r.size) - 1), "oneway_turnover_pa": float(tr.sum() / 2 / (len(R) / 12)),
               "sharpe_50bp": sharpe(r - 50 / 1e4 * tr - rf),
               "avg_max_weight": float(W[W.strategy == s][FACTORS].max(1).mean())}
        if s != "EW":
            d, p, (lo, hi) = block_bootstrap_sharpe_diff(r - rf, R["EW"].to_numpy() - rf, n_boot=4000, block=12, seed=11)
            row.update({"dsharpe": d, "p": p, "ci_lo": lo, "ci_hi": hi, "vol_ratio": float(r.std() / R["EW"].std())})
        rows.append(row)
    T = pd.DataFrame(rows).set_index("strategy")
    T.to_csv(TAB / "rev_capped_walkforward.csv")
    STATS["capwf"] = {s: {k: float(v) for k, v in row.dropna().items()} for s, row in T.iterrows()}
    print(T.round(3).to_string())


PARTS = {"costs": costs, "dependence": dependence, "sensitivity": sensitivity, "iscore": iscore, "regret": regret,
         "capdec": capdec, "gbdt": gbdt, "capwf": capwf}

if __name__ == "__main__":
    parts = sys.argv[1:] or list(PARTS)
    path = RES / "stats_rev.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    for p in parts:
        if p == "gbdt" and not (RES / "gbdt" / "fr_cross_pred.csv").exists():
            print("skip gbdt (run scripts/run_*.py --models GBDT --tag gbdt first)"); continue
        if p == "capwf" and not (RES / "cap50" / "fr_rolling_returns.csv").exists():
            print("skip capwf (run scripts/run_french.py rolling --cap 0.5 --tag cap50 first)"); continue
        print(f"===== {p}")
        PARTS[p]()
    old.update(STATS)
    path.write_text(json.dumps(old, indent=2, default=float))
