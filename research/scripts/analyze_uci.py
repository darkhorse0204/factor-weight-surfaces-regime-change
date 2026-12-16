"""Turn raw UCI experiment outputs into the tables and statistics reported in the paper.
Outputs: results/tables/uci_*.csv and results/stats_uci.json"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wss.data import PERIODS, RESPONSES, load_uci  # noqa: E402
from wss.metrics import (corrected_resampled_t, coverage, friedman_nemenyi, holm, interval_score,  # noqa: E402
                         q2, rmse, spearman)
from wss.models import MODEL_ORDER  # noqa: E402
from wss.transfer import decision_table, transfer_table  # noqa: E402

RES = ROOT / "results"
TAB = RES / "tables"
TAB.mkdir(parents=True, exist_ok=True)
STATS = {}


def within():
    df = load_uci()
    oof = pd.read_csv(RES / "uci_within_oof.csv")
    rng_y = df.groupby(["period"])[RESPONSES].agg(lambda s: s.max() - s.min())
    mean_y = df.groupby("period")[RESPONSES].mean()
    rows = []
    for (per, resp, model, rep), g in oof.groupby(["period", "response", "model", "repeat"]):
        y, p = g["y"].to_numpy(), g["pred"].to_numpy()
        r = {"period": per, "response": resp, "model": model, "repeat": rep,
             "q2": q2(y, p, mean_y.loc[per, resp]), "rmse": rmse(y, p),
             "rmse_norm": 0.6 * rmse(y, p) / rng_y.loc[per, resp],   # on the workbook's [0.2, 0.8] scale
             "spearman": spearman(y, p)}
        if g["lo"].notna().all():
            r["cov90"] = coverage(y, g["lo"], g["hi"])
            r["iscore"] = interval_score(y, g["lo"].to_numpy(), g["hi"].to_numpy())
        rows.append(r)
    M = pd.DataFrame(rows)
    M.to_csv(TAB / "uci_within_by_repeat.csv", index=False)
    A = M.groupby(["period", "response", "model"]).mean(numeric_only=True).reset_index()
    A.to_csv(TAB / "uci_within_by_task.csv", index=False)

    main = A[A.period.isin(PERIODS)]
    summ = main.groupby("model")[["q2", "rmse_norm", "spearman", "cov90"]].mean().reindex(MODEL_ORDER)
    summ["q2_median"] = main.groupby("model")["q2"].median().reindex(MODEL_ORDER)
    summ.to_csv(TAB / "uci_within_summary.csv")
    resp_tab = main.pivot_table(index="model", columns="response", values="q2").reindex(MODEL_ORDER)[RESPONSES]
    resp_tab.to_csv(TAB / "uci_within_q2_by_response.csv")
    allp = A[A.period == "ALL"].pivot_table(index="model", columns="response", values="q2").reindex(MODEL_ORDER)[RESPONSES]
    allp.to_csv(TAB / "uci_within_q2_ALLsheet.csv")

    # Friedman / Nemenyi on the 24 independent tasks (4 periods x 6 responses), Mean model excluded
    models = [m for m in MODEL_ORDER if m != "Mean"]
    S = main.pivot_table(index=["period", "response"], columns="model", values="q2")[models]
    chi2, p, ranks, cd = friedman_nemenyi(S.to_numpy())
    STATS["within_friedman"] = {"chi2": chi2, "p": p, "n_tasks": int(S.shape[0]), "cd": cd,
                                "avg_rank": dict(zip(models, map(float, ranks)))}
    # pairwise Wilcoxon of BART against every other model (Holm-adjusted)
    pw = {}
    for m in models:
        if m == "BART":
            continue
        d = S["BART"] - S[m]
        w = stats.wilcoxon(d)
        pw[m] = {"median_diff": float(d.median()), "bart_wins": int((d > 0).sum()), "p": float(w.pvalue)}
    adj = holm([v["p"] for v in pw.values()])
    for (m, v), a in zip(pw.items(), adj):
        v["p_holm"] = float(a)
    STATS["within_bart_vs"] = pw
    # task-level corrected resampled t-test, BART vs ANN (the draft's central comparison)
    byrep = M[M.period.isin(PERIODS)]
    res = []
    for (per, resp), g in byrep.groupby(["period", "response"]):
        b = g[g.model == "BART"].sort_values("repeat")["q2"].to_numpy()
        a = g[g.model == "ANN"].sort_values("repeat")["q2"].to_numpy()
        t, pv = corrected_resampled_t(b - a, n_train=50, n_test=13)
        res.append({"period": per, "response": resp, "bart_minus_ann": float((b - a).mean()), "t": t, "p": pv})
    R = pd.DataFrame(res)
    R["p_holm"] = holm(R["p"])
    R.to_csv(TAB / "uci_bart_vs_ann_tasks.csv", index=False)
    STATS["bart_vs_ann_tasks"] = {"n_sig_bart_better": int(((R.p_holm < 0.05) & (R.bart_minus_ann > 0)).sum()),
                                  "n_sig_ann_better": int(((R.p_holm < 0.05) & (R.bart_minus_ann < 0)).sum()),
                                  "n_tasks": len(R)}
    return A


def cross():
    df = load_uci()
    obs = df[df.period != "ALL"]
    pred = pd.read_csv(RES / "uci_cross_pred.csv")
    fwd = [("P1", "P2", ["P1"]), ("P2", "P3", ["P2"]), ("P3", "P4", ["P3"])]
    exp = [("P1-P2", "P3", ["P1", "P2"]), ("P1-P3", "P4", ["P1", "P2", "P3"])]
    ins = [(p, p, [p]) for p in PERIODS]
    allpairs = [(p, q, [p]) for p in PERIODS for q in PERIODS if p != q]
    T = transfer_table(obs, pred, fwd + exp + ins + allpairs, RESPONSES).drop_duplicates()
    T.to_csv(TAB / "uci_transfer_all.csv", index=False)
    lab = {**{(a, b): "forward" for a, b, _ in fwd}, **{(a, b): "expanding" for a, b, _ in exp},
           **{(a, b): "in-sample" for a, b, _ in ins}}
    T["kind"] = [lab.get((a, b), "any-pair") for a, b in zip(T.train, T.target)]
    for kind in ["in-sample", "forward", "expanding"]:
        T[T.kind == kind].pivot_table(index="model", columns="response", values="spearman")[RESPONSES] \
            .to_csv(TAB / f"uci_transfer_spearman_{kind}.csv")
    T[T.kind == "forward"].pivot_table(index="model", columns="response", values="coverage90")[RESPONSES] \
        .to_csv(TAB / "uci_transfer_coverage_forward.csv")
    T[T.kind == "forward"].pivot_table(index="model", columns="response", values="shape_r2")[RESPONSES] \
        .to_csv(TAB / "uci_transfer_shape_r2_forward.csv")
    # observed cross-period Spearman matrices (no model involved)
    mats = {}
    for r in RESPONSES:
        Mx = np.array([obs[obs.period == p].sort_values("id")[r].to_numpy() for p in PERIODS])
        mats[r] = pd.DataFrame(stats.spearmanr(Mx.T)[0], index=PERIODS, columns=PERIODS).round(4).to_dict()
    STATS["uci_observed_rank_matrices"] = mats
    D = decision_table(obs, pred, fwd + exp, ew_id=63)
    D.to_csv(TAB / "uci_decisions.csv", index=False)
    D.pivot_table(index="model", columns="objective", values="percentile").to_csv(TAB / "uci_decision_percentile.csv")
    return T, D


def controls():
    C = pd.read_csv(RES / "uci_controls.csv")
    s = C.groupby(["kind", "model"])[["rmse", "r2"]].mean().unstack(0)
    s.to_csv(TAB / "uci_controls_summary.csv")
    return s


if __name__ == "__main__":
    what = sys.argv[1:] or ["within", "cross", "controls"]
    if "cross" in what and (RES / "uci_cross_pred.csv").exists():
        cross()
    if "within" in what and (RES / "uci_within_oof.csv").exists():
        within()
    if "controls" in what and (RES / "uci_controls.csv").exists():
        controls()
    old = json.loads((RES / "stats_uci.json").read_text()) if (RES / "stats_uci.json").exists() else {}
    old.update(STATS)
    (RES / "stats_uci.json").write_text(json.dumps(old, indent=2))
    print("ok")
