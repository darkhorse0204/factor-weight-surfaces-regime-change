"""Results, discussion, abstract and tables. All numbers are read from N (msnumbers.load())."""
from __future__ import annotations

import numpy as np
import pandas as pd

from msnumbers import f2, f3, pval

N: dict = {}
RET3 = ["AnnRet", "ExcRet", "Sharpe"]
ML = {"Mean": "Mean (null)", "Persistence": "Persistence (no model)", "Scheffe-L": "Scheffé linear",
      "Scheffe-Q": "Scheffé quadratic", "Scheffe-SC-Ridge": "Scheffé sp. cubic (ridge)", "RF": "Random forest",
      "SVR": "SVR", "ANN": "Neural network", "GP": "Gaussian process", "BART": "BART", "EW": "Equal weight (1/N)",
      "BestDesign-Sharpe": "Best design point (max Sharpe)", "BestDesign-MinRisk": "Best design point (min risk)",
      "GBDT": "Gradient boosting (LightGBM)", "MV-MaxSharpe": "Mean–variance max-Sharpe", "MV-MinVar": "Minimum variance", "Scheffe-Q-Sharpe": "Scheffé-Q max-Sharpe",
      "GP-Sharpe": "GP max-Sharpe", "BART-Sharpe": "BART max-Sharpe", "Scheffe-Q-MinRisk": "Scheffé-Q min-risk",
      "GP-MinRisk": "GP min-risk", "BART-MinRisk": "BART min-risk", "MKT": "Market (CRSP VW)"}
RL = {"AnnRet": "Ann. return", "ExcRet": "Excess return", "SysRisk": "Syst. risk", "TotRisk": "Total risk",
      "AbsWin": "Abs. win rate", "RelWin": "Rel. win rate", "Sharpe": "Sharpe", "RetRisk": "Return/risk"}
OBJ = {"AnnRet": "max return", "ExcRet": "max alpha", "RelWin": "max rel. win", "RetRisk": "max return/risk",
       "TotRisk": "min total risk", "SysRisk": "min beta"}

CAP_FIG1 = ("Study design. Weight vectors of six stock-picking concepts are allocated by a simplex-centroid mixture design, "
            "back-tested in successive market regimes, and modelled by eight surrogates and a constant null model. The surrogates are evaluated by four protocols "
            "of increasing decision relevance (E1–E4).")

GAP = ("Section 2 identifies five gaps. (1) Liu and Yeh (2017) evaluated neural-network surrogates across periods by correlation, and "
       "Yeh and Liu (2020) validated a polynomial surrogate on a single temporal split judged visually; neither compares the surrogate "
       "with a no-model persistence baseline or reports statistical inference. (2) Interpolation to untried weights within a history and transfer to a future regime have not been separated. "
       "(3) The calibration of posterior intervals under regime change has not been examined. (4) Model-chosen weights have not been "
       "compared with the 1/N rule, which is notoriously hard to beat (DeMiguel et al., 2009). (5) The finance literature predicts an "
       "asymmetry, with risk surfaces transferable and return surfaces not (Merton, 1980; Chopra & Ziemba, 1993). Liu and Yeh (2017) "
       "observed it informally in four periods, but it has not been tested formally against a persistence baseline or over a long history, and it is distinct from conditional factor timing, which uses state variables (Section 2.4). "
       "We formulate four hypotheses; H1–H3 concern prediction and H4 concerns decisions. They were "
       "derived from this literature, although (see Section 8) the UCI data had been explored descriptively before they were written.")


# ============================================================== helper accessors
def w(model, col="q2"):
    return N["uci_within"].loc[model, col]


def su(*keys):
    d = N["su"]
    for k in keys:
        d = d[k]
    return d


def sf(*keys):
    d = N["sf"]
    for k in keys:
        d = d[k]
    return d


def rb(a, b, blk):
    for r in sf("robust", "blocks"):
        if r["a"] == a and r["b"] == b and r["block"] == blk:
            return r
    raise KeyError((a, b, blk))


def roll(s, col):
    return N["fr_roll"].loc[s, col]


def ordn(x):
    """72 -> '72nd'."""
    n = int(round(x))
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def dep(*keys):
    d = N["rev"]["dependence"]
    for k in keys:
        d = d[k]
    return d


def eq_summary():
    E = dep("equivalence")
    diffs = [v["mean_diff"] for v in E.values()]
    bound = max(max(abs(v["ci90_lo"]), abs(v["ci90_hi"])) for v in E.values())
    return min(diffs), max(diffs), bound, all(v["equivalent"] for v in E.values())


def sens(*keys):
    d = N["rev"]["sensitivity"]
    for k in keys:
        d = d[k]
    return d


def sens_text():
    s = sens("summary")
    E = sens("equivalence")
    P = sens("persistence")
    worst05 = [k for k, v in E.items() if v["bound_worst"] >= 0.05]
    w05 = ""
    if worst05:
        m, g = worst05[0].split("|")
        w05 = (f"; at ±0.05 all are equivalent except the {ML[m].lower().replace('scheffé', 'Scheffé')} model for {g} indicators when only "
               f"the six transitions that share no regime are used (bound {f3(E[worst05[0]]['bound_worst'])})")
    lo_b = min(P["TotRisk"][f"ci_b{b}_lo"] for b in (2, 3, 4))
    hi_b = max(P["TotRisk"][f"ci_b{b}_hi"] for b in (2, 3, 4))
    return (f"Because the margin was chosen post hoc, Table ⟨table_equiv_sens⟩ shows how this conclusion depends on it and on the "
            f"inference scheme. At ±0.10 every surrogate and LightGBM is equivalent to persistence under every scheme{w05}; at ±0.025, "
            f"{s['n_equiv_0.025_all']} of the {s['n_tests']} comparisons remain equivalent under every scheme, so a margin that tight "
            f"cannot be supported with eleven transitions. The persistence results are equally robust: with blocks of two to four "
            f"transitions the 95% interval for total risk stays within [{f2(lo_b)}, {f2(hi_b)}], leaving out any one transition moves "
            f"its mean between {f2(P['TotRisk']['loto_min'])} and {f2(P['TotRisk']['loto_max'])}, and over the six transitions that "
            f"share no regime it is {f2(P['TotRisk']['disjoint_mean'])} "
            f"{ci_txt(P['TotRisk']['disjoint_lo'], P['TotRisk']['disjoint_hi'])} (t interval), whereas the interval for annual return "
            f"includes zero under every scheme ({ci_txt(P['AnnRet']['disjoint_lo'], P['AnnRet']['disjoint_hi'])} over the six).")


def table_equiv_sens(m):
    E = sens("equivalence")
    rows = []
    for mod in ["Scheffe-L", "Scheffe-Q", "Scheffe-SC-Ridge", "RF", "SVR", "ANN", "GP", "BART", "GBDT"]:
        r, k = E[f"{mod}|return-type"], E[f"{mod}|risk-type"]
        worst = max(r["bound_worst"], k["bound_worst"])
        verdict = ["yes" if worst < d else "no" for d in (0.025, 0.05, 0.10)]
        rows.append([ML[mod], f3(r["mean_diff"]), f3(r["bound_b3"]), f3(r["bound_worst"]),
                     f3(k["mean_diff"]), f3(k["bound_b3"]), f3(k["bound_worst"])] + verdict)
    m.table(["Model", "Return Δρ", "Return bound (primary)", "Return bound (worst)", "Risk Δρ", "Risk bound (primary)",
             "Risk bound (worst)", "Equiv. at ±0.025", "Equiv. at ±0.05", "Equiv. at ±0.10"], rows,
            "Sensitivity of the equivalence with persistence (French laboratory, 11 forward transitions). Δρ: mean difference "
            "between the surrogate's and persistence's rank correlation, averaged over return-type or risk-type indicators.",
            notes="Bound: smallest margin δ for which the 90% confidence interval of Δρ lies inside ±δ (two one-sided tests at 5%). "
                  "Primary: circular block bootstrap with blocks of three transitions. Worst: largest bound over blocks of two, three "
                  "and four transitions, leave-one-transition-out (block of three) and a t interval over the six transitions that share "
                  "no regime. Equiv.: equivalent under every scheme (worst bound below the margin). GBDT: supplementary learner "
                  "(Section 6.6).", font_size=7.5)


def ci_txt(lo, hi, fmt=f2):
    return f"[{fmt(lo)}, {fmt(hi)}]"


# ============================================================== abstract & previews
def abstract():
    fr = sf("fr_rank_persistence")
    d = N["fr_roll"]
    C = N["rev_costs"]
    pc = N["rev"]["dependence"]["persistence"]
    ret_rhos = [fr[r]["mean_rho"] for r in ["AnnRet", "ExcRet", "Sharpe", "RelWin", "AbsWin"]]
    return (
        "Weighted-scoring stock selection combines stock-picking concepts with weights usually set by judgement. Mixture designs "
        "and neural networks have been proposed to learn the mapping from weights to portfolio performance. We ask whether such "
        "learned surfaces support the decision they are built for: choosing weights for a *future* market regime. Using the public UCI "
        "mixture-design data (63 weightings of six concepts; four US regimes, 1990–2010) and a 60-year laboratory built from Kenneth "
        "French Data Library portfolios (twelve regimes, 1963–2023), we evaluate eight surrogates, including Bayesian additive regression "
        "trees (BART) and Gaussian processes, against a no-model persistence baseline by nested cross-validation, cross-regime transfer, interval calibration and decision tests "
        "with dependence-aware inference. "
        f"Within a regime the surrogates interpolate well (neural network: mean out-of-fold Q² = {f2(w('ANN'))} on the UCI tasks), and a tuned neural network beats BART "
        f"in {24 - su('within_bart_vs','ANN','bart_wins')} of 24 tasks. Across regimes, rankings of weightings by return, alpha, win "
        f"rate or Sharpe ratio do not persist (mean rank correlation {f2(min(ret_rhos))} to {f2(max(ret_rhos))}), whereas rankings by "
        f"total and systematic risk do (ρ = {f2(fr['TotRisk']['mean_rho'])}, 95% CI [{f2(pc['TotRisk']['ci_lo'])}, "
        f"{f2(pc['TotRisk']['ci_hi'])}], and {f2(fr['SysRisk']['mean_rho'])}). Every surrogate's next-regime ranking is statistically "
        "equivalent to that of the raw back-test (post hoc margin ±0.05 in rank correlation), and predictive intervals lose nearly all coverage. In a walk-forward test "
        f"(1968–2026), surrogate-guided weights reduce volatility (−{(1-d.loc['BART-MinRisk','vol_ratio_vs_EW'])*100:.0f}% before costs) but do "
        f"not improve the Sharpe ratio (BART {f2(d.loc['BART-Sharpe','sharpe'])} vs {f2(d.loc['EW','sharpe'])} for equal weights; "
        f"{f2(C.loc['BART-Sharpe','sharpe_50bp'])} vs {f2(C.loc['EW','sharpe_50bp'])} after 50 bp costs). For portfolios mixed "
        "from concept portfolios, learned factor-weight surfaces are useful for risk control, not return maximisation.")


def walk_abstract():
    if "fr_roll" not in N:
        return ""
    d = N["fr_roll"]
    return (f"In a walk-forward test from 1968 to 2026, the BART max-Sharpe rule earns a Sharpe ratio of {f2(d.loc['BART-Sharpe','sharpe'])} versus "
            f"{f2(d.loc['EW','sharpe'])} for equal weights, while the BART min-risk rule lowers volatility by "
            f"{(1-d.loc['BART-MinRisk','vol_ratio_vs_EW'])*100:.0f}%.")


def findings_preview():
    fr = sf("fr_rank_persistence")
    return ("Our main findings are as follows. First, the problem is easy *within* a regime: several surrogates achieve out-of-fold Q² "
            f"between {f2(w('GP'))} and {f2(w('ANN'))}, but win rates remain hard to predict, and in-sample fit statistics are uninformative "
            "because flexible models fit pure noise. Second, the decision-relevant problem is different: rankings of weightings by return-type "
            "indicators do not persist from one regime to the next, while rankings by risk do, and no model improves on the raw back-test. "
            f"Third, Bayesian intervals that can be close to nominal within a regime (BART on the UCI data: {w('BART','cov90')*100:.0f}%) are "
            "severely overconfident across regimes. Fourth, the asymmetry carries over to decisions: surrogate-guided weights deliver lower risk than 1/N but not "
            "higher risk-adjusted returns. "
            "The asymmetry is robust to the regime length, to value- versus equal-weighted concept portfolios, to dependence-aware "
            "inference, to transaction costs, to a cap on concept weights and to the addition of a gradient-boosting learner.")


def data_fig_items():
    """Risk-return position of the 63 weightings in each regime (end of Section 4)."""
    from wss_data_bridge import uci_frame
    U = uci_frame()
    U = U[U.period.isin(["P1", "P2", "P3", "P4"])]
    F = pd.read_csv(N["tab"].parent / "fr_blocks_data.csv")
    gu, gf = U.groupby("period").AnnRet, F.groupby("block").AnnRet
    pc = lambda x: f"{x*100:.1f}%"
    return [
        ("p", f"Fig. ⟨fig_regimes_risk_return⟩ places the 63 weightings in risk–return space in every regime. Within a regime the weightings form "
              "a compact cloud, but the cloud moves from one regime to the next. In the UCI data the mean annual return of the 63 weightings "
              f"ranges from {pc(gu.mean().min())} to {pc(gu.mean().max())} across the four periods, and in the French laboratory from "
              f"{pc(gf.mean().min())} to {pc(gf.mean().max())} across the twelve regimes. The variation between regimes is larger than the "
              f"variation between weightings (standard deviation of the regime means {pc(gu.mean().std())} versus an average within-regime "
              f"standard deviation of {pc(gu.std().mean())} for the UCI data; {pc(gf.mean().std())} versus {pc(gf.std().mean())} for the "
              "French laboratory). A surrogate fitted in one regime must therefore predict where a moving cloud will be, not only its shape."),
        ("fig", ("fig_regimes_risk_return.png",
                 "Annual return against total risk of the 63 weightings in each regime: (a) the four UCI periods, (b) the twelve five-year "
                 "regimes of the French laboratory (darker = later). Outlined markers show the equal-weight portfolio.")),
    ]


# ============================================================== tables
def table_lit(m):
    rows = [
        ["Liu & Yeh (2017)", "US; 6 concepts; simplex-centroid (63); 4 five-year periods", "Neural network",
         "Fit in one period, correlation in later periods; optimised weights vs S&P 500",
         "Introduced data and approach; no baseline, inference or 1/N"],
        ["Yeh & Liu (2020)", "Taiwan; 5 concepts; simplex-centroid (31); 1997–2008 / 2009–2015",
         "Scheffé-type polynomial regression", "One temporal split; adjusted R²; frontier judged visually",
         "No 1/N benchmark, no inference, no uncertainty"],
        ["Gu et al. (2020)", "US stocks 1957–2016, 900+ predictors", "Linear, trees, neural networks",
         "Recursive out-of-sample", "Predicts stock returns, not weight surfaces"],
        ["DeMiguel et al. (2009)", "7 data sets", "14 allocation models", "Rolling out-of-sample",
         "No model consistently beats 1/N"],
        ["Avramov et al. (2023)", "US cross-section", "Deep learning", "Out-of-sample with frictions",
         "ML gains shrink under economic restrictions"],
        ["This study", "UCI (US, 4 regimes) + French laboratory (US, 12 regimes)",
         "8 surrogates incl. BART, GP, Scheffé; null model", "Nested CV; cross-regime transfer; coverage; decisions; walk-forward",
         "Separates interpolation from transfer; tests vs 1/N"],
    ]
    m.table(["Study", "Data and design", "Models", "Validation", "Relation to this paper"], rows,
            "Closest studies and how this paper differs.", font_size=8,
            col_widths=[2.6, 4.0, 3.0, 3.6, 3.2])


def table_data(m):
    from wss_data_bridge import uci_summary
    rows = uci_summary()
    m.table(["Indicator", "Definition", "P1 1990–95", "P2 1995–00", "P3 2000–05", "P4 2005–10"], rows,
            "UCI performance indicators: mean (standard deviation) across the 63 weightings in each period.",
            notes="Definitions follow the data set documentation and Liu and Yeh (2017); excess return and systematic risk are CAPM-type quantities "
                  "relative to the market (Liu & Yeh, 2017; Yeh & Liu, 2020). The French laboratory computes the same indicators "
                  "from quarterly returns as described in Section 4.2.", font_size=8, col_widths=[2.3, 4.4, 2.5, 2.5, 2.5, 2.5])


def table_controls(m):
    C = pd.read_csv(N["tab"].parent / "uci_controls.csv")
    s = C.groupby(["kind", "model"])[["rmse", "r2"]].mean()
    allq = pd.read_csv(N["tab"] / "uci_within_by_task.csv")
    allq = allq[allq.period == "ALL"].groupby("model")[["rmse_norm", "q2"]].mean()
    rows = []
    for mdl in ["Scheffe-L", "SVR", "RF", "ANN", "GP", "BART"]:
        rows.append([ML[mdl],
                     f3(s.loc[("insample_norm", mdl), "rmse"]), f2(s.loc[("insample_norm", mdl), "r2"]),
                     f3(allq.loc[mdl, "rmse_norm"]), f2(allq.loc[mdl, "q2"]),
                     f2(s.loc[("perm_insample", mdl), "r2"]), f2(s.loc[("perm_cv", mdl), "r2"]),
                     f3(s.loc[("uniform_insample", mdl), "rmse"])])
    m.table(["Model", "In-sample RMSE", "In-sample R²", "CV RMSE", "CV Q²", "Permuted: in-sample R²",
             "Permuted: CV R²", "Uniform noise: in-sample RMSE"], rows,
            "Replication of an in-sample protocol and negative controls (UCI 20-year sheet, normalised [0.2, 0.8] scale; mean over "
            "the six indicators).",
            notes="CV: repeated 4 × 5-fold cross-validation. Permuted: outcomes randomly permuted (three permutations). Uniform noise: "
                  "1,000 i.i.d. U(0,1) inputs and outputs; the best possible out-of-sample RMSE is about 0.289.", font_size=8)


def table_within(m):
    T = N["uci_within_resp"]
    S = N["uci_within"]
    ranks = su("within_friedman", "avg_rank")
    rows = []
    for mdl in ["Mean", "Scheffe-L", "Scheffe-Q", "Scheffe-SC-Ridge", "RF", "SVR", "ANN", "GP", "BART"]:
        r = [ML[mdl]] + [f2(T.loc[mdl, c]) for c in ["AnnRet", "ExcRet", "SysRisk", "TotRisk", "AbsWin", "RelWin"]]
        r += [f2(S.loc[mdl, "q2"]), f3(S.loc[mdl, "rmse_norm"]), f2(S.loc[mdl, "spearman"]),
              (f"{ranks[mdl]:.2f}" if mdl in ranks else "—"),
              (f2(S.loc[mdl, "cov90"]) if not np.isnan(S.loc[mdl, "cov90"]) else "—")]
        rows.append(r)
    fr = su("within_friedman")
    m.table(["Model", "Ann. ret.", "Exc. ret.", "Syst. risk", "Total risk", "Abs. win", "Rel. win", "Mean Q²",
             "RMSE [0.2,0.8]", "ρ", "Avg. rank", "Cov. 90%"], rows,
            "Within-regime interpolation on the UCI data (E1): out-of-fold Q² by indicator (mean over P1–P4 and four CV repetitions).",
            notes=f"Avg. rank: Friedman mean rank over 24 tasks (1 = best; χ² = {fr['chi2']:.1f}, p < 0.001; Nemenyi critical "
                  f"difference at 5% = {fr['cd']:.2f}). ρ: Spearman correlation between out-of-fold predictions and outcomes. Cov. 90%: "
                  "empirical coverage of nominal 90% predictive intervals (models with predictive distributions only).", font_size=7.5)


def table_transfer(m):
    U = N["uci_tr_forward"]
    F = N["fr_tr_fwd"]
    US = N["uci_shape_fwd"]
    FS = N["fr_shape_fwd"]
    rows = []
    for mdl in ["Persistence", "Scheffe-L", "Scheffe-Q", "Scheffe-SC-Ridge", "RF", "SVR", "ANN", "GP", "BART"]:
        rows.append([ML[mdl]] + [f2(U.loc[mdl, c]) for c in ["AnnRet", "ExcRet", "TotRisk", "SysRisk"]]
                    + [f2(F.loc[mdl, c]) for c in ["AnnRet", "Sharpe", "TotRisk", "SysRisk"]]
                    + [f2(FS.loc[mdl, "AnnRet"]), f2(FS.loc[mdl, "TotRisk"])])
    if "rev_gbdt_transfer" in N:
        G = N["rev_gbdt_transfer"].set_index(["data", "model"])
        rows.append([ML["GBDT"] + " (§6.6)"] + [f2(G.loc[("UCI", "GBDT"), c]) for c in ["AnnRet", "ExcRet", "TotRisk", "SysRisk"]]
                    + [f2(G.loc[("French", "GBDT"), c]) for c in ["AnnRet", "Sharpe", "TotRisk", "SysRisk"]] + ["—", "—"])
    m.table(["Model", "UCI ret.", "UCI α", "UCI σ", "UCI β", "FR ret.", "FR Sharpe", "FR σ", "FR β",
             "FR shape R² ret.", "FR shape R² σ"], rows,
            "Cross-regime transfer (E2): rank correlation between predictions from regime τ and outcomes in regime τ + 1 "
            "(mean over 3 UCI and 11 French forward transitions) and level-free shape R².",
            notes="Persistence predicts each weighting's next-regime outcome by its own outcome in regime τ (no model). All eight "
                  "surrogates are shown; the constant null model has no ranking and is omitted. GBDT is the supplementary learner of "
                  "Section 6.6 (shape R² not computed). "
                  "Shape R² < 0: the de-meaned predicted surface describes the next regime worse than a flat surface.", font_size=7.5)


def table_decisions(m):
    U = N["uci_dec"]
    F = N["fr_dec"]
    dec = sf("fr_decision_vs_ew")
    rows = []
    for mdl in ["EW", "Persistence", "Scheffe-SC-Ridge", "ANN", "GP", "BART"]:
        rows.append([ML[mdl]] + [f2(U.loc[mdl, o]) for o in ["AnnRet", "RetRisk", "TotRisk"]]
                    + [f2(F.loc[mdl, o]) for o in ["AnnRet", "ExcRet", "RelWin", "RetRisk", "TotRisk", "SysRisk"]])
    b = ["BART vs EW: wins / 11", "", "", ""] + [f"{dec[o]['BART']['n_beat']} ({pval(dec[o]['BART']['p']).replace('= ', '')})"
                                             for o in ["AnnRet", "ExcRet", "RelWin", "RetRisk", "TotRisk", "SysRisk"]]
    rows.append(b)
    m.table(["Selection rule", "UCI max ret.", "UCI max ret./risk", "UCI min σ", "FR max ret.", "FR max α",
             "FR max rel. win", "FR max ret./risk", "FR min σ", "FR min β"], rows,
            "Decision quality (E4): mean realised percentile, in the next regime, of the weighting chosen in the current regime "
            "(1 = best of 63; 0.5 = median).",
            notes="UCI: 3 single-period and 2 expanding-window decisions per objective (descriptive). French: 11 forward decisions; "
                  "the last row counts transitions in which BART's choice beat EW, with the Wilcoxon signed-rank p-value on the gains "
                  "in parentheses.",
            font_size=7.5)


def table_walkforward(m):
    d = N["fr_roll"]
    order = ["EW", "MKT", "BestDesign-Sharpe", "MV-MaxSharpe", "Scheffe-Q-Sharpe", "GP-Sharpe", "BART-Sharpe",
             "BestDesign-MinRisk", "MV-MinVar", "Scheffe-Q-MinRisk", "GP-MinRisk", "BART-MinRisk"]
    rows = []
    for s in order:
        r = d.loc[s]
        rows.append([ML[s], f"{r.ann_return*100:.1f}", f"{r.ann_vol*100:.1f}", f2(r.sharpe), f"{r.max_drawdown*100:.0f}",
                     ("—" if s in ("EW",) or pd.isna(r.get("sharpe_diff_vs_EW")) else f"{f3(r.sharpe_diff_vs_EW)} [{f3(r.ci_lo)}, {f3(r.ci_hi)}]"),
                     ("—" if s == "EW" or pd.isna(r.get("p_vs_EW")) else ("< 0.001" if r.p_vs_EW < 0.001 else f"{r.p_vs_EW:.3f}")),
                     ("—" if s == "EW" or pd.isna(r.get("vol_ratio_vs_EW")) else f"{r.vol_ratio_vs_EW:.2f} ({'< 0.001' if r.p_vol_vs_EW < 0.001 else format(r.p_vol_vs_EW, '.3f')})"),
                     ("—" if s not in N["rev_costs"].index else f"{N['rev_costs'].loc[s, 'oneway_turnover_pa']*100:.0f}")])
    per = sf("fr_rolling_period")
    c = N["rev"]["costs"]
    m.table(["Strategy", "Return % p.a.", "Vol. % p.a.", "Sharpe", "Max DD %", "ΔSharpe vs EW [95% CI]", "p", "Vol. ratio (p)",
             "Turnover % p.a."], rows,
            f"Walk-forward test on the French laboratory (E4), July 1968 to October 2026 ({per[2]} months; {c['n_rebalances']} annual "
            f"rebalancing dates, the last holding period has {c['last_holding_months']} months), gross of costs. Target weights are "
            "re-estimated every July from the previous 60 months and kept as a constant mix (reset at the start of every month).",
            notes="ΔSharpe and volatility-ratio inference: paired circular block bootstrap (12-month blocks). Turnover: average annual "
                  "one-way turnover across the six concept portfolios, ½Σ|Δw|, including the monthly reset of drifted weights; trading "
                  "inside the concept portfolios is not included.", font_size=7.5)


def table_costs(m):
    C = N["rev_costs"]
    order = ["EW", "BestDesign-Sharpe", "MV-MaxSharpe", "Scheffe-Q-Sharpe", "GP-Sharpe", "BART-Sharpe",
             "BestDesign-MinRisk", "MV-MinVar", "Scheffe-Q-MinRisk", "GP-MinRisk", "BART-MinRisk"]
    rows = []
    for s in order:
        r = C.loc[s]
        rows.append([ML[s], f"{r.oneway_turnover_pa*100:.0f}", f2(r.sharpe_0bp), f2(r.sharpe_10bp), f2(r.sharpe_25bp),
                     f2(r.sharpe_50bp), "—" if s == "EW" else f"{f3(r.dsharpe_50bp)} ({pval(r.p_50bp).replace('= ', '')})"])
    m.table(["Strategy", "Turnover % p.a.", "Sharpe gross", "Sharpe 10 bp", "Sharpe 25 bp", "Sharpe 50 bp",
             "ΔSharpe vs EW at 50 bp (p)"], rows,
            "Walk-forward Sharpe ratios net of proportional trading costs of 10, 25 and 50 basis points per side at the "
            "level of the six concept portfolios.",
            notes="Costs are charged per side on the two-way traded value Σ|Δw| (twice the one-way turnover shown) at every monthly "
                  "reset and annual re-selection. Equal weights also "
                  "trade, because drifted weights are reset every month. p: paired circular block bootstrap (12-month blocks).",
            font_size=7.5)


def table_iscore(m):
    S = N["rev_iscore"]
    rows = []
    for mod in ["Mean", "Scheffe-L", "Scheffe-Q", "GP", "BART"]:
        r = S.loc[mod]
        rows.append([ML[mod], f2(r[("UCI", "within")]), f2(r[("UCI", "next")]), f2(r[("French", "within")]),
                     f2(r[("French", "next")])])
    m.table(["Model", "UCI within regime", "UCI next regime", "French within regime", "French next regime"], rows,
            "Interval score of nominal 90% predictive intervals (Gneiting & Raftery, 2007), scaled by the cross-sectional standard "
            "deviation of the outcome in the evaluated regime (median over tasks; lower is better).",
            notes="Within regime: out-of-fold intervals (E1). Next regime: intervals from a model fitted in regime τ evaluated on the "
                  "outcomes of regime τ + 1 (3 UCI and 11 French transitions). Mean (null): constant predictor with Student-t intervals.",
            font_size=8)


def table_regret(m):
    R = N["rev_regret"]
    rows = []
    for mod in ["EW", "Persistence", "Scheffe-SC-Ridge", "ANN", "GP", "BART"]:
        rows.append([ML[mod]] + [f2(R.loc[mod, o]) for o in ["AnnRet", "ExcRet", "RelWin", "RetRisk", "TotRisk", "SysRisk"]])
    m.table(["Selection rule", "Max return", "Max alpha", "Max rel. win", "Max return/risk", "Min total risk", "Min beta"], rows,
            "French laboratory: mean standardised regret of the weighting chosen in regime τ, evaluated in regime τ + 1 (11 "
            "transitions; 0 = the ex-post best of the 63 weightings).",
            notes="Regret is the shortfall of the chosen weighting relative to the ex-post best design point, divided by the "
                  "cross-sectional standard deviation of the objective across the 63 weightings in regime τ + 1.", font_size=8)


def table_capped(m):
    T = N["rev_capped_walkforward"].set_index("strategy")
    order = ["EW", "BestDesign-Sharpe", "MV-MaxSharpe", "Scheffe-Q-Sharpe", "GP-Sharpe", "BART-Sharpe",
             "BestDesign-MinRisk", "MV-MinVar", "Scheffe-Q-MinRisk", "GP-MinRisk", "BART-MinRisk"]
    rows = []
    for s in order:
        r = T.loc[s]
        rows.append([ML[s], f2(r.sharpe), f2(r.sharpe_50bp),
                     "—" if s == "EW" else f"{f3(r.dsharpe)} [{f3(r.ci_lo)}, {f3(r.ci_hi)}]",
                     "—" if s == "EW" else pval(r.p).replace("= ", ""),
                     "—" if s == "EW" else f"{r.vol_ratio:.2f}", f"{r.oneway_turnover_pa*100:.0f}", f"{r.avg_max_weight:.2f}"])
    m.table(["Strategy", "Sharpe gross", "Sharpe 50 bp", "ΔSharpe vs EW [95% CI]", "p", "Vol. ratio", "Turnover % p.a.",
             "Mean max. weight"], rows,
            "Walk-forward test with every concept weight capped at 0.5 (candidate lattice, best design point and mean–variance "
            "portfolios alike), July 1968 to October 2026.",
            notes="Surrogates are fitted to all 63 design points but may only choose weightings whose largest weight is at most 0.5 "
                  "(2,247 of the 3,003 lattice points). Inference as in Table ⟨table_walkforward⟩.", font_size=7.5)


def table_gbdt(m):
    Wq = N["rev_gbdt_within"].set_index(["data", "model"])
    Tr = N["rev_gbdt_transfer"].set_index(["data", "model"])
    rows = []
    for mod in ["GBDT", "ANN", "BART", "RF", "Persistence"]:
        g = lambda d: "—" if (d, mod) not in Wq.index else f2(Wq.loc[(d, mod), "mean_q2"])
        rk = lambda d: "—" if (d, mod) not in Wq.index else f"{Wq.loc[(d, mod), 'avg_rank']:.2f}"
        t = lambda d, r: f2(Tr.loc[(d, mod), r])
        rows.append([ML[mod], g("UCI"), rk("UCI"), g("French"), rk("French"),
                     t("UCI", "AnnRet"), t("UCI", "TotRisk"), t("French", "AnnRet"), t("French", "Sharpe"), t("French", "TotRisk")])
    m.table(["Model", "UCI Q²", "UCI rank", "FR Q²", "FR rank", "UCI ρ ret.", "UCI ρ σ", "FR ρ ret.", "FR ρ Sharpe", "FR ρ σ"], rows,
            "Robustness: gradient-boosted trees. Within-regime out-of-fold Q² and Friedman mean rank among all ten learners "
            "(E1), and mean forward rank correlation with next-regime outcomes (E2).",
            notes="GBDT: LightGBM with learning rate, number of trees, leaves and minimum leaf size tuned by inner five-fold "
                  "cross-validation (nested). It is a supplementary check, added after the primary comparisons and not part of the pre-specified hypotheses.",
            font_size=7.5)


# ============================================================== results narrative
def results_items():
    S = N["uci_within"]
    fr = sf("fr_rank_persistence")
    dec = sf("fr_decision_vs_ew")
    ctrl = pd.read_csv(N["tab"].parent / "uci_controls.csv").groupby(["kind", "model"])[["rmse", "r2"]].mean()
    bva = su("within_bart_vs", "ANN")
    items = [
        ("h2", "6.1 Replication of an in-sample protocol and negative controls"),
        ("p", "Table ⟨table_controls⟩ shows why in-sample error statistics are uninformative for this problem. Scored on the data they were fitted to, "
              f"the models reach normalised RMSEs between {f3(ctrl.loc[('insample_norm','ANN'),'rmse'])} (neural network) and "
              f"{f3(ctrl.loc[('insample_norm','Scheffe-L'),'rmse'])} (Scheffé linear). When the outcomes are randomly permuted, so that no "
              f"relation with the weights exists, the Gaussian process still attains an in-sample R² of {f2(ctrl.loc[('perm_insample','GP'),'r2'])} "
              f"and the random forest {f2(ctrl.loc[('perm_insample','RF'),'r2'])}; cross-validation correctly returns negative values for every "
              f"model (between {f2(min(ctrl.loc[('perm_cv',x),'r2'] for x in ['ANN','BART','GP','RF','SVR','Scheffe-L']))} and "
              f"{f2(max(ctrl.loc[('perm_cv',x),'r2'] for x in ['ANN','BART','GP','RF','SVR','Scheffe-L']))}). On pure uniform noise the random "
              f"forest reaches an in-sample RMSE of {f3(ctrl.loc[('uniform_insample','RF'),'rmse'])}, far below the out-of-sample floor of 0.289. "
              "Small in-sample errors are therefore no evidence of predictive skill on these data, and all subsequent results are "
              "out-of-fold or out-of-regime."),
        ("table", table_controls),
        ("h2", "6.2 Within-regime interpolation (RQ1)"),
        ("p", f"Within a regime, untried weightings can be predicted well (Table ⟨table_within⟩, Fig. ⟨fig2_within_regime_q2⟩). Averaged over the 24 UCI tasks, the neural network "
              f"attains the highest out-of-fold Q² ({f2(w('ANN'))}), followed by the ridge special-cubic Scheffé model ({f2(w('Scheffe-SC-Ridge'))}), "
              f"BART ({f2(w('BART'))}), the Gaussian process ({f2(w('GP'))}), SVR ({f2(w('SVR'))}) and the random forest ({f2(w('RF'))}). The "
              f"Friedman test rejects equal performance (χ² = {su('within_friedman','chi2'):.1f}, p < 0.001). The unpenalised quadratic Scheffé "
              f"model overfits (mean Q² {f2(w('Scheffe-Q'))}), which shows that the mixture structure must be combined with regularisation. "
              "Return and risk indicators are predictable (Q² between about 0.65 and 0.85 for the best models), whereas the win rates, which are counts over "
              "only 20 quarters, are not (Q² ≤ 0.36). H1 is supported."),
        ("p", f"BART does not outperform a tuned neural network. The network outperforms BART in "
              f"{24 - bva['bart_wins']} of 24 tasks (median ΔQ² = {f2(-bva['median_diff'])}; Wilcoxon, Holm-adjusted p {pval(bva['p_holm'])}); "
              f"task-level corrected resampled t-tests find the network significantly better in {su('bart_vs_ann_tasks','n_sig_ann_better')} "
              f"tasks and BART significantly better in none. Because the six indicators of a regime are computed from the same returns, "
              "tasks are not independent; averaged within each regime, the network's Q² exceeds BART's in all "
              f"{int(dep('within_clustered','UCI|ANN-BART','n_regimes'))} UCI periods (mean difference "
              f"{f2(dep('within_clustered','UCI|ANN-BART','mean_diff'))}, regime-bootstrap 95% CI "
              f"{ci_txt(dep('within_clustered','UCI|ANN-BART','ci_lo'), dep('within_clustered','UCI|ANN-BART','ci_hi'))}) and in all "
              f"{int(dep('within_clustered','French|ANN-BART','n_regimes'))} French regimes "
              f"({f2(dep('within_clustered','French|ANN-BART','mean_diff'))}, "
              f"{ci_txt(dep('within_clustered','French|ANN-BART','ci_lo'), dep('within_clustered','French|ANN-BART','ci_hi'))}). BART is statistically indistinguishable from the ridge Scheffé model and the GP "
              f"(Holm-adjusted p = {su('within_bart_vs','Scheffe-SC-Ridge','p_holm'):.2f} and {su('within_bart_vs','GP','p_holm'):.2f}) and "
              f"better than the random forest and the linear and quadratic Scheffé models. BART's advantage is its uncertainty quantification: its "
              f"90% intervals cover {w('BART','cov90')*100:.1f}% of outcomes, against {w('GP','cov90')*100:.1f}% for the GP."),
        ("table", table_within),
        ("p", f"Fig. ⟨fig_critical_difference⟩ summarises the ranking. By the conservative Nemenyi criterion (critical difference "
              f"{su('within_friedman','cd'):.2f} ranks), the neural network is significantly better than the Gaussian process, SVR, the random "
              "forest and the linear and quadratic Scheffé models, but not distinguishable from BART or the ridge Scheffé model; the paired "
              "task-level tests above, which use the size of the differences and not only their ranks, do separate the network from BART."),
        ("fig", ("fig_critical_difference.png",
                 "Critical-difference diagram for the 24 UCI within-regime tasks (Friedman mean ranks; 1 = best). Models joined by a "
                 "horizontal bar do not differ significantly by the Nemenyi test at the 5% level.")),
        ("fig", ("fig2_within_regime_q2.png",
                 "Within-regime interpolation accuracy (out-of-fold Q²) by model and indicator for (a) the UCI data and (b) the French "
                 "laboratory. Win rates are the hardest indicators in both data sets.")),
    ]
    if "fr_within_q2" in N:
        Fq = N["fr_within_q2"]
        items.append(("p", "The French laboratory confirms that interpolation is easy when the construction is smooth. Because portfolio mixing makes "
                           "returns almost exactly linear in the weights, the Gaussian process, the ridge Scheffé model and the network reach Q² of "
                           f"{f2(min(Fq.loc[x, ['AnnRet','ExcRet','SysRisk','Sharpe']].min() for x in ['GP','Scheffe-SC-Ridge','ANN']))} or more "
                           "for return, beta and Sharpe indicators (Fig. ⟨fig2_within_regime_q2⟩b), whereas BART's piecewise-constant trees reach "
                           f"{f2(Fq.loc['BART',['AnnRet','ExcRet','SysRisk','TotRisk','Sharpe']].min())}–"
                           f"{f2(Fq.loc['BART',['AnnRet','ExcRet','SysRisk','TotRisk','Sharpe']].max())} (Friedman mean rank over 84 tasks: GP "
                           f"{sf('fr_within_friedman','avg_rank','GP'):.2f}, BART {sf('fr_within_friedman','avg_rank','BART'):.2f}; p < 0.001). "
                           "High within-regime accuracy is therefore largely a property of the design, not evidence that a surface is useful "
                           "for the next regime."))
    U = N["uci_tr_forward"]
    F = N["fr_tr_fwd"]
    items += [
        ("h2", "6.3 Cross-regime transfer (RQ2)"),
        ("p", "Fig. ⟨fig3_uci_rank_persistence⟩ shows the raw material of the transfer problem: the rank correlation, across the 63 UCI weightings, between the outcomes "
              "of two periods. For annual return the correlation is negative between P1 and P2 (−0.16) and between P2 and P3 (−0.46) and clearly positive "
              "mainly between P1 and P3 and between P3 and P4; total risk is positively correlated between neighbouring periods, most weakly "
              "between P3 and P4, which spans the 2008 crisis. Fig. ⟨fig4_accuracy_ladder⟩ and Table ⟨table_transfer⟩ quantify transfer. In the UCI data the mean forward rank correlation of BART predictions is "
              f"{f2(U.loc['BART','AnnRet'])} for annual return and {f2(U.loc['BART','ExcRet'])} for excess return, against "
              f"{f2(U.loc['BART','TotRisk'])} for total risk and {f2(U.loc['BART','SysRisk'])} for systematic risk; every model is within a few "
              "hundredths of persistence, the no-model benchmark. Pooling all past periods (expanding windows; two decisions) raises the return "
              "correlations but makes systematic risk negative, so the UCI evidence alone is mixed."),
        ("p", "The French laboratory, with eleven transitions, is decisive. The rankings of weightings by total risk and systematic risk persist "
              f"in every transition (mean ρ = {f2(fr['TotRisk']['mean_rho'])} and {f2(fr['SysRisk']['mean_rho'])}; 11 of 11 positive; Wilcoxon "
              f"p {pval(fr['TotRisk']['wilcoxon_p'])}), whereas the rankings by annual return (ρ = {f2(fr['AnnRet']['mean_rho'])}, p = "
              f"{fr['AnnRet']['wilcoxon_p']:.2f}), alpha ({f2(fr['ExcRet']['mean_rho'])}), Sharpe ratio ({f2(fr['Sharpe']['mean_rho'])}) and win "
              f"rates ({f2(fr['AbsWin']['mean_rho'])} and {f2(fr['RelWin']['mean_rho'])}) are indistinguishable from zero and change sign from "
              "regime to regime (Fig. ⟨fig5_fr_rank_persistence⟩). Consecutive transitions share a regime, so we also resample blocks of "
              "three transitions (circular block bootstrap): the 95% confidence interval of the mean rank correlation is "
              f"{ci_txt(dep('persistence','TotRisk','ci_lo'), dep('persistence','TotRisk','ci_hi'))} for total risk and "
              f"{ci_txt(dep('persistence','SysRisk','ci_lo'), dep('persistence','SysRisk','ci_hi'))} for beta, but "
              f"{ci_txt(dep('persistence','AnnRet','ci_lo'), dep('persistence','AnnRet','ci_hi'))} for annual return and "
              f"{ci_txt(dep('persistence','Sharpe','ci_lo'), dep('persistence','Sharpe','ci_hi'))} for the Sharpe ratio. "
              f"No model transfers better than persistence in any economically meaningful sense. Averaged over the return-type (or "
              f"risk-type) indicators of each transition, the difference between a surrogate's rank correlation and that of persistence "
              f"lies between {f3(eq_summary()[0])} and {f3(eq_summary()[1])} for every model, and every 90% block-bootstrap confidence "
              f"interval lies within ±{f2(eq_summary()[2])}, inside the equivalence margin of ±{f2(N['rev']['dependence']['delta'])} "
              "(two one-sided tests). A few of these tiny differences are distinguishable from zero; none is large enough to matter. "
              f"The level-free shape R² is about "
              f"{f2(N['fr_shape_fwd'].loc['BART','AnnRet'])} for returns: once de-meaned, last regime's return surface describes the next "
              "regime about three times worse than a flat surface. H2 is supported."),
        ("table", table_transfer),
        ("p", sens_text()),
        ("table", table_equiv_sens),
        ("fig", ("fig3_uci_rank_persistence.png",
                 "Rank correlation (Spearman ρ over the 63 weightings) between the outcomes of two UCI periods, by indicator. No model is "
                 "involved; the figure shows how much of the ranking of weightings survives from one period to another.")),
        ("fig", ("fig4_accuracy_ladder.png",
                 "From fit to transfer. Spearman correlation between BART predictions and outcomes when predicting the training data "
                 "(in-sample), held-out weightings of the same regime (cross-validation) and all weightings of the next regime (transfer); "
                 "diamonds show persistence, which uses no model.")),
        ("fig", ("fig5_fr_rank_persistence.png",
                 "French laboratory: rank persistence of the 63 weightings between consecutive five-year regimes. Risk rankings persist "
                 "in every transition; return and Sharpe rankings do not.")),
        ("p", "Fig. ⟨fig_transfer_scatter⟩ shows the same result for individual weightings. When BART is fitted in one regime and its "
              "predictions are compared with the next regime, the points for total risk lie close to the diagonal, whereas the points for "
              "annual return and the Sharpe ratio fill the square: a weighting that the surrogate places at the top for return is as likely "
              "to end in the bottom half of the next regime as in the top half."),
        ("fig", ("fig_transfer_scatter.png",
                 "French laboratory: percentile of each weighting predicted by BART fitted in regime τ against its realised percentile in "
                 "regime τ + 1, pooled over the 11 forward transitions (693 points per panel). The dashed line is perfect transfer; ρ is the "
                 "mean Spearman correlation per transition.")),
    ]
    items += [
        ("h2", "6.4 Calibration of predictive intervals (RQ3)"),
        ("p", "Within a regime, interval calibration depends on how well the model's prior matches the surface (Fig. ⟨fig6_interval_coverage⟩). On the UCI data "
              f"BART's 90% intervals cover {w('BART','cov90')*100:.0f}% of held-out outcomes and the linear Scheffé intervals "
              f"{w('Scheffe-L','cov90')*100:.0f}%, while the GP is overconfident ({w('GP','cov90')*100:.0f}%). On the almost linear French "
              "surfaces the GP and Scheffé intervals are conservative, whereas BART's step-function approximation under-covers return and beta "
              f"({N['fr_within_cov'].loc['BART',['AnnRet','ExcRet','SysRisk']].min()*100:.0f}–"
              f"{N['fr_within_cov'].loc['BART',['AnnRet','ExcRet','SysRisk']].max()*100:.0f}%). Across regimes every model fails: in the UCI "
              f"data the 90% intervals of BART cover between {N['uci_cov_fwd'].loc['BART'].min()*100:.0f}% and "
              f"{N['uci_cov_fwd'].loc['BART'].max()*100:.0f}% of next-period outcomes, and in the French laboratory BART and the GP cover "
              f"{max(N['fr_cov_fwd'].loc[m_,['AnnRet','ExcRet','SysRisk','TotRisk','Sharpe']].max() for m_ in ['BART','GP'])*100:.1f}% or less "
              "for returns, risk and the Sharpe ratio. Posterior uncertainty learned within a regime describes estimation noise around a fixed "
              "surface; it contains no information about how the surface itself will move. H3 is supported for the across-regime part; within "
              "regimes, calibration is model- and data-dependent."),
        ("fig", ("fig6_interval_coverage.png",
                 "Empirical coverage of nominal 90% predictive intervals within a regime (cross-validation) and in the next regime, "
                 "averaged over indicators.")),
        ("p", f"The interval score, which rewards narrow intervals and penalises misses (Table ⟨table_iscore⟩), gives the same verdict. "
              f"Within a regime every surrogate improves on the null model (French laboratory: GP {f2(N['rev_iscore'].loc['GP', ('French', 'within')])} "
              f"and BART {f2(N['rev_iscore'].loc['BART', ('French', 'within')])} against "
              f"{f2(N['rev_iscore'].loc['Mean', ('French', 'within')])}). In the next regime every surrogate is worse than the null model "
              f"(French: {f2(min(N['rev_iscore'].loc[x, ('French', 'next')] for x in ['Scheffe-L', 'Scheffe-Q', 'GP', 'BART']))}–"
              f"{f2(max(N['rev_iscore'].loc[x, ('French', 'next')] for x in ['Scheffe-L', 'Scheffe-Q', 'GP', 'BART']))} against "
              f"{f2(N['rev_iscore'].loc['Mean', ('French', 'next')])}; UCI: "
              f"{f2(min(N['rev_iscore'].loc[x, ('UCI', 'next')] for x in ['Scheffe-L', 'Scheffe-Q', 'GP', 'BART']))}–"
              f"{f2(max(N['rev_iscore'].loc[x, ('UCI', 'next')] for x in ['Scheffe-L', 'Scheffe-Q', 'GP', 'BART']))} against "
              f"{f2(N['rev_iscore'].loc['Mean', ('UCI', 'next')])}), because their intervals are narrow around a surface that has moved."),
        ("table", table_iscore),
        ("h2", "6.5 Decisions (RQ4)"),
        ("p", "Table ⟨table_decisions⟩ and Fig. ⟨fig7_fr_decisions⟩ evaluate the decisions the surrogates support. In the UCI data the equal-weight centroid lands, on average, at "
              f"the {ordn(N['uci_dec'].loc['EW','AnnRet']*100)} percentile of next-period annual return and the "
              f"{ordn(N['uci_dec'].loc['EW','RetRisk']*100)} of return per unit of risk, above every model-guided choice "
              f"({ordn(N['uci_dec'].loc[['ANN','BART','GP','Persistence','Scheffe-SC-Ridge'],'AnnRet'].min()*100)}–"
              f"{ordn(N['uci_dec'].loc[['ANN','BART','GP','Persistence','Scheffe-SC-Ridge'],'AnnRet'].max()*100)}). In the French laboratory "
              f"return-seeking choices beat equal weights in {dec['AnnRet']['BART']['n_beat']} of 11 transitions for annual return "
              f"(p = {dec['AnnRet']['BART']['p']:.2f}), {dec['RetRisk']['BART']['n_beat']} for return per unit of risk and "
              f"{dec['RelWin']['BART']['n_beat']} for the relative win rate, whereas risk-minimising choices beat equal weights in "
              f"{dec['TotRisk']['BART']['n_beat']} of 11 (total risk, p {pval(dec['TotRisk']['BART']['p'])}) and "
              f"{dec['SysRisk']['BART']['n_beat']} of 11 transitions (beta, p {pval(dec['SysRisk']['BART']['p'])}), landing at the "
              f"{ordn(N['fr_dec'].loc['BART','TotRisk']*100)} and {ordn(N['fr_dec'].loc['BART','SysRisk']*100)} percentiles. "
              "Block-bootstrap 95% confidence intervals of BART's mean gain over equal weights exclude zero for total risk "
              f"{ci_txt(dep('decision_gain','TotRisk','ci_lo'), dep('decision_gain','TotRisk','ci_hi'), f3)} and beta "
              f"{ci_txt(dep('decision_gain','SysRisk','ci_lo'), dep('decision_gain','SysRisk','ci_hi'), f3)} and include zero for every "
              "return objective. Because portfolio "
              "mixing makes the return surface nearly linear, every model selects the same corner (usually the pure momentum portfolio, "
              "occasionally pure value, cash-flow-to-price or low beta), so in the French data the surrogate adds nothing beyond picking the best single "
              "concept of the previous regime."),
        ("table", table_decisions),
        ("fig", ("fig7_fr_decisions.png",
                 "French laboratory: realised next-regime percentile of the weighting chosen by each rule for six objectives "
                 "(dots: 11 transitions; bars: means). Risk objectives are met reliably; return objectives are not.")),
        ("p", f"Standardised regret (Table ⟨table_regret⟩) separates the two kinds of objective. For return objectives, surrogate-guided "
              f"choices fall {f2(min(N['rev_regret'].loc[x, o] for x in ['BART','GP','ANN','Persistence'] for o in ['AnnRet','ExcRet','RelWin','RetRisk']))}–"
              f"{f2(max(N['rev_regret'].loc[x, o] for x in ['BART','GP','ANN','Persistence'] for o in ['AnnRet','ExcRet','RelWin','RetRisk']))} "
              "cross-sectional standard deviations short of the ex-post best weighting, no closer than equal weights "
              f"({f2(N['rev_regret'].loc['EW', ['AnnRet','ExcRet','RelWin','RetRisk']].min())}–"
              f"{f2(N['rev_regret'].loc['EW', ['AnnRet','ExcRet','RelWin','RetRisk']].max())}); for risk objectives they fall only "
              f"{f2(N['rev_regret'].loc['BART', 'SysRisk'])}–{f2(N['rev_regret'].loc['BART', 'TotRisk'])} standard deviations short, "
              f"against {f2(N['rev_regret'].loc['EW', 'TotRisk'])}–{f2(N['rev_regret'].loc['EW', 'SysRisk'])} for equal weights."),
        ("table", table_regret),
        ("p", "A natural objection is that, with a nearly linear return surface, the return-seeking rules test five-year factor momentum "
              f"rather than a weight surface: {N['rev']['capdec']['share_vertex_return_choices_all']*100:.0f}% of the return-seeking "
              "choices in the French laboratory are single-concept corners. Restricting every rule to the 57 diversified design points "
              "(largest weight at most 0.5) does not change the conclusion. BART's capped choices beat equal weights in "
              f"{N['rev']['capdec']['wins']['cap50|BART|AnnRet']} of 11 transitions for annual return and "
              f"{N['rev']['capdec']['wins']['cap50|BART|RetRisk']} for return per unit of risk, and the surrogates select the same "
              f"weighting as the raw back-test in {min(N['rev']['capdec']['agree_with_persistence_cap50'].values())*100:.0f}–"
              f"{max(N['rev']['capdec']['agree_with_persistence_cap50'].values())*100:.0f}% of transition–objective pairs, whereas "
              "capped risk-minimising choices beat equal weights in "
              f"{N['rev']['capdec']['wins']['cap50|BART|TotRisk']} and {N['rev']['capdec']['wins']['cap50|BART|SysRisk']} of 11 "
              "transitions (total risk and beta). Section 6.6 repeats the walk-forward test under the same cap."),
    ]
    if "fr_roll" in N:
        items += walk_items()
    return items


def walk_facts():
    from wss_data_bridge import FACTORS
    W = pd.read_csv(N["tab"].parent / "fr_rolling_weights.csv")
    R = pd.read_csv(N["tab"].parent / "fr_rolling_returns.csv", index_col=0)
    sh = W[W.strategy == "BART-Sharpe"].set_index("date")[FACTORS].idxmax(axis=1)
    mr = W[W.strategy == "BART-MinRisk"].set_index("date")[FACTORS].idxmax(axis=1)
    ex = R.sub(R["RF"], axis=0)
    vol = ex.rolling(60).std()
    shp = ex.rolling(60).mean() / vol
    vr = (vol["BART-MinRisk"] / vol["EW"]).dropna()
    sd = (shp["BART-MinRisk"] - shp["EW"]).dropna()
    return dict(n=len(sh), sh_changes=int((sh != sh.shift()).sum() - 1), sh_ret=int((sh == "RET").sum()),
                mr_sr=int((mr == "SR").sum()), mr_lowvol=float((vr < 1).mean()), mr_highsh=float((sd > 0).mean()))


def walk_items():
    d = N["fr_roll"]
    wf = walk_facts()
    return [
        ("p", f"The walk-forward test (Table ⟨table_walkforward⟩, Fig. ⟨fig8_walkforward_wealth⟩) turns these findings into investment outcomes over {sf('fr_rolling_period')[2]} months. "
              f"Equal weights earn a Sharpe ratio of {f2(d.loc['EW','sharpe'])}. The return-seeking rules do not improve on this: BART max-Sharpe "
              f"{f2(d.loc['BART-Sharpe','sharpe'])} (ΔSharpe {f2(d.loc['BART-Sharpe','sharpe_diff_vs_EW'])}, p = {d.loc['BART-Sharpe','p_vs_EW']:.2f}), "
              f"GP {f2(d.loc['GP-Sharpe','sharpe'])}, Scheffé-Q {f2(d.loc['Scheffe-Q-Sharpe','sharpe'])}, the best design point "
              f"{f2(d.loc['BestDesign-Sharpe','sharpe'])} and long-only mean–variance {f2(d.loc['MV-MaxSharpe','sharpe'])}, with annual one-way "
              f"turnover of {N['rev_costs'].loc['BART-Sharpe','oneway_turnover_pa']*100:.0f}% for BART max-Sharpe against "
              f"{N['rev_costs'].loc['EW','oneway_turnover_pa']*100:.0f}% for equal weights, whose turnover comes only from the monthly "
              "reset of drifted weights. The risk-reducing rules "
              f"deliver what they target: BART min-risk lowers volatility to {d.loc['BART-MinRisk','vol_ratio_vs_EW']:.2f} times that of equal "
              f"weights (p {pval(d.loc['BART-MinRisk','p_vol_vs_EW'])}) with a Sharpe ratio of {f2(d.loc['BART-MinRisk','sharpe'])} "
              f"(ΔSharpe {f2(d.loc['BART-MinRisk','sharpe_diff_vs_EW'])}, p = {d.loc['BART-MinRisk','p_vs_EW']:.2f}), comparable to the classical "
              f"minimum-variance portfolio (volatility ratio {d.loc['MV-MinVar','vol_ratio_vs_EW']:.2f}), whose Sharpe ratio "
              f"({f2(d.loc['MV-MinVar','sharpe'])}) is significantly below that of equal weights (p = {d.loc['MV-MinVar','p_vs_EW']:.3f}), "
              f"and with the smallest maximum drawdown of all selection rules ({d.loc['BART-MinRisk','max_drawdown']*100:.0f}% versus "
              f"{d.loc['EW','max_drawdown']*100:.0f}% for equal weights). No rule achieves a significantly higher Sharpe ratio than equal weights. "
              f"Compared directly, BART min-risk earns a higher Sharpe ratio than minimum variance (difference "
              f"{f2(rb('BART-MinRisk', 'MV-MinVar', 12)['sharpe_diff'])}, p = {rb('BART-MinRisk', 'MV-MinVar', 12)['p']:.3f}; a single, "
              "unadjusted comparison). None of these conclusions depends on the bootstrap block length (6, 12 or 24 months; replication "
              "package), and the significant risk-decision results survive Holm adjustment over the six objectives (adjusted p = "
              f"{sf('robust', 'decision_holm_BART', 'TotRisk'):.3f} and {sf('robust', 'decision_holm_BART', 'SysRisk'):.3f}). H4 is supported."),
        ("table", table_walkforward),
        ("fig", ("fig8_walkforward_wealth.png",
                 "Walk-forward wealth (log scale) of weight-selection rules re-estimated every July on the previous 60 months: (a) "
                 "return-seeking rules, (b) risk-reducing rules, each against equal weights.")),
        ("p", f"Table ⟨table_walkforward⟩ is gross of costs. Table ⟨table_costs⟩ charges proportional costs on the traded value at the "
              "level of the six concept portfolios. Because equal weights trade least, costs only widen their lead: at 50 basis points "
              f"per side, equal weights earn {f2(N['rev_costs'].loc['EW','sharpe_50bp'])}, BART max-Sharpe "
              f"{f2(N['rev_costs'].loc['BART-Sharpe','sharpe_50bp'])} and BART min-risk {f2(N['rev_costs'].loc['BART-MinRisk','sharpe_50bp'])}, "
              f"and minimum variance remains significantly below equal weights (p {pval(N['rev_costs'].loc['MV-MinVar','p_50bp'])}). "
              "These costs exclude trading inside the concept portfolios, which the Data Library rebalances by its own rules; "
              "momentum-heavy choices would bear the most of it, so the figures favour the return-seeking rules if anything."),
        ("table", table_costs),
        ("p", f"Fig. ⟨fig_walkforward_weights⟩ shows what the two BART rules hold. The max-Sharpe rule chases the concept that did best "
              f"recently: its largest weight moves to a different concept {wf['sh_changes']} times in {wf['n'] - 1} rebalances, and each of "
              f"the six concepts is the largest holding at some point (momentum in {wf['sh_ret']} years). The min-risk rule is stable: low "
              f"beta is its largest holding in {wf['mr_sr']} of {wf['n']} years, combined mainly with large size, cash-flow-to-price and "
              f"profitability. Fig. ⟨fig_walkforward_risk⟩ shows that the volatility reduction is persistent while the Sharpe ratio gain "
              f"is not: BART min-risk has a lower 60-month volatility than equal weights in {wf['mr_lowvol']*100:.0f}% of rolling windows, "
              f"but a higher 60-month Sharpe ratio in only {wf['mr_highsh']*100:.0f}%."),
        ("fig", ("fig_walkforward_weights.png",
                 "Concept weights chosen every July by (a) the BART max-Sharpe rule and (b) the BART min-risk rule in the walk-forward "
                 "test (darker = larger weight).")),
        ("fig", ("fig_walkforward_risk.png",
                 "Walk-forward test, rolling 60-month windows: (a) volatility relative to equal weights (below 1 = less risky), (b) "
                 "Sharpe ratio minus that of equal weights (above 0 = better).")),
    ] + robustness_items()


def robustness_items():
    items = [("h2", "6.6 Robustness checks")]
    if "rev_capped_walkforward" in N:
        T = N["rev_capped_walkforward"].set_index("strategy")
        items += [
            ("p", "*Diversification-constrained weights.* Table ⟨table_capped⟩ repeats the walk-forward test with every concept weight "
                  f"capped at 0.5. The cap lowers the average largest weight of BART max-Sharpe to {T.loc['BART-Sharpe','avg_max_weight']:.2f}, "
                  f"but its Sharpe ratio ({f2(T.loc['BART-Sharpe','sharpe'])}) is still not above that of equal weights "
                  f"({f2(T.loc['EW','sharpe'])}; ΔSharpe {f3(T.loc['BART-Sharpe','dsharpe'])}, p {pval(T.loc['BART-Sharpe','p'])}), and "
                  f"BART min-risk still lowers volatility (ratio {T.loc['BART-MinRisk','vol_ratio']:.2f}) without a significant Sharpe gain "
                  f"(ΔSharpe {f3(T.loc['BART-MinRisk','dsharpe'])}, p {pval(T.loc['BART-MinRisk','p'])}). The null result for return is "
                  "therefore not an artefact of corner solutions."),
            ("table", table_capped),
        ]
    if "rev_gbdt_within" in N:
        Wq = N["rev_gbdt_within"].set_index(["data", "model"])
        Tr = N["rev_gbdt_transfer"].set_index(["data", "model"])
        items += [
            ("p", "*Gradient-boosted trees.* Table ⟨table_gbdt⟩ adds LightGBM, the most widely used learner for tabular data, with "
                  f"nested tuning. Within a regime it reaches a mean Q² of {f2(Wq.loc[('UCI','GBDT'),'mean_q2'])} on the UCI data and "
                  f"{f2(Wq.loc[('French','GBDT'),'mean_q2'])} in the French laboratory, below the neural network "
                  f"({f2(Wq.loc[('UCI','ANN'),'mean_q2'])} and {f2(Wq.loc[('French','ANN'),'mean_q2'])}). Across regimes it behaves like the "
                  f"other learners: its forward rank correlation is {f2(Tr.loc[('French','GBDT'),'AnnRet'])} for annual return and "
                  f"{f2(Tr.loc[('French','GBDT'),'TotRisk'])} for total risk in the French laboratory, against "
                  f"{f2(Tr.loc[('French','Persistence'),'AnnRet'])} and {f2(Tr.loc[('French','Persistence'),'TotRisk'])} for persistence."),
            ("table", table_gbdt),
        ]
    items.append(("p", "*Other checks.* The rank-persistence asymmetry holds for 36-, 60- and 120-month regimes and for value- and "
                       "equal-weighted concept portfolios (Appendix A, Table ⟨table_windows⟩), the walk-forward inference does not depend "
                       "on the bootstrap block length (6, 12 or 24 months), and BART's results are insensitive to the number of trees "
                       "(Appendix A)."))
    return items


# ============================================================== discussion & conclusion
def discussion_items():
    fr = sf("fr_rank_persistence")
    items = [
        ("h2", "7.1 Why risk transfers and returns do not"),
        ("p", "The asymmetry is what portfolio theory predicts once the surrogate is seen for what it is: an estimate of regime-specific "
              "moments of returns. Risk surfaces are governed by persistent characteristics of the selected stocks (their betas, sizes and "
              "volatilities) and by volatility clustering, so a weighting that tilts toward large, low-beta stocks is low-risk in almost every "
              "regime. Return surfaces are governed by factor premia whose realised values over five years are dominated by noise and by "
              "regime-specific episodes (Ang & Timmermann, 2012; McLean & Pontiff, 2016). In our laboratory, for example, the momentum concept "
              "was the best single concept in 1978–1983 (31.8% p.a.) and the worst in 2008–2013 (0.7% p.a.), while value led in 1983–1988 "
              "(20.2% p.a.) when momentum earned 9.4%. With 20 quarterly observations per regime, the "
              "standard error of a mean return is large relative to the cross-sectional dispersion of mean returns across weightings, whereas the "
              "standard error of a variance or beta is small (Merton, 1980). Fig. ⟨fig9_scheffe_effects⟩ makes this visible: the Scheffé blending effects of the "
              "concepts on annual return change sign between periods (B/P, S/P and prior return), whereas their effects on total risk mostly "
              "keep their sign (large market value is risk-reducing in all four periods). Liu and Yeh (2017) reached a similar conclusion "
              "from a sensitivity analysis of their neural networks: only the weight on ROE raised annual return in all four periods, "
              "whereas the weight on B/P lowered total and systematic risk in all four."),
        ("p", "Viewed from the factor-timing literature, the return-seeking rules in the French laboratory amount to holding the concept that "
              "performed best over the previous five years. Factor momentum is well documented at horizons of one month to one year "
              "(Gupta & Kelly, 2019; Ehsani & Linnainmaa, 2022); our results indicate that it does not extend to a five-year ranking of "
              "concepts, which is the horizon implied by five-year mixture-design back-tests. Conditional timing models that use valuation spreads, "
              "portfolio characteristics or economic state variables (Haddad et al., 2020; Kagkadis et al., 2024; Lehnherr et al., 2025; "
              "Cotturo et al., 2026) exploit information that an unconditional weight surface does not contain, so our results bound only "
              "what a static surface can carry from one regime to the next. Even for conditional models, statistical predictability need "
              "not translate into portfolio gains: Krogh (2026) finds that state-dependent interaction terms improve out-of-sample "
              "forecasts of factor returns yet fail to beat a linear benchmark in a simulated real-time trading environment."),
        ("fig", ("fig9_scheffe_effects.png",
                 "UCI: Scheffé linear blending effects (coefficient minus the mean coefficient) of each concept on annual return and total "
                 "risk, estimated separately in each period. Return effects change sign across periods; risk effects are more stable.")),
        ("h2", "7.2 Theoretical and methodological implications"),
        ("p", "The results separate two questions that have been conflated in this literature. Interpolation accuracy, the question answered "
              "by in-sample or within-regime metrics, is high because the mixture design produces a smooth, low-noise surface; it says little "
              "about decision value. Transfer, the decision-relevant question, is governed by the stability of the underlying premia, and on "
              "that question no amount of model flexibility helps: in both data sets the raw back-test (persistence) is as good a predictor of "
              "the next regime as the best surrogate. The finding mirrors, at the level of factor weights, the 1/N result of DeMiguel et al. "
              "(2009) and the robustness of risk-based construction (Jagannathan & Ma, 2003). It also sharpens the interpretation of "
              "Yeh and Liu (2020): an out-of-sample R² computed on one later period can be high because of a few persistent risk-driven "
              "contrasts, while the ranking of weightings by return, which drives optimisation, is not stable. Methodologically, the study "
              "shows that Bayesian predictive intervals should not be read as decision-relevant uncertainty under regime change: their "
              "near-nominal coverage within a regime coexists with near-zero coverage across regimes."),
        ("h2", "7.3 Practical implications"),
        ("bullets", [
            "Use learned factor-weight surfaces for **risk control**: targeting low total risk or low beta with a surrogate reliably "
            "delivers lower realised risk, comparable to a minimum-variance construction.",
            "Do **not** use them to maximise expected return or alpha; equal weighting is at least as good out of sample, gross and "
            "net of costs, and trades far less.",
            "Report **transfer** metrics (next-regime rank correlation against persistence) rather than in-sample or within-regime "
            "accuracy when proposing a stock-selection decision support system.",
            "Treat within-regime posterior intervals as lower bounds on uncertainty; between-regime variation must be modelled "
            "explicitly (Section 9).",
        ]),
        ("h2", "7.4 On the choice of learner"),
        ("p", "BART is not the most accurate interpolator on these data; a tuned neural network is, and a regularised special-cubic Scheffé "
              "polynomial, which has 41 interpretable coefficients, is statistically indistinguishable from BART. BART's distinctive value on the UCI data is "
              "its well-calibrated within-regime uncertainty, but on the smooth, almost linear French surfaces a Gaussian process or a "
              "Scheffé polynomial is both more accurate and better calibrated. For transfer and decisions the learner does not matter, because the limiting "
              "factor is the non-stationarity of the target rather than the approximation error of the model."),
    ]
    return items


def conclusion():
    fr = sf("fr_rank_persistence")
    return [
        "This paper re-examined the proposal to learn, by mixture design and machine learning, how the weights of stock-picking concepts "
        "map to portfolio performance. Under leakage-free evaluation the surrogates interpolate well within a back-test window, the "
        "neural network more accurately than BART, but this accuracy does not carry over to the decision the surrogates are built for. "
        f"Across consecutive regimes the ranking of weightings by risk persists (French ρ ≈ {f2(fr['TotRisk']['mean_rho'])}) whereas the "
        "ranking by return, alpha, win rate or Sharpe ratio does not, no surrogate transfers better than the raw back-test, and posterior "
        "intervals lose their coverage. Consequently, surrogate-guided weights reduce risk relative to equal weights but do not improve "
        "risk-adjusted returns.",
        "The broader lesson is that high predictive accuracy within a designed experiment is not evidence of decision value when the "
        "data-generating process changes between the experiment and the decision. Evaluations of stock-selection decision support "
        "systems should therefore be judged on cross-regime transfer and on decisions against simple benchmarks such as 1/N.",
    ]


# ============================================================== appendix
def appendix_items():
    items = []
    if "rhat" in N:
        R = N["rhat"]
        Tm = N["trees"].pivot_table(index=["period", "response"], columns="m", values="q2")
        items.append(("p", "*Correctness.* With the likelihood removed from the acceptance ratios (a test hook), the sampler must explore the "
                           "tree prior. On 40 points with three continuous predictors and 20 trees, the MCMC frequencies of trees with 1, 2, 3 "
                           "and 4 leaves (0.049, 0.561, 0.285, 0.084) match a forward simulation from the prior (0.051, 0.560, 0.279, 0.085). "
                           "On the Friedman #1 benchmark (n = 100, σ = 1) the sampler recovers the true function with RMSE 1.80, versus 3.22 "
                           "for a random forest and 2.79 for linear regression."))
        if "bart_val" in N:
            V, B = N["bart_val"], N["bart_bench"]
            items.append(("p", "*Independent validation.* We compared the sampler with stochtree (Herren et al., 2025), an established C++ "
                               "BART library, run with the same priors (m = 50 trees, α = 0.95, β = 2, k = 2, ν = 3, q = 0.90), the same "
                               "rescaling of y and the same chain length. On identical five-fold splits of all "
                               f"{int(V.loc['All','n_tasks'])} within-regime tasks (24 UCI, 84 French), the two implementations reach a mean "
                               f"out-of-fold Q² of {f3(V.loc['All','q2_ours'])} and {f3(V.loc['All','q2_ref'])} (largest task-level "
                               f"difference {f3(V.loc['All','abs_q2_diff_max'])}), 90% coverage of {V.loc['All','cov_ours']*100:.1f}% and "
                               f"{V.loc['All','cov_ref']*100:.1f}%, a median correlation of {f3(V.loc['All','pred_corr'])} between their "
                               f"predictions and a median interval-width ratio of {f2(V.loc['All','width_ratio'])} (Table ⟨table_bart_validation⟩). "
                               "On two common benchmarks, Friedman #1 (n = 100, ten replicates) and the diabetes data (n = 442, five-fold "
                               f"cross-validation), the RMSE of the estimated regression function is {f2(B.loc['Friedman #1', ('rmse_f','ours')])} "
                               f"versus {f2(B.loc['Friedman #1', ('rmse_f','stochtree')])} and {B.loc['Diabetes', ('rmse_f','ours')]:.1f} versus "
                               f"{B.loc['Diabetes', ('rmse_f','stochtree')]:.1f}. The NumPy sampler therefore reproduces an established "
                               "implementation, and the BART results in this paper do not depend on implementation details."))
            items.append(("table", table_bart_validation))
        if "rhat_all" in N:
            Ra = N["rhat_all"]
            U, Fr = Ra[Ra.data == "UCI"], Ra[Ra.data == "French"]
            Vt = pd.read_csv(N["tab"] / "bart_validation_tasks.csv")
            Vf = Vt[Vt.data == "French"].groupby("response")[["cov_ours", "cov_ref"]].mean()
            slow = Fr.groupby("response")["share_f_rhat_lt_1.1"].mean()
            slow_r = [r for r in ("AnnRet", "ExcRet", "SysRisk", "TotRisk", "Sharpe") if r in slow.index]
            items.append(("p", f"*Convergence.* For every one of the {len(Ra)} within-regime tasks we ran four independent chains of 1,000 "
                               "retained draws on the full data and computed split-R̂ (Gelman & Rubin, 1992) for the posterior of f(**w**) "
                               f"at the 63 design points and for σ. The UCI tasks mix well: on average {U['share_f_rhat_lt_1.1'].mean()*100:.0f}% "
                               f"of the points have R̂ below 1.1, the median R̂ is at most {U.rhat_f_median.max():.3f} and R̂ for σ is at most "
                               f"{U.rhat_sigma.max():.2f}. The French tasks mix more slowly: on average "
                               f"{Fr['share_f_rhat_lt_1.1'].mean()*100:.0f}% of the points have R̂ below 1.1 (median R̂ up to "
                               f"{Fr.rhat_f_median.max():.2f}; largest single value {Fr.rhat_f_max.max():.2f}). The slow mixing is confined to "
                               "the continuous indicators of the French laboratory (return, alpha, beta, total risk and Sharpe ratio; "
                               f"{min(slow[r] for r in slow_r)*100:.0f}–{max(slow[r] for r in slow_r)*100:.0f}% of points below 1.1), which are "
                               "almost noise-free functions of the weights because the portfolios are linear mixtures of six return series; "
                               "BART is known to mix slowly when the residual variance is small. The win rates, which are noisier, mix "
                               "as well as the UCI tasks. Three facts limit the consequences. Posterior means are stable: they agree with "
                               "stochtree (median correlation above 0.98 for every indicator) and give the same Q². The under-coverage of "
                               "BART's 90% intervals on these indicators is reproduced by stochtree (for example "
                               f"{Vf.loc['SysRisk','cov_ours']*100:.0f}% versus {Vf.loc['SysRisk','cov_ref']*100:.0f}% for beta), so it is a "
                               "property of the model rather than of our sampler. And the cross-regime conclusions do not depend on BART: "
                               "persistence, which uses no model, is the binding benchmark. Diagnostics are computed for the full-data fit "
                               "of each task rather than for each of the roughly 13,000 cross-validation fits, which use the same settings "
                               "on subsets of the same data."))
        else:
            items.append(("p", f"*Convergence.* For the twelve tasks of periods P1 and P3, four independent chains of 1,000 retained draws give "
                               f"a median split-R̂ for the posterior of f(**w**) at the 63 design points between {R.rhat_f_median.min():.3f} and "
                               f"{R.rhat_f_median.max():.3f} (largest single value {R.rhat_f_max.max():.2f}; on average "
                               f"{R['share_f_rhat_lt_1.1'].mean()*100:.0f}% of points below 1.1), and R̂ for σ between {R.rhat_sigma.min():.3f} and "
                               f"{R.rhat_sigma.max():.3f} (Gelman & Rubin, 1992)."))
        items.append(("p", f"*Number of trees.* Five-fold Q² averaged over the same twelve tasks is {Tm[20].mean():.3f} with 20 trees, "
                           f"{Tm[50].mean():.3f} with 50 (the configuration used) and {Tm[200].mean():.3f} with 200, so results are not "
                           "sensitive to this choice."))
    if "fr_win" in N:
        Wt = N["fr_win"]
        g = Wt.pivot_table(index=["weighting", "response"], columns="months", values="mean_rho")
        items.append(("p", "*Robustness of rank persistence (Table ⟨table_windows⟩).* With 36-, 60- and 120-month regimes and with value- or "
                           f"equal-weighted concept portfolios, the mean consecutive-regime rank correlation of total risk ranges from "
                           f"{g.xs('TotRisk', level=1).min().min():.2f} to {g.xs('TotRisk', level=1).max().max():.2f} and that of beta from "
                           f"{g.xs('SysRisk', level=1).min().min():.2f} to {g.xs('SysRisk', level=1).max().max():.2f}, whereas the "
                           f"Sharpe ratio ranges from {g.xs('Sharpe', level=1).min().min():.2f} to {g.xs('Sharpe', level=1).max().max():.2f}. "
                           "Annual-return persistence is higher with ten-year regimes (0.32–0.49), but only five transitions are available "
                           "and no test is possible; with three- and five-year regimes it is not significant in any configuration."))
        items.append(("table", table_windows))
    return items


def table_bart_validation(m):
    V, B = N["bart_val"], N["bart_bench"]
    rows = []
    for k, lab in (("UCI", "UCI tasks (24)"), ("French", "French tasks (84)"), ("All", "All within-regime tasks (108)")):
        rows.append([lab, f3(V.loc[k, "q2_ours"]), f3(V.loc[k, "q2_ref"]), f"{V.loc[k, 'cov_ours']*100:.1f}",
                     f"{V.loc[k, 'cov_ref']*100:.1f}", f3(V.loc[k, "pred_corr"]), f2(V.loc[k, "width_ratio"])])
    for k in ("Friedman #1", "Diabetes"):
        rows.append([k, f3(B.loc[k, ("q2", "ours")]), f3(B.loc[k, ("q2", "stochtree")]), f"{B.loc[k, ('cov90', 'ours')]*100:.1f}",
                     f"{B.loc[k, ('cov90', 'stochtree')]*100:.1f}", "—", f2(B.loc[k, ("width", "ours")] / B.loc[k, ("width", "stochtree")])])
    m.table(["Data", "Q² (ours)", "Q² (stochtree)", "Coverage % (ours)", "Coverage % (stochtree)", "Prediction correlation",
             "Width ratio"], rows,
            "Validation of the NumPy BART sampler against stochtree with identical priors: out-of-sample Q², coverage of 90% "
            "predictive intervals, correlation between the two implementations' predictions and ratio of mean interval widths.",
            notes="Within-regime tasks: identical five-fold splits; task means (correlation and width ratio: task medians). "
                  "Friedman #1: n = 100 training and 1,000 test points, σ = 1, ten replicates. Diabetes: n = 442, five-fold "
                  "cross-validation.", font_size=8)


def table_windows(m):
    Wt = N["fr_win"]
    rows = []
    for (wt, r), g in Wt.groupby(["weighting", "response"], sort=False):
        g = g.set_index("months")
        rows.append([wt, RL[r]] + [f2(g.loc[mo, 'mean_rho']) + ("" if np.isnan(g.loc[mo, 'p_wilcoxon']) else
                                                                 f" (p {pval(g.loc[mo, 'p_wilcoxon'])})") for mo in (36, 60, 120)])
    m.table(["Concept portfolios", "Indicator", "36 months", "60 months", "120 months"], rows,
            "Mean consecutive-regime rank correlation of the 63 weightings (Wilcoxon p in parentheses; not computed for fewer than six "
            "transitions).", font_size=8)
