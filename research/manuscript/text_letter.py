"""Finance Research Letters version: a letter of at most 2,500 words of main text (abstract, tables, figures, captions,
references, declarations and the Internet Appendix excluded). Every number is read from results/ through text_results.N.
Citations are author-year (Elsevier Harvard); ⟨IA:key⟩ points to a table or figure of the Internet Appendix."""
from __future__ import annotations

import text_results as TR
from msnumbers import f2, f3, pval

TITLE = ("Do learned factor-weight surfaces survive regime change? Evidence from mixture-designed stock selection")
JEL = ["G11", "G12", "C11", "C45", "C52"]
KEYWORDS = ("Stock selection; Factor weights; Mixture design; Bayesian additive regression trees; Regime change; "
            "Out-of-sample evaluation; Equal-weight portfolio")
HIGHLIGHTS = [
    "Machine-learned factor-weight surfaces fit well within a market regime",
    "Risk rankings of factor-weight mixtures persist from one regime to the next",
    "Return, alpha and Sharpe-ratio rankings do not persist across five-year regimes",
    "No surrogate, BART included, transfers better than the raw back-test",
    "Surrogate-chosen weights lower volatility but do not beat 1/N after costs",
]
assert 3 <= len(HIGHLIGHTS) <= 5 and all(len(h) <= 85 for h in HIGHLIGHTS), [len(h) for h in HIGHLIGHTS]

ML = {"Persistence": "Persistence (no model)", "Scheffe-L": "Scheffé linear", "Scheffe-Q": "Scheffé quadratic",
      "Scheffe-SC-Ridge": "Scheffé special cubic (ridge)", "RF": "Random forest", "SVR": "SVR", "ANN": "Neural network",
      "GP": "Gaussian process", "BART": "BART", "GBDT": "LightGBM (supplementary)"}
IND = {"AnnRet": "Annual return", "ExcRet": "Alpha (excess return)", "Sharpe": "Sharpe ratio", "AbsWin": "Absolute win rate",
       "RelWin": "Relative win rate", "TotRisk": "Total risk", "SysRisk": "Beta (systematic risk)"}


def _n():
    return TR.N


def _roll(s, c):
    return _n()["fr_roll"].loc[s, c]


def _cost(s, c):
    return _n()["rev_costs"].loc[s, c]


def _cap(s, c):
    T = _n()["rev_capped_walkforward"].set_index("strategy")
    return T.loc[s, c]


def _wq(data, model):
    W = _n()["rev_gbdt_within"].set_index(["data", "model"])
    return W.loc[(data, model), "mean_q2"]


# ------------------------------------------------------------------ abstract
def abstract():
    fr = TR.sf("fr_rank_persistence")
    return ("In weighted-scoring stock selection, stocks are ranked by a weighted sum of their scores on several stock-picking "
            "criteria, and mixture-design studies estimate the criterion weights by fitting machine-learning surrogates to the "
            "back-tested performance of systematically designed weight vectors. In this paper, we test whether such learned "
            "weight–performance surfaces remain valid in the next market regime. Using the public UCI mixture-design data "
            "(four US regimes, 1990–2010) and a reproducible laboratory of 63 weightings of six concept portfolios over twelve "
            "five-year US regimes (1963–2023), we compare eight surrogates, including Bayesian additive regression trees and "
            "Gaussian processes, with a no-model persistence baseline. The surrogates interpolate well within a regime (mean "
            f"out-of-fold Q² of {f2(_wq('UCI', 'ANN'))} for the neural network on the UCI data), but across regimes they rank "
            "weightings no better than the raw back-test. Rankings by total and systematic risk persist "
            f"(ρ = {f2(fr['TotRisk']['mean_rho'])} and {f2(fr['SysRisk']['mean_rho'])}); rankings by return, alpha and Sharpe "
            "ratio do not. In a walk-forward test from 1968 to 2026, surrogate-chosen weights lower volatility but do not beat "
            "equal weights, before or after trading costs.")


# ------------------------------------------------------------------ body
def body_items():
    N = _n()
    fr = TR.sf("fr_rank_persistence")
    dec = TR.sf("fr_decision_vs_ew")
    bva = TR.su("within_bart_vs", "ANN")
    wc = TR.dep("within_clustered")
    ctrl = __import__("pandas").read_csv(N["tab"].parent / "uci_controls.csv").groupby(["kind", "model"]).r2.mean()
    perm_max = ctrl.loc["perm_insample"].max()
    perm_cv_max = ctrl.loc["perm_cv"].max()
    eq = TR.eq_summary()
    S = TR.sens("summary")
    P = TR.sens("persistence")
    U = N["uci_tr_forward"]
    cov = N["fr_cov_fwd"]
    isc = N["rev_iscore"]
    reg = N["rev_regret"]
    gw = N["rev_gbdt_transfer"].set_index(["data", "model"])
    Fd = N["fr_dec"]
    capd = N["rev"]["capdec"]
    V = N["bart_val"]
    ret_objs = ["AnnRet", "ExcRet", "RelWin", "RetRisk"]
    reg_ret = [reg.loc["BART", o] for o in ret_objs]
    reg_ew = [reg.loc["EW", o] for o in ret_objs]
    return [
        ("h1", "1. Introduction"),
        ("p", "Quantitative equity managers often rank stocks by a weighted score built from several characteristics, for instance "
              "book-to-market value (Fama & French, 1993), firm size (Banz, 1981), price momentum (Jegadeesh & Titman, 1993), gross "
              "profitability (Novy-Marx, 2013) and low beta (Frazzini & Pedersen, 2014); the highest-scoring stocks form the portfolio. "
              "The weight given to each characteristic is typically fixed by convention, often 1/N, or by managerial judgement. Liu and "
              "Yeh (2017) proposed estimating these weights instead. Admissible weight vectors lie on the probability simplex, so they "
              "can be treated as the proportions of a mixture experiment, and a simplex-centroid design (Scheffé, 1963) supplies 63 "
              "vectors spread over the simplex. Every vector is back-tested, a neural network is trained to map weights to return and "
              "risk indicators, and the trained surface is optimised. Yeh and Liu (2020) carried the approach over to Taiwanese "
              "equities with Scheffé polynomials."),
        ("p", "Such a surface is learned in one market regime but used to choose weights for the next. Liu and Yeh (2017) observed that "
              "its cross-period predictive accuracy was unstable, and higher for risk than for return, but without a baseline or formal "
              "inference. Asset-pricing research gives reasons to expect such an asymmetry. Mean returns are estimated far less precisely "
              "than variances and covariances (Merton, 1980), and errors in the means dominate the losses of optimised portfolios "
              "(Chopra & Ziemba, 1993); the premia of anomaly strategies shrink after publication and shift between market states "
              "(McLean & Pontiff, 2016; Ang & Timmermann, 2012); and estimated weights struggle to improve on the naive 1/N rule "
              "(DeMiguel et al., 2009)."),
        ("p", "This letter asks whether learned factor-weight surfaces stay useful for decisions once interpolation inside a regime "
              "is distinguished from transfer to a later one. Eight surrogates are compared, among them Gaussian-process regression and "
              "the Bayesian tree ensemble BART of Chipman et al. (2010). They are applied to the public UCI data and to a new laboratory, "
              "fully reproducible, that we assemble from published US characteristic portfolios and divide into twelve five-year "
              "regimes. Every surrogate is compared with persistence, "
              "which predicts next-regime performance by current-regime performance without any model, and every decision is compared "
              "with equal weights (1/N). Inference accounts for the overlap between consecutive regime transitions."),
        ("p", "Three findings emerge. First, interpolation within a regime is easy, but in-sample fit is uninformative: flexible models "
              f"fit randomly permuted outcomes with in-sample R² up to {f2(perm_max)}. Second, rankings of weightings by total and "
              f"systematic risk persist across regimes (ρ = {f2(fr['TotRisk']['mean_rho'])}), whereas rankings by return, alpha and "
              "Sharpe ratio do not, and no surrogate transfers better than persistence. Third, surrogate-chosen weights reduce "
              f"volatility by {(1 - _roll('BART-MinRisk', 'vol_ratio_vs_EW')) * 100:.0f}% relative to 1/N but never improve the "
              "Sharpe ratio, gross or net of trading costs."),
        ("p", "The letter complements the factor-timing literature, which predicts factor returns with valuation spreads, portfolio "
              "characteristics or state variables (Haddad et al., 2020; Kagkadis et al., 2024; Lehnherr et al., 2025; Cotturo et al., "
              "2026). Krogh (2026) finds that even where nonlinear, state-dependent predictability is statistically significant, it does "
              "not beat a linear benchmark in simulated real-time trading. We show what an unconditional weight surface, the object that "
              "mixture-design decision support systems deliver, carries from one regime to the next: it is a risk model, not a return "
              "model."),

        ("h1", "2. Data and design"),
        ("p", "*UCI data.* The UCI data set of Yeh (2015), introduced by Liu and Yeh (2017), records 63 simplex-centroid weightings of "
              "six criteria: high book-to-price, high return on equity, high sales-to-price, high prior-quarter return, large market "
              "capitalisation and low beta. For each weighting, the US stocks in the top decile of the weighted score are held and "
              "rebalanced every quarter over four consecutive five-year periods (1990Q4–2010Q3). For each period the data report six "
              "outcomes: annualised return, CAPM alpha, CAPM beta, return volatility, and the shares of quarters with a positive return "
              "and with a return above the market."),
        ("p", "*French laboratory.* We represent each criterion by a published long-only, value-weighted characteristic portfolio "
              "(French, 2026); in every month a weighting earns the weight-averaged return of the six portfolios. "
              "July 1963 to June 2023 is split into twelve non-overlapping 60-month regimes, and the same indicators, plus the Sharpe "
              "ratio, are computed for the 63 weightings from 20 quarterly returns per regime. Portfolio mixing differs from the "
              "stock-level score integration of the UCI data, so agreement between the two data sets is informative."),
        ("p", "*Surrogates and protocols* (Fig. ⟨fig1_study_design⟩). The surrogates are Scheffé linear, quadratic and ridge "
              "special-cubic mixture polynomials, a random forest, support vector regression, a neural network, a Gaussian process and "
              "BART, with hyper-parameters tuned by nested cross-validation; a constant model is the null model and LightGBM is a "
              "supplementary learner. Within a regime (E1), accuracy is the out-of-fold Q² of repeated five-fold cross-validation. Across "
              "regimes (E2), a surface fitted in regime τ ranks the 63 weightings in regime τ + 1, scored by Spearman's ρ against "
              "persistence. E3 evaluates 90% predictive intervals by coverage and interval score. E4 evaluates decisions: the weighting "
              "chosen in regime τ is scored by its percentile and regret in regime τ + 1 against 1/N, and an annual walk-forward test "
              "(July 1968–October 2026, 700 months) refits each rule on the previous 60 months, selects weights on a 3,003-point "
              "simplex lattice and holds them as a mix rebalanced every month; performance is reported before costs and after "
              "proportional costs of 10, 25 and 50 bp on each trade."),
        ("fig", ("fig1_study_design.png", CAP_FIG1)),
        ("p", "*Inference.* Consecutive transitions share a regime, so confidence intervals for the eleven French transitions come from a "
              "circular block bootstrap with blocks of three transitions (20,000 resamples). Equivalence with persistence is tested by "
              "two one-sided tests with a margin of ±0.05 in rank correlation. The margin was chosen after the primary comparisons, so "
              "these tests are exploratory, and Internet Appendix Table ⟨IA:table_equiv_sens⟩ shows how the conclusions respond to the "
              "margin, the bootstrap block length and the choice of transitions. For walk-forward Sharpe-ratio differences, both return "
              "series are resampled jointly in circular blocks of twelve months, following Ledoit and Wolf (2008)."),

        ("h1", "3. Results"),
        ("h2", "3.1. Interpolation is easy; in-sample fit is uninformative"),
        ("p", f"Within a regime, the surrogates interpolate well (Table ⟨tab_models⟩). On the UCI data the neural network reaches a mean "
              f"out-of-fold Q² of {f2(_wq('UCI', 'ANN'))} against {f2(_wq('UCI', 'BART'))} for BART and beats BART in "
              f"{24 - bva['bart_wins']} of 24 tasks; averaged by regime, the difference is "
              f"{f2(wc['UCI|ANN-BART']['mean_diff'])} {TR.ci_txt(wc['UCI|ANN-BART']['ci_lo'], wc['UCI|ANN-BART']['ci_hi'])} on the "
              f"UCI data and {f2(wc['French|ANN-BART']['mean_diff'])} "
              f"{TR.ci_txt(wc['French|ANN-BART']['ci_lo'], wc['French|ANN-BART']['ci_hi'])} in the French laboratory, where the "
              f"Gaussian process is best ({f2(_wq('French', 'GP'))}). In-sample statistics, by contrast, are uninformative: fitted to "
              f"randomly permuted outcomes, the learners reach in-sample R² up to {f2(perm_max)}, while their cross-validated R² on the "
              f"same noise is at most {f2(perm_cv_max)} (Table ⟨IA:table_controls⟩)."),
        ("table", tab_models),
        ("h2", "3.2. Risk rankings transfer; return rankings do not"),
        ("p", "Table ⟨tab_persistence⟩ and Fig. ⟨fig5_fr_rank_persistence⟩ show the central result. In the French laboratory the "
              f"ranking of the 63 weightings by total risk persists in all eleven transitions (mean ρ = {f2(fr['TotRisk']['mean_rho'])}, "
              f"95% CI {TR.ci_txt(TR.dep('persistence', 'TotRisk', 'ci_lo'), TR.dep('persistence', 'TotRisk', 'ci_hi'))}), and so "
              f"does the ranking by beta ({f2(fr['SysRisk']['mean_rho'])}). Rankings by annual return "
              f"({f2(fr['AnnRet']['mean_rho'])}, CI {TR.ci_txt(TR.dep('persistence', 'AnnRet', 'ci_lo'), TR.dep('persistence', 'AnnRet', 'ci_hi'))}), "
              f"alpha ({f2(fr['ExcRet']['mean_rho'])}) and Sharpe ratio ({f2(fr['Sharpe']['mean_rho'])}) change sign from regime to "
              "regime. The asymmetry survives the most conservative check, a t interval over the six transitions that share no regime "
              f"({f2(P['TotRisk']['disjoint_mean'])} {TR.ci_txt(P['TotRisk']['disjoint_lo'], P['TotRisk']['disjoint_hi'])} for total "
              f"risk), and appears in the UCI data ({f2(U.loc['Persistence', 'TotRisk'])} for total risk against "
              f"{f2(U.loc['Persistence', 'AnnRet'])} for annual return)."),
        ("table", tab_persistence),
        ("fig", ("fig5_fr_rank_persistence.png", CAP_FIG2)),
        ("p", "No surrogate adds anything to persistence. Their next-regime rank correlations equal those of the raw back-test (Table "
              f"⟨tab_models⟩): averaged over return-type or risk-type indicators, the differences lie between {f3(eq[0])} and "
              f"{f3(eq[1])}, and every 90% block-bootstrap interval lies within ±{f2(eq[2])}, so every surrogate is equivalent to "
              "persistence at the ±0.05 margin. At ±0.10 this holds for every surrogate and LightGBM under every inference scheme; a "
              f"margin of ±0.025 cannot be supported with eleven transitions ({S['n_equiv_0.025_all']} of {S['n_tests']} comparisons). "
              "Predictive intervals fail across regimes: BART's and the Gaussian process's 90% intervals cover "
              f"{max(cov.loc['BART', 'AnnRet'], cov.loc['GP', 'AnnRet']) * 100:.0f}% of next-regime annual returns and at most "
              f"{max(cov.loc['BART', 'TotRisk'], cov.loc['GP', 'TotRisk']) * 100:.0f}% of total risks, and their interval scores "
              f"({isc.loc['BART', ('French', 'next')]:.1f} and {isc.loc['GP', ('French', 'next')]:.1f}) are worse than that of the "
              f"constant model ({isc.loc['Mean', ('French', 'next')]:.1f}; Table ⟨IA:table_iscore⟩)."),
        ("h2", "3.3. Decisions: lower risk, no higher risk-adjusted return"),
        ("p", "When the surface is used to choose next regime's weights, return objectives inherit the failure of transfer. The weighting "
              f"that BART selects for maximum annual return beats 1/N in {dec['AnnRet']['BART']['n_beat']} of 11 transitions "
              f"(Wilcoxon p = {dec['AnnRet']['BART']['p']:.2f}), and its standardised regret for return objectives "
              f"({min(reg_ret):.1f}–{max(reg_ret):.1f} cross-sectional standard deviations) matches that of 1/N "
              f"({min(reg_ew):.1f}–{max(reg_ew):.1f}). Risk objectives succeed: the weighting chosen for minimum beta lands, on average, "
              f"at the {TR.ordn(Fd.loc['BART', 'SysRisk'] * 100)} percentile of the next regime and that for minimum total risk at the "
              f"{TR.ordn(Fd.loc['BART', 'TotRisk'] * 100)} (Table ⟨IA:table_decisions⟩)."),
        ("p", "The walk-forward test confirms this (Table ⟨tab_walkforward⟩). Over 700 months, BART's maximum-Sharpe rule attains "
              f"{f2(_roll('BART-Sharpe', 'sharpe'))}, compared with {f2(_roll('EW', 'sharpe'))} for 1/N (difference "
              f"{f3(_roll('BART-Sharpe', 'sharpe_diff_vs_EW'))}, p = {_roll('BART-Sharpe', 'p_vs_EW'):.2f}). Its minimum-risk rule "
              f"lowers volatility by {(1 - _roll('BART-MinRisk', 'vol_ratio_vs_EW')) * 100:.0f}% without a significant change in the "
              f"Sharpe ratio (p = {_roll('BART-MinRisk', 'p_vs_EW'):.2f}), close to a minimum-variance portfolio. Because 1/N trades "
              f"least ({_cost('EW', 'oneway_turnover_pa') * 100:.0f}% one-way turnover per year against "
              f"{_cost('BART-Sharpe', 'oneway_turnover_pa') * 100:.0f}% for BART's maximum-Sharpe rule), costs only widen its lead: at "
              f"a cost of 50 bp on each trade, 1/N keeps a Sharpe ratio of {f2(_cost('EW', 'sharpe_50bp'))}, against "
              f"{f2(_cost('BART-Sharpe', 'sharpe_50bp'))} and {f2(_cost('BART-MinRisk', 'sharpe_50bp'))} for the two BART rules."),
        ("table", tab_walkforward),
        ("h2", "3.4. Robustness"),
        ("p", f"Without constraints, {capd['share_vertex_return_choices_all'] * 100:.0f}% of the return-seeking choices are single-concept "
              "corner portfolios. Capping every concept weight at 0.5 does not change the conclusions: BART's capped maximum-Sharpe "
              f"rule earns {f2(_cap('BART-Sharpe', 'sharpe'))} against {f2(_cap('EW', 'sharpe'))} (p = {_cap('BART-Sharpe', 'p'):.2f}; "
              f"Table ⟨tab_walkforward⟩). LightGBM interpolates less well than the neural network (Q² {f2(_wq('UCI', 'GBDT'))} and "
              f"{f2(_wq('French', 'GBDT'))}) and transfers exactly like persistence (ρ = {f2(gw.loc[('French', 'GBDT'), 'AnnRet'])} "
              f"for annual return and {f2(gw.loc[('French', 'GBDT'), 'TotRisk'])} for total risk). The asymmetry holds for 36- and "
              "120-month regimes and for equal-weighted concept portfolios (Table ⟨IA:table_windows⟩). Our NumPy BART sampler "
              "reproduces an established implementation, stochtree (Herren et al., 2025): with identical priors on all 108 "
              f"within-regime tasks the mean Q² is {f3(V.loc['All', 'q2_ours'])} against {f3(V.loc['All', 'q2_ref'])} "
              "(Table ⟨IA:table_bart_validation⟩)."),

        ("h1", "4. Conclusion"),
        ("p", "A factor-weight surface learned from mixture-designed back-tests is a risk model, not a return model. It reliably identifies "
              "weightings with low volatility and low beta in the next regime, but its return, alpha and Sharpe-ratio rankings are no "
              "better than last regime's raw results, and its posterior intervals are overconfident once the regime changes. In "
              "practice, such surfaces should be used for risk budgeting, with the return side set by a robust rule such as 1/N, and "
              "machine-learning stock-selection systems should be evaluated by transfer against persistence rather than by in-sample "
              "or within-regime accuracy. Our evidence concerns unconditional surfaces over US concept portfolios; conditional, "
              "state-dependent surfaces, firm-level integrated scoring and other markets are natural extensions."),
    ]


# ------------------------------------------------------------------ exhibits
def tab_models(m):
    N = _n()
    F = N["fr_tr_fwd"]
    G = N["rev_gbdt_transfer"].set_index(["data", "model"])
    E = TR.sens("equivalence")
    rows = [[ML["Persistence"], "—", "—"] + [f2(F.loc["Persistence", c]) for c in ("AnnRet", "Sharpe", "TotRisk", "SysRisk")] + ["—"]]
    for mod in ["Scheffe-L", "Scheffe-Q", "Scheffe-SC-Ridge", "RF", "SVR", "ANN", "GP", "BART", "GBDT"]:
        rho = ([f2(G.loc[("French", "GBDT"), c]) for c in ("AnnRet", "Sharpe", "TotRisk", "SysRisk")] if mod == "GBDT"
               else [f2(F.loc[mod, c]) for c in ("AnnRet", "Sharpe", "TotRisk", "SysRisk")])
        bound = f"{f2(E[f'{mod}|return-type']['bound_b3'])} / {f2(E[f'{mod}|risk-type']['bound_b3'])}"
        rows.append([ML[mod], f2(_wq("UCI", mod)), f2(_wq("French", mod))] + rho + [bound])
    m.table(["Model", "Q² within, UCI", "Q² within, French", "ρ next: return", "ρ next: Sharpe", "ρ next: total risk",
             "ρ next: beta", "Equivalence bound (return / risk)"], rows,
            "Interpolation within a regime and transfer to the next regime.",
            notes="Q² within: mean out-of-fold Q² of repeated five-fold cross-validation (24 UCI and 84 French tasks). ρ next: mean "
                  "Spearman correlation between the ranking of the 63 weightings predicted from regime τ and their outcomes in regime "
                  "τ + 1 (eleven French transitions). Persistence ranks weightings by their own outcomes in regime τ. Equivalence bound: "
                  "smallest margin δ for which the 90% block-bootstrap interval of the difference from persistence lies inside ±δ, "
                  "averaged over return-type or risk-type indicators.", font_size=7.5)


def tab_persistence(m):
    N = _n()
    fr = TR.sf("fr_rank_persistence")
    U = N["uci_tr_forward"]
    P = TR.sens("persistence")
    rows = []
    for r in ["AnnRet", "ExcRet", "Sharpe", "AbsWin", "RelWin", "TotRisk", "SysRisk"]:
        uci = f2(U.loc["Persistence", r]) if r in U.columns else "—"
        rows.append([IND[r], uci, f2(fr[r]["mean_rho"]), f"{TR.dep('persistence', r, 'n_positive'):.0f}",
                     TR.ci_txt(TR.dep("persistence", r, "ci_lo"), TR.dep("persistence", r, "ci_hi")),
                     TR.ci_txt(P[r]["disjoint_lo"], P[r]["disjoint_hi"])])
    m.table(["Indicator", "UCI mean ρ (3 transitions)", "French mean ρ (11 transitions)", "Positive of 11",
             "95% CI, block bootstrap", "95% CI, 6 disjoint transitions"], rows,
            "Persistence of the ranking of the 63 weightings from one regime to the next.",
            notes="ρ: Spearman correlation between the outcomes of the 63 weightings in consecutive regimes; no model is involved. "
                  "Block bootstrap: circular, blocks of three transitions, 20,000 resamples. Disjoint transitions: B01→B02, B03→B04, "
                  "…, B11→B12, which share no regime (t interval). The Sharpe ratio is not available in the UCI data.", font_size=8)


def tab_walkforward(m):
    def gross(s):
        return [f"{_roll(s, 'ann_return') * 100:.1f}", f"{_roll(s, 'ann_vol') * 100:.1f}", f2(_roll(s, "sharpe")),
                "—" if s == "EW" else f"{f3(_roll(s, 'sharpe_diff_vs_EW'))} ({pval(_roll(s, 'p_vs_EW')).replace('= ', '')})",
                "—" if s == "EW" else f2(_roll(s, "vol_ratio_vs_EW")), f2(_cost(s, "sharpe_50bp")),
                f"{_cost(s, 'oneway_turnover_pa') * 100:.0f}"]

    def capped(s):
        return [f"{_cap(s, 'ann_return') * 100:.1f}", f"{_cap(s, 'ann_vol') * 100:.1f}", f2(_cap(s, "sharpe")),
                f"{f3(_cap(s, 'dsharpe'))} ({pval(_cap(s, 'p')).replace('= ', '')})", f2(_cap(s, "vol_ratio")),
                f2(_cap(s, "sharpe_50bp")), f"{_cap(s, 'oneway_turnover_pa') * 100:.0f}"]
    rows = [["Equal weight (1/N)"] + gross("EW"), ["Mean–variance, maximum Sharpe"] + gross("MV-MaxSharpe"),
            ["Mean–variance, minimum variance"] + gross("MV-MinVar"), ["BART, maximum Sharpe"] + gross("BART-Sharpe"),
            ["BART, minimum risk"] + gross("BART-MinRisk"), ["BART, maximum Sharpe, weights ≤ 0.5"] + capped("BART-Sharpe"),
            ["BART, minimum risk, weights ≤ 0.5"] + capped("BART-MinRisk")]
    m.table(["Rule", "Return % p.a.", "Volatility % p.a.", "Sharpe ratio", "ΔSharpe vs 1/N (p)", "Volatility ratio vs 1/N",
             "Sharpe ratio, 50 bp", "Turnover % p.a."], rows,
            "Walk-forward test, French laboratory, July 1968 to October 2026 (700 months).",
            notes="Each July the rule is refitted on the previous 60 months and its weights are held as a monthly-rebalanced mix of the "
                  "six concept portfolios. ΔSharpe: difference in annualised Sharpe ratio from 1/N, with the p-value from resampling both return "
                  "series jointly in circular 12-month blocks. 50 bp: after charging 0.5% of the value of every purchase and every sale. "
                  "Turnover: one-way, including the monthly reset of drifted weights.", font_size=7.5)


CAP_FIG1 = ("Study design. Weight vectors of six stock-picking concepts are allocated by a simplex-centroid mixture design, "
            "back-tested in successive market regimes and modelled by eight surrogates, which are evaluated by four protocols "
            "(E1–E4).")
CAP_FIG2 = ("Rank persistence of the 63 weightings between consecutive five-year regimes, French laboratory. Risk rankings persist "
            "in every transition; return, alpha and Sharpe-ratio rankings do not.")
