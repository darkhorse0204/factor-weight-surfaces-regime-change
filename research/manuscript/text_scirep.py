"""Scientific Reports version (Article): title <= 20 words (one declarative sentence), unstructured abstract <= 200 words
without references, main text (Introduction, Results, Discussion) <= 4,500 words, then Methods, then the end statements.
Numbered references in Nature style. Every number is read from results/ through text_results.N; the exhibits are
shared with the Finance Research Letters version (text_letter). ⟨IA:key⟩ points to the Supplementary Information."""
from __future__ import annotations

import text_letter as TL
import text_results as TR
from msnumbers import f2, f3, pval  # noqa: F401

TITLE = ("Machine-learned factor-weight surfaces transfer risk rankings but not return rankings across stock-market regimes")
TITLE_WORDS = len(TITLE.split())
assert TITLE_WORDS <= 20, TITLE_WORDS

_roll, _cost, _cap, _wq = TL._roll, TL._cost, TL._cap, TL._wq


def abstract():
    fr = TR.sf("fr_rank_persistence")
    return ("In weighted-scoring stock selection, stocks are ranked by a weighted sum of their scores on several stock-picking "
            "criteria, and mixture-design studies estimate the criterion weights by fitting machine-learning surrogates to the "
            "back-tested performance of systematically designed weight vectors. In this paper, we test whether such learned "
            "weight–performance surfaces remain valid in the next market regime. Using public mixture-design data for four US "
            "regimes (1990–2010) and a reproducible laboratory of 63 weightings of six characteristic portfolios over twelve "
            "five-year US regimes (1963–2023), we compare eight surrogates, including Bayesian additive regression trees and "
            "Gaussian processes, with a no-model persistence baseline. The surrogates interpolate well within a regime (mean "
            f"out-of-fold Q² of {f2(_wq('UCI', 'ANN'))} for a neural network), but across regimes they rank weightings no better "
            f"than the raw back-test. Rankings by total and systematic risk persist (ρ = {f2(fr['TotRisk']['mean_rho'])} and "
            f"{f2(fr['SysRisk']['mean_rho'])}), whereas rankings by return, alpha and Sharpe ratio do not. In a walk-forward test "
            "from 1968 to 2026, surrogate-chosen weights lower volatility but do not outperform equal weights, before or after "
            "trading costs. Learned factor-weight surfaces are therefore useful for risk control rather than for return "
            "maximisation.")


CAP_FIG3 = ("Walk-forward wealth (log scale) of weight-selection rules re-estimated every July on the previous 60 months, French "
            "laboratory, July 1968 to October 2026: (a) return-seeking rules, (b) risk-reducing rules, each against equal weights.")


def main_items():
    """Introduction, Results and Discussion: the part of the article that counts towards the 4,500-word limit."""
    N = TR.N
    fr = TR.sf("fr_rank_persistence")
    dec = TR.sf("fr_decision_vs_ew")
    bva = TR.su("within_bart_vs", "ANN")
    wc = TR.dep("within_clustered")
    ctrl = __import__("pandas").read_csv(N["tab"].parent / "uci_controls.csv").groupby(["kind", "model"]).r2.mean()
    perm_max, perm_cv_max = ctrl.loc["perm_insample"].max(), ctrl.loc["perm_cv"].max()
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
    vol_cut = (1 - _roll("BART-MinRisk", "vol_ratio_vs_EW")) * 100
    return [
        ("h1", "Introduction"),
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
              "inference. Asset-pricing research gives reasons to expect such an asymmetry. Mean returns are estimated far less "
              "precisely than variances and covariances (Merton, 1980), and errors in the means dominate the losses of optimised "
              "portfolios (Chopra & Ziemba, 1993); the premia of anomaly strategies shrink after publication and shift between market "
              "states (McLean & Pontiff, 2016; Ang & Timmermann, 2012); and estimated weights struggle to improve on the naive 1/N rule "
              "(DeMiguel et al., 2009). Machine learning has improved the prediction of individual stock returns (Gu et al., 2020), but "
              "a weight surface is a different object: it summarises how a whole stock-selection rule behaved over one regime."),
        ("p", "This study asks whether learned factor-weight surfaces stay useful for decisions once interpolation inside a regime is "
              "distinguished from transfer to a later one. Eight surrogates are compared, among them Gaussian-process regression and "
              "the Bayesian tree ensemble BART of Chipman et al. (2010). They are applied to the public UCI data and to a new laboratory, "
              "fully reproducible, that we assemble from published US characteristic portfolios and divide into twelve five-year "
              "regimes. Every surrogate is compared with persistence, which predicts next-regime performance by current-regime "
              "performance without any model, and every decision is compared with equal weights (1/N). Inference accounts for the "
              "overlap between consecutive regime transitions."),
        ("p", "Three findings emerge. First, interpolation within a regime is easy, but in-sample fit is uninformative: flexible models "
              f"fit randomly permuted outcomes with in-sample R² up to {f2(perm_max)}. Second, rankings of weightings by total and "
              f"systematic risk persist across regimes (ρ = {f2(fr['TotRisk']['mean_rho'])}), whereas rankings by return, alpha and "
              "Sharpe ratio do not, and no surrogate transfers better than persistence. Third, surrogate-chosen weights reduce "
              f"volatility by {vol_cut:.0f}% relative to 1/N but never improve the Sharpe ratio, gross or net of trading costs."),

        ("h1", "Results"),
        ("h2", "Study design"),
        ("p", "Fig. ⟨fig1_study_design⟩ summarises the design. Two data sets supply back-tested outcomes for the same 63 "
              "simplex-centroid weightings of six stock-picking criteria: the public UCI data, in which the criteria are integrated "
              "into one stock-level score over four five-year US regimes (1990–2010), and a laboratory that mixes six published "
              "characteristic portfolios over twelve five-year US regimes (1963–2023). Eight surrogates learn the map from weights to "
              "outcomes and are evaluated by four protocols of increasing decision relevance: interpolation within a regime (E1), "
              "transfer to the next regime (E2), the calibration of predictive intervals (E3) and the quality of the decisions they "
              "support, including an annual walk-forward test from 1968 to 2026 (E4). The Methods give the details."),
        ("fig", ("fig1_study_design.png", TL.CAP_FIG1)),
        ("h2", "Interpolation within a regime is easy, but in-sample fit is uninformative"),
        ("p", f"Within a regime, the surrogates interpolate well (Table ⟨tab_models⟩). On the UCI data the neural network reaches a mean "
              f"out-of-fold Q² of {f2(_wq('UCI', 'ANN'))} against {f2(_wq('UCI', 'BART'))} for BART and beats BART in "
              f"{24 - bva['bart_wins']} of 24 tasks; averaged by regime, the difference is "
              f"{f2(wc['UCI|ANN-BART']['mean_diff'])} {TR.ci_txt(wc['UCI|ANN-BART']['ci_lo'], wc['UCI|ANN-BART']['ci_hi'])} on the "
              f"UCI data and {f2(wc['French|ANN-BART']['mean_diff'])} "
              f"{TR.ci_txt(wc['French|ANN-BART']['ci_lo'], wc['French|ANN-BART']['ci_hi'])} in the French laboratory, where the "
              f"Gaussian process is best ({f2(_wq('French', 'GP'))}). In-sample statistics, by contrast, are uninformative: fitted to "
              f"randomly permuted outcomes, the learners reach in-sample R² up to {f2(perm_max)}, while their cross-validated R² on the "
              f"same noise is at most {f2(perm_cv_max)} (Supplementary Table ⟨IA:table_controls⟩). Accuracy within a regime therefore "
              "says little about the question that matters for an investor, which is how the surface behaves in the next regime."),
        ("table", TL.tab_models),
        ("h2", "Risk rankings transfer across regimes, return rankings do not"),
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
        ("table", TL.tab_persistence),
        ("fig", ("fig5_fr_rank_persistence.png", TL.CAP_FIG2)),
        ("p", "No surrogate adds anything to persistence. Their next-regime rank correlations equal those of the raw back-test (Table "
              f"⟨tab_models⟩): averaged over return-type or risk-type indicators, the differences lie between {f3(eq[0])} and "
              f"{f3(eq[1])}, and every 90% block-bootstrap interval lies within ±{f2(eq[2])}, so every surrogate is equivalent to "
              "persistence at the ±0.05 margin. At ±0.10 this holds for every surrogate and LightGBM under every inference scheme; a "
              f"margin of ±0.025 cannot be supported with eleven transitions ({S['n_equiv_0.025_all']} of {S['n_tests']} comparisons; "
              "Supplementary Table ⟨IA:table_equiv_sens⟩). Predictive intervals fail across regimes: BART's and the Gaussian "
              f"process's 90% intervals cover {max(cov.loc['BART', 'AnnRet'], cov.loc['GP', 'AnnRet']) * 100:.0f}% of next-regime "
              f"annual returns and at most {max(cov.loc['BART', 'TotRisk'], cov.loc['GP', 'TotRisk']) * 100:.0f}% of total risks, and "
              f"their interval scores ({isc.loc['BART', ('French', 'next')]:.1f} and {isc.loc['GP', ('French', 'next')]:.1f}) are "
              f"worse than that of the constant model ({isc.loc['Mean', ('French', 'next')]:.1f}; Supplementary Table "
              "⟨IA:table_iscore⟩)."),
        ("h2", "Decisions based on the surfaces lower risk but do not raise risk-adjusted return"),
        ("p", "When the surface is used to choose next regime's weights, return objectives inherit the failure of transfer. The weighting "
              f"that BART selects for maximum annual return beats 1/N in {dec['AnnRet']['BART']['n_beat']} of 11 transitions "
              f"(Wilcoxon p = {dec['AnnRet']['BART']['p']:.2f}), and its standardised regret for return objectives "
              f"({min(reg_ret):.1f}–{max(reg_ret):.1f} cross-sectional standard deviations) matches that of 1/N "
              f"({min(reg_ew):.1f}–{max(reg_ew):.1f}). Risk objectives succeed: the weighting chosen for minimum beta lands, on average, "
              f"at the {TR.ordn(Fd.loc['BART', 'SysRisk'] * 100)} percentile of the next regime and that for minimum total risk at the "
              f"{TR.ordn(Fd.loc['BART', 'TotRisk'] * 100)} (Supplementary Table ⟨IA:table_decisions⟩)."),
        ("p", "The walk-forward test confirms this (Table ⟨tab_walkforward⟩, Fig. ⟨fig8_walkforward_wealth⟩). Over 700 months, BART's "
              f"maximum-Sharpe rule attains {f2(_roll('BART-Sharpe', 'sharpe'))}, compared with {f2(_roll('EW', 'sharpe'))} for 1/N "
              f"(difference {f3(_roll('BART-Sharpe', 'sharpe_diff_vs_EW'))}, p = {_roll('BART-Sharpe', 'p_vs_EW'):.2f}). Its "
              f"minimum-risk rule lowers volatility by {vol_cut:.0f}% without a significant change in the Sharpe ratio "
              f"(p = {_roll('BART-MinRisk', 'p_vs_EW'):.2f}), close to a minimum-variance portfolio. Because 1/N trades least "
              f"({_cost('EW', 'oneway_turnover_pa') * 100:.0f}% one-way turnover per year against "
              f"{_cost('BART-Sharpe', 'oneway_turnover_pa') * 100:.0f}% for BART's maximum-Sharpe rule), costs only widen its lead: at "
              f"a cost of 50 bp on each trade, 1/N keeps a Sharpe ratio of {f2(_cost('EW', 'sharpe_50bp'))}, against "
              f"{f2(_cost('BART-Sharpe', 'sharpe_50bp'))} and {f2(_cost('BART-MinRisk', 'sharpe_50bp'))} for the two BART rules."),
        ("table", TL.tab_walkforward),
        ("fig", ("fig8_walkforward_wealth.png", CAP_FIG3)),
        ("h2", "Robustness"),
        ("p", f"Without constraints, {capd['share_vertex_return_choices_all'] * 100:.0f}% of the return-seeking choices are single-concept "
              "corner portfolios. Capping every concept weight at 0.5 does not change the conclusions: BART's capped maximum-Sharpe "
              f"rule earns {f2(_cap('BART-Sharpe', 'sharpe'))} against {f2(_cap('EW', 'sharpe'))} (p = {_cap('BART-Sharpe', 'p'):.2f}; "
              f"Table ⟨tab_walkforward⟩). LightGBM interpolates less well than the neural network (Q² {f2(_wq('UCI', 'GBDT'))} and "
              f"{f2(_wq('French', 'GBDT'))}) and transfers exactly like persistence (ρ = {f2(gw.loc[('French', 'GBDT'), 'AnnRet'])} "
              f"for annual return and {f2(gw.loc[('French', 'GBDT'), 'TotRisk'])} for total risk). The asymmetry holds for 36- and "
              "120-month regimes and for equal-weighted concept portfolios (Supplementary Table ⟨IA:table_windows⟩), and our BART "
              "sampler reproduces an established implementation, stochtree (Herren et al., 2025): with identical priors on all 108 "
              f"within-regime tasks the mean Q² is {f3(V.loc['All', 'q2_ours'])} against {f3(V.loc['All', 'q2_ref'])} "
              "(Supplementary Table ⟨IA:table_bart_validation⟩)."),

        ("h1", "Discussion"),
        ("p", "A factor-weight surface learned from mixture-designed back-tests is a risk model, not a return model. It reliably identifies "
              "weightings with low volatility and low beta in the next regime, but its return, alpha and Sharpe-ratio rankings are no "
              "better than last regime's raw results, and its posterior intervals are overconfident once the regime changes. The "
              "asymmetry follows from what the surface estimates. Risk is governed by persistent characteristics of the selected "
              "stocks, such as their betas, sizes and volatilities, and by volatility clustering, so a weighting that tilts towards "
              "large, low-beta stocks is low-risk in almost every regime. Returns are governed by factor premia whose realised values "
              "over five years are dominated by noise and by regime-specific episodes (Ang & Timmermann, 2012; McLean & Pontiff, 2016)."),
        ("p", "The study complements the factor-timing literature, which predicts factor returns with valuation spreads, portfolio "
              "characteristics or state variables (Haddad et al., 2020; Kagkadis et al., 2024; Lehnherr et al., 2025; Cotturo et al., "
              "2026). Krogh (2026) finds that even where nonlinear, state-dependent predictability is statistically significant, it does "
              "not beat a linear benchmark in simulated real-time trading. Our surfaces are unconditional, so the results bound what a "
              "static surface carries from one regime to the next rather than what conditional timing can achieve."),
        ("p", "Three practical implications follow. Learned surfaces can serve risk budgeting, with the return side of the decision set "
              "by a robust rule such as 1/N. Machine-learning stock-selection systems should be evaluated by transfer against "
              "persistence rather than by in-sample or within-regime accuracy, which flexible models achieve even on noise. And "
              "within-regime posterior intervals should be treated as lower bounds on uncertainty."),
        ("p", "The evidence has limits. The UCI back-tests were produced by the data creators, so their construction cannot be varied; "
              "the French laboratory mixes characteristic portfolios rather than integrating scores stock by stock; and both data sets "
              "cover US equities only. Conditional, state-dependent surfaces, firm-level integrated scoring with trading costs, and "
              "other markets are natural extensions."),
    ]


def methods_items():
    """Methods (not counted towards the word limit)."""
    return [
        ("h1", "Methods"),
        ("h2", "Data"),
        ("p", "*UCI data.* The UCI data set of Yeh (2015), introduced by Liu and Yeh (2017), records 63 simplex-centroid weightings of "
              "six criteria: high book-to-price, high return on equity, high sales-to-price, high prior-quarter return, large market "
              "capitalisation and low beta. For each weighting, the US stocks in the top decile of the weighted score are held and "
              "rebalanced every quarter over four consecutive five-year periods (1990Q4–2010Q3). For each period the data report six "
              "outcomes: annualised return, CAPM alpha, CAPM beta, return volatility, and the shares of quarters with a positive return "
              "and with a return above the market. All models are fitted to the raw outcomes."),
        ("p", "*French laboratory.* We represent each criterion by a published long-only, value-weighted characteristic portfolio "
              "(French, 2026): the top book-to-market quintile, the top operating-profitability quintile, the top cash-flow-to-price "
              "quintile, the top prior-return decile, the top market-equity quintile and the bottom pre-ranking-beta quintile. In every "
              "month a weighting earns the weight-averaged return of the six portfolios. July 1963 to June 2023 is split into twelve "
              "non-overlapping 60-month regimes, and the same six indicators, plus the annualised Sharpe ratio, are computed for the 63 "
              "weightings from 20 quarterly returns per regime. Portfolio mixing differs from the stock-level score integration of the "
              "UCI data, so agreement between the two data sets is informative."),
        ("h2", "Surrogate models"),
        ("p", "The surrogates are Scheffé linear, quadratic and ridge special-cubic mixture polynomials (Scheffé, 1963), a random "
              "forest, ε-support vector regression, a feed-forward neural network, a Gaussian process with an anisotropic "
              "squared-exponential kernel, and BART (Chipman et al., 2010) with 50 trees and the default priors, run for 1,000 burn-in "
              "and 1,000 retained iterations. Hyper-parameters are tuned by an inner five-fold cross-validation that sees only the "
              "outer training fold. A constant model is the null model, and LightGBM, also tuned by nested cross-validation, is a "
              "supplementary learner. Our BART sampler is written in NumPy; Supplementary Section G documents its correctness checks, "
              "its agreement with stochtree (Herren et al., 2025) and its convergence diagnostics for every task."),
        ("h2", "Evaluation protocols"),
        ("p", "*Within a regime (E1)*, accuracy is the out-of-fold Q² of five-fold cross-validation repeated four times on the UCI data "
              "and once in the French laboratory. *Across regimes (E2)*, a surface fitted in regime τ ranks the 63 weightings in regime "
              "τ + 1, and the ranking is scored by Spearman's ρ against persistence, which ranks the weightings by their own outcomes "
              "in regime τ; a level-free shape R² compares the de-meaned predicted surface with the next regime. *E3* evaluates 90% "
              "predictive intervals of BART, the Gaussian process and the Scheffé models by coverage and by the interval score "
              "(Gneiting & Raftery, 2007). *E4* evaluates decisions: for each objective (maximum return, alpha, relative win rate or "
              "return per unit of risk; minimum total or systematic risk) the weighting chosen in regime τ is scored by its percentile "
              "and its regret in regime τ + 1, and is compared with 1/N."),
        ("h2", "Walk-forward test and trading costs"),
        ("p", "Each July from 1968 to 2026, every rule is refitted on the previous 60 months of the French laboratory and selects "
              "weights on a 3,003-point simplex lattice; the weights are held as a mix rebalanced every month until the next July, "
              "giving 700 out-of-sample months (July 1968–October 2026). The rules are compared with 1/N, with the best back-tested "
              "design point and with long-only mean–variance maximum-Sharpe and minimum-variance portfolios estimated on the same 60 "
              "months. Turnover is measured across the six concept portfolios and includes the monthly reset of drifted weights; "
              "performance is reported before costs and after proportional costs of 10, 25 and 50 bp on each trade. A second run "
              "caps every concept weight at 0.5."),
        ("h2", "Statistical inference"),
        ("p", "Consecutive transitions share a regime, so confidence intervals for the eleven French transitions come from a circular "
              "block bootstrap with blocks of three transitions (20,000 resamples), and within-regime model comparisons are averaged by "
              "regime before resampling. Equivalence with persistence is tested by two one-sided tests with a margin of ±0.05 in rank "
              "correlation. The margin was chosen after the primary comparisons, so these tests are exploratory; Supplementary Table "
              "⟨IA:table_equiv_sens⟩ varies the margin, the block length and the set of transitions, including a t interval over the "
              "six transitions that share no regime. For walk-forward Sharpe-ratio differences, both return series are resampled "
              "jointly in circular blocks of twelve months, following Ledoit and Wolf (2008). Task-level comparisons use Friedman and "
              "Nemenyi tests (Demšar, 2006) and the corrected resampled t-test (Nadeau & Bengio, 2003)."),
        ("h2", "Use of large language models"),
        ("p", "Claude (Anthropic) was used to draft and edit the text, to write and check the analysis code, and to typeset the "
              "manuscript. The authors reviewed and revised all of the content and take full responsibility for it."),
    ]


def statements(blind=False):
    import text_back as TB
    out = [("Data availability", TB.DATA_AVAIL),
           ("Code availability", TB.CODE_AVAIL_BLIND if blind else TB.CODE_AVAIL)]
    return out


def end_statements(blind=False):
    out = [("Acknowledgements", "No external funding was received for this work.")]
    if not blind:
        out.append(("Author contributions", "A.J. and P.M. conceived the study and designed the methodology. A.J. wrote the software, "
                                            "carried out the analyses, curated the data, prepared the figures and wrote the original "
                                            "draft. P.M. validated the results, supervised and administered the project, and reviewed "
                                            "and edited the manuscript. Both authors reviewed and approved the final manuscript."))
    out.append(("Competing interests", "The authors declare no competing interests."))
    if not blind:
        out.append(("Additional information", "Correspondence and requests for materials should be addressed to P.M."))
    return out


# ====================================================================== self-contained version (no Supplementary Information)
# The long-paper content is reused; its numbered headings and section cross-references are mapped to the article's
# Introduction / Results / Discussion / Methods structure.
SECTION_MAP = [
    (r"We state the corresponding hypotheses in Section 3\.", "The corresponding hypotheses are stated below."),
    (r"\bSection 6\.6\b", "the robustness checks"),
    (r"\bSections? [45](?:\.\d+)?\b", "the Methods"),
    (r"\bSection 6(?:\.\d+)?\b", "the Results"),
    (r"\bSection [2789](?:\.\d+)?\b", "the Discussion"),
    (r"\bAppendix A\b", "the Methods"),
]


def strip_number(heading):
    """'6.2 Within-regime interpolation (RQ1)' -> 'Within-regime interpolation (RQ1)'."""
    import re
    return re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", heading)


def full_main_items():
    """Introduction, Results and Discussion of the self-contained article (counted towards the 4,500-word limit)."""
    import text_front as TF
    short = {k: v for k, v in enumerate(main_items())}
    intro = [v for k, v in short.items() if v[0] == "p"][:2]          # the reworded opening paragraphs
    findings = [v for v in main_items() if v[0] == "p" and v[1].startswith("Three findings emerge")]
    design = [v for v in main_items() if v[0] in ("p", "fig") and (v[0] == "fig" and v[1][0] == "fig1_study_design.png"
                                                                     or v[0] == "p" and v[1].startswith("Fig. ⟨fig1"))]
    limits = [v for v in main_items() if v[0] == "p" and v[1].startswith("The evidence has limits")]
    items = [("h1", "Introduction")] + intro + [
        ("p", TF.INTRO[3]),
        ("p", TF.INTRO[4]),
        ("p", "The hypotheses below were derived from the literature reviewed above; H1–H3 concern prediction and H4 concerns "
              "decisions."),
        ("bullets", TF.HYPOTHESES),
    ] + findings + [
        ("p", "Table ⟨table_lit⟩ positions the study against its closest predecessors."),
        ("table", TR.table_lit),
        ("h1", "Results"),
        ("h2", "Study design"),
    ] + design + TR.results_items() + [("h1", "Discussion")] + TR.discussion_items() + [("h2", "Limitations")] + limits
    return items


def full_methods_items():
    """Methods of the self-contained article (no word limit): data, methodology, BART implementation and diagnostics."""
    import text_back as TB
    import text_methods as TM
    llm = [v for v in methods_items() if v[0] == "p" and v[1].startswith("Claude (Anthropic)")]
    return ([("h1", "Methods")] + TM.DATA + [("table", TR.table_data)] + TR.data_fig_items() + TM.METHODS
            + [("h2", "BART implementation and diagnostics"), ("p", TB.APPENDIX_A_INTRO)] + TR.appendix_items()
            + [("h2", "Use of large language models")] + llm)
