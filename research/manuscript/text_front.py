"""Static manuscript text (sections whose content does not depend on numerical results).
Citations use author-year style; keys must exist in references.py."""

TITLE = ("Do learned factor-weight surfaces survive regime change? A Bayesian and machine-learning "
         "re-evaluation of mixture-designed stock selection")

# (name, affiliation label, e-mail, corresponding author?) -- as in the authors' template (main.tex)
AUTHOR_LIST = [
    ("Ansh Jerath", "a", "ansh.jerath2023@vitstudent.ac.in", False),
    ("Pallavi Mishra", "b", "pallavi.mishra@vit.ac.in", True),
]
AFFILIATIONS = {
    "a": "Department of Information Technology, Vellore Institute of Technology, Vellore, India",
    "b": "Department of Mathematics, School of Advanced Sciences, Vellore Institute of Technology, Vellore, India",
}

# elsarticle \affiliation fields
AFFIL_FIELDS = {
    "a": {"organization": "Department of Information Technology, Vellore Institute of Technology",
          "city": "Vellore", "postcode": "632014", "state": "Tamil Nadu", "country": "India"},
    "b": {"organization": "Department of Mathematics, School of Advanced Sciences, Vellore Institute of Technology",
          "city": "Vellore", "postcode": "632014", "state": "Tamil Nadu", "country": "India"},
}

# target journal, printed as "Preprint submitted to ..." by elsarticle
JOURNAL = "Expert Systems with Applications"

# Elsevier highlights: 3-5 bullets, at most 85 characters each (including spaces)
HIGHLIGHTS = [
    "Risk rankings of factor-weight mixtures persist from one market regime to the next",
    "Return, alpha and Sharpe-ratio rankings do not persist across five-year regimes",
    "No surrogate, BART included, transfers better than the raw back-test",
    "Surrogate-chosen weights lower volatility but do not beat 1/N, before or after costs",
    "Findings hold under block bootstrap, equivalence tests and capped weights",
]
assert 3 <= len(HIGHLIGHTS) <= 5 and all(len(h) <= 85 for h in HIGHLIGHTS), [len(h) for h in HIGHLIGHTS]

# Elsevier journals allow up to seven keywords
KEYWORDS = ("Stock selection; Weighted scoring; Mixture design; Bayesian additive regression trees; "
            "Regime change; Out-of-sample evaluation; Equal-weight portfolio")

INTRO = [
    "Multi-factor stock selection by weighted scoring is one of the most widely used construction rules in quantitative "
    "equity management. Each stock receives a score on several stock-picking concepts (value, profitability, momentum, size, "
    "low risk, and so on), the scores are combined with a vector of weights, and the top-ranked stocks are bought. The "
    "concepts themselves are well documented (Banz, 1981; Fama & French, 1993, 2015; Jegadeesh & Titman, 1993; "
    "Novy-Marx, 2013; Frazzini & Pedersen, 2014; Asness et al., 2013), and combining signals at the stock level is argued to "
    "dominate combining single-factor portfolios (Bender & Wang, 2016; Fitzgibbons et al., 2017). The *weights*, however, "
    "are usually set equal or by judgement, and the mapping from weights to portfolio outcomes is rarely studied directly.",

    "Liu and Yeh (2017) proposed an elegant way to study that mapping. Because the weights are non-negative and sum to one, they "
    "are the components of a *mixture*, so a simplex-centroid mixture design (Scheffé, 1958, 1963; Cornell, 2002) can "
    "allocate a small number of weight vectors that span the simplex. Each design point is back-tested, and a surrogate model "
    "y = f(**w**) of return, risk and win-rate indicators is fitted to the results and then optimised. Liu and Yeh (2017) "
    "back-tested top-decile portfolios of US stocks with quarterly rebalancing over 1990–2010, fitted a neural network in each of "
    "four five-year periods and tested it on the later periods, and found that cross-period predictability was unstable, although "
    "higher for total risk and excess return than for annual return. Weights optimised with the network fitted to the first period "
    "mostly outperformed the S&P 500 in 1996–2010, and the back-tests were released as a public data set (Yeh, 2015); Yeh and Liu (2020) "
    "used Scheffé-type polynomial regression on Taiwanese data and reported that weights optimised on 1997–2008 still formed "
    "an efficient-looking risk–return curve in 2009–2015.",

    "This line of work leaves the decision-relevant question open. A surrogate can be evaluated in two very different ways. "
    "*Within* a back-test window it is asked to interpolate the performance of untried weight vectors from tried ones; this is "
    "a smooth, low-noise problem, because portfolios built from nearby weights hold largely the same stocks. *Across* windows it "
    "is asked to tell an investor which weights will perform well in the *next* market regime. Only the second evaluation "
    "matches how the weights are used. The cross-period correlations of Liu and Yeh (2017) point in this direction, but they "
    "were reported without a no-model baseline, without statistical inference and without a comparison with equal weights. "
    "The finance literature gives strong reasons to expect the two to diverge: expected "
    "returns are much harder to estimate than risk (Merton, 1980), errors in means dominate portfolio-choice errors "
    "(Chopra & Ziemba, 1993), anomaly returns decay and switch with regimes (McLean & Pontiff, 2016; Ang & Timmermann, 2012; "
    "Lo, 2004), optimised portfolios rarely beat the 1/N rule out of sample (DeMiguel et al., 2009), and flexible models "
    "evaluated on the data they were selected on produce spurious performance (Bailey et al., 2014; Harvey et al., 2016; "
    "Cawley & Talbot, 2010; Arnott et al., 2019).",

    "This paper asks whether learned factor-weight surfaces are decision-relevant once these two evaluations are separated. "
    "We address four research questions. **RQ1** (interpolation): under leakage-free nested cross-validation, how accurately do "
    "eight surrogates (Scheffé linear, quadratic and ridge special-cubic polynomials, random forest, support vector regression, a "
    "neural network, a Gaussian process and Bayesian additive regression trees, BART) predict the performance of untried weight "
    "vectors within a regime, and how does BART, whose posterior uncertainty makes it attractive for decision support, compare "
    "with a tuned neural network? **RQ2** (transfer): "
    "does a surface learned in one regime rank weight vectors correctly in the next regime, and does any model transfer better "
    "than the raw back-test itself? **RQ3** (uncertainty): are the posterior predictive intervals of BART and the Gaussian process "
    "calibrated within and across regimes? **RQ4** (decisions): do weights chosen by the surrogates outperform equal weights out of "
    "sample? We state the corresponding hypotheses in Section 3.",

    "We answer these questions on two data sets. The first is the public UCI data of Liu and Yeh (2017): 63 simplex-centroid "
    "weightings of six concepts, back-tested on US stocks in four consecutive five-year regimes (1990–2010). The second is a new, "
    "fully reproducible laboratory that we build from the Kenneth R. French Data Library (French, 2026): the same 63 weightings "
    "applied to six long-only characteristic portfolios over twelve five-year regimes (1963–2023), together with an annual "
    "walk-forward backtest from July 1968 to October 2026. The two data sets differ in construction (stock-level score integration versus portfolio mixing), which "
    "makes agreement between them informative.",

    "The paper makes four contributions. (i) A leakage-free, multi-model benchmark of weight-to-performance surrogates with "
    "repeated nested cross-validation and multi-task non-parametric inference (Demšar, 2006; Nadeau & Bengio, 2003), including "
    "negative controls that show why in-sample error metrics are uninformative for this problem. (ii) A cross-regime "
    "transfer protocol that separates interpolation from transfer, measures transfer by rank, shape, interval coverage and interval "
    "score against a no-model persistence baseline, and uses dependence-aware block-bootstrap inference and equivalence tests. "
    "(iii) A decision-level evaluation that compares model-chosen weights with equal "
    "weights and with the best back-tested design point by realised percentile, regret and walk-forward Sharpe ratio, gross and net of "
    "trading costs. (iv) External "
    "validation over sixty years, which turns a three-transition case study into an eleven-transition test with formal inference. We do not "
    "propose a new learning algorithm; our contribution is an evaluation framework and the evidence it produces about *when* learned "
    "factor-weight surfaces can, and cannot, support investment decisions. The evidence concerns unconditional weight surfaces "
    "over six US concept portfolios, learned from five-year back-tests; it is not an estimate for any specific firm-level scoring "
    "product (Section 8).",
]

RELATED = {
    "Weighted scoring, factor combination and mixture designs": [
        "Composite scores built from value, size, momentum, profitability and low-risk signals are the workhorse of long-only "
        "quantitative equity products. The empirical case for each signal is extensive (Banz, 1981; Fama & French, 1993, 2015; "
        "Jegadeesh & Titman, 1993; Carhart, 1997; Ang et al., 2006; Novy-Marx, 2013; Frazzini & Pedersen, 2014; Asness et al., 2013), "
        "and comparisons of integrated (stock-level) and mixed (portfolio-level) combination favour integration (Bender & Wang, 2016; "
        "Fitzgibbons et al., 2017). How the signals should be weighted has received far less attention. Liu and Yeh (2017) and Yeh and "
        "Liu (2020) are, to our knowledge, the only studies that treat the weights of stock-picking concepts in a scoring model as "
        "mixture components of a designed experiment and learn a performance surface over them. Mixture designs have otherwise been "
        "used for allocations across assets, for example electricity-contract portfolios (de Oliveira et al., 2011), where the response "
        "is a direct function of asset returns rather than of a stock-ranking rule. In the mixture setting the natural regression "
        "models are Scheffé's canonical polynomials, which drop the intercept because of the sum-to-one constraint (Scheffé, 1958; "
        "Cornell, 2002); ordinary linear models with an intercept are singular on such data.",
    ],
    "Machine learning for stock selection and its evaluation": [
        "Predicting returns from firm characteristics has a long history, from early models built on financial-statement information "
        "(Holthausen & Larcker, 1992) to modern high-dimensional methods. Machine learning improves cross-sectional return prediction relative to linear benchmarks in large US samples, with trees and "
        "neural networks performing best (Gu et al., 2020), and similar conclusions hold in China (Leippold et al., 2022), for "
        "non-parametric characteristic selection (Freyberger et al., 2020), for shrinkage approaches (Kozak et al., 2020), for "
        "deep networks with no-arbitrage structure (Chen et al., 2024) and for heavily over-parameterised models (Kelly et al., 2024). "
        "Portfolio-level applications include random-forest market timing (Pinelis & Ruppert, 2022), random-forest stock ranking combined "
        "with mean-variance or hierarchical risk-parity allocation (Kaczmarek & Perez, 2022) and gradient boosting with expert and crowd "
        "signals (Wu et al., 2020). The counter-evidence is equally important: machine-learning profits concentrate in hard-to-arbitrage "
        "stocks and high-friction states and shrink markedly after excluding microcaps or adding trading costs (Avramov et al., 2023; "
        "Novy-Marx & Velikov, 2016), and overfitting to noisy histories is the main practical risk (Rasekhschaffe & Jones, 2019).",
    ],
    "Out-of-sample discipline, regimes and the 1/N benchmark": [
        "Three strands of the literature bear directly on our design. First, when many configurations are tried, the best in-sample "
        "result overstates future performance (Bailey et al., 2014; Harvey et al., 2016), and model selection on a finite sample is itself "
        "a source of overfitting (Cawley & Talbot, 2010); Arnott et al. (2019) translate this into a backtesting protocol. Second, return "
        "predictability is non-stationary: anomaly returns decline after publication (McLean & Pontiff, 2016), many fail replication "
        "(Hou et al., 2020), and markets alternate between regimes with different risk–return characteristics (Ang & Timmermann, 2012; "
        "Lo, 2004). In machine-learning terms the test distribution differs from the training distribution (dataset shift; "
        "Quiñonero-Candela et al., 2008). Third, means are estimated far less precisely than second moments (Merton, 1980), so "
        "portfolios that rely on estimated means are fragile (Chopra & Ziemba, 1993), equal weighting is hard to beat (DeMiguel et al., "
        "2009), and risk-based constructions are comparatively robust (Jagannathan & Ma, 2003). These results suggest the testable "
        "prediction that risk surfaces over factor weights should transfer across regimes while return surfaces should not.",
    ],
    "Factor timing and dynamic factor allocation": [
        "A related literature asks whether the weights on factors should vary over time. Haddad et al. (2020) show that market-neutral "
        "equity factors are predictable and that exploiting this predictability improves on static factor investing, whereas "
        "Asness et al. (2017) argue that contrarian timing based on value spreads is deceptively difficult. Recent work extends timing "
        "to many factors and predictors: Kagkadis et al. (2024) time factor portfolios with the characteristics of the portfolios "
        "themselves, Lehnherr et al. (2025) discipline high-dimensional timing with shrinkage and still report sizable gains, Cotturo "
        "et al. (2026) find that multitask deep networks with economic restrictions outperform timing benchmarks, and Krogh (2026) "
        "lets the effect of predictors on returns depend on the macroeconomic state, finding that interaction terms add out-of-sample "
        "predictive content for factor returns but do not beat a linear benchmark once portfolios are formed from real-time forecasts. Factor momentum (Gupta & Kelly, 2019; Ehsani & Linnainmaa, 2022) is a simple "
        "unconditional form of timing. Our setting differs in three respects. The surrogates studied here are *unconditional*: they map "
        "static, long-only weights on concept portfolios to back-tested performance in one regime, with no state variables. The "
        "horizon is a five-year regime rather than a month or a quarter. And the object chosen is one weight vector for the whole "
        "next regime. Our results therefore concern what an unconditional weight surface carries from one regime to the next; they do "
        "not test, and do not contradict, conditional timing with predictors.",
    ],
    "Bayesian non-parametric surrogates and uncertainty": [
        "BART represents a regression function as a sum of small regularised trees and delivers a full posterior by Markov chain Monte "
        "Carlo (Chipman et al., 2010; Kapelner & Bleich, 2016; Hill et al., 2020). Gaussian processes provide closed-form predictive "
        "distributions under a smoothness prior (Rasmussen & Williams, 2006). For decision support, the attraction of both is their "
        "uncertainty quantification, which should be assessed with coverage and proper scoring rules (Gneiting & Raftery, 2007) rather "
        "than point accuracy alone. Whether posterior intervals learned in one regime remain valid in the next has, to our knowledge, not been "
        "examined for factor-weight surfaces.",
    ],
}

HYPOTHESES = [
    "**H1 (interpolation).** Within a regime, flexible surrogates predict the performance of untried weight vectors with positive "
    "out-of-sample skill (Q² > 0) for return and risk indicators, and their accuracy is substantially lower than in-sample "
    "fit metrics suggest.",
    "**H2 (transfer asymmetry).** Across consecutive regimes, the ranking of weight vectors by *risk* indicators persists "
    "(positive rank correlation), whereas the ranking by *return* indicators does not; no surrogate transfers return rankings "
    "materially better than the raw back-test.",
    "**H3 (calibration).** Posterior predictive intervals are close to nominal coverage within a regime but under-cover across regimes.",
    "**H4 (decisions).** Surrogate-chosen weights that target return do not outperform equal weights out of sample, whereas "
    "surrogate-chosen weights that target low risk deliver lower realised risk than equal weights.",
]
