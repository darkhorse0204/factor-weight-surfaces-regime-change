"""Data and methodology sections. Items are ('p', text) | ('eq', latex) | ('h2'/'h3', heading) | ('bullets', [..])."""

DATA = [
    ("h2", "4.1 The UCI mixture-design data set"),
    ("p", "The first data set is the *Stock Portfolio Performance* data set (Yeh, 2015; Liu & Yeh, 2017; CC BY 4.0). Six stock-picking "
          "concepts are combined in a weighted-scoring rule: large book-to-price (B/P), large return on equity (ROE), large sales-to-price "
          "(S/P), large return in the previous quarter (RET), large market value (MV) and small systematic risk (SR). The 63 weight vectors "
          "form a simplex-centroid design (Scheffé, 1963): the 6 vertices (single-concept portfolios), the 15 binary blends with weights 1/2, "
          "the 20 ternary blends with weights 1/3, the 15 quaternary blends, the 6 quinary blends and the overall centroid with weights 1/6, "
          "which is the equal-weight rule. Each weighting was back-tested by the data creators on US stocks from the S&P Compustat database, holding "
          "the 10% of stocks with the highest weighted score and rebalancing quarterly, in four consecutive five-year periods, P1 = 1990Q4–1995Q3, P2 = 1995Q4–2000Q3, P3 = 2000Q4–2005Q3 and P4 = 2005Q4–2010Q3 (20 "
          "quarters each), plus an overlapping 20-year sheet. Six indicators are recorded per weighting and period: annual return, excess "
          "return, systematic risk, total risk, absolute win rate (share of quarters with positive return) and relative win rate (share of "
          "quarters beating the market); Table ⟨table_data⟩ summarises them."),
    ("p", "Three data-handling decisions matter. (i) The workbook stores rounded weights (0.167, 0.333, …); we replace them with the exact design "
          "values 1/k (largest change 3.3 × 10^{−4}). (ii) The workbook also contains normalised responses; we verified that they are per-sheet "
          "min–max scalings to [0.2, 0.8] (maximum discrepancy below 2 × 10^{−15}), which Liu and Yeh (2017) applied to keep "
          "neural-network outputs away from the saturated regions of the sigmoid. Because the scaling uses each sheet's own extremes it "
          "leaks test-fold information under cross-validation and makes errors incomparable across periods, so all models are fitted to "
          "raw responses; normalised-scale errors are reported only for the negative controls, which use the normalised responses "
          "distributed with the data. (iii) Because the design "
          "points are identical in every period, a surface fitted in one period can be evaluated point by point in another."),
    ("h2", "4.2 An external laboratory from the Kenneth R. French Data Library"),
    ("p", "To test the findings on more regimes we built a second, fully reproducible data set. Each concept is represented by a published "
          "long-only, value-weighted portfolio of US stocks from the Kenneth R. French Data Library (French, 2026; CRSP vintage 2026-10): "
          "the top book-to-market quintile (B/P), the top operating-profitability quintile (ROE), the top cash-flow-to-price quintile (proxy "
          "for S/P, which is not provided), the top prior-return decile (months t−12 to t−2; RET), the top market-equity quintile (MV) and "
          "the bottom pre-ranking-beta quintile (SR). For a weight vector **w** the portfolio return in month *t* is"),
    ("eq", r"r_{t}(\mathbf{w})=\sum_{i=1}^{6} w_{i}\, r_{i,t},\qquad \mathbf{w}\in\Delta^{5}=\left\{\mathbf{w}:w_{i}\ge 0,\ \sum_{i} w_{i}=1\right\}"),
    ("p", "This is a *portfolio-mixing* construction, whereas Liu and Yeh (2017) *integrate* the concepts at the stock level; the laboratory is "
          "therefore a deliberately different construction of the same decision problem, and agreement between the two data sets cannot "
          "be an artefact of one construction. The sample (July 1963–June 2023) is split into twelve non-overlapping 60-month regimes "
          "B01–B12. Within each regime, monthly returns are compounded into 20 quarterly returns and the six UCI-style indicators are "
          "computed for each of the 63 design weightings: the annualised geometric return, the quarterly CAPM alpha and beta, "
          "defined as in Yeh and Liu (2020), from"),
    ("eq", r"R_{q}-R_{f,q}=\alpha+\beta\left(R_{m,q}-R_{f,q}\right)+e_{q},\qquad q=1,\dots,20"),
    ("p", "the standard deviation of quarterly returns, and the shares of quarters with positive return and with return above the market. "
          "We add the annualised Sharpe ratio of monthly excess returns as a seventh, decision-oriented indicator. The twelve regimes end "
          "in June 2023 so that every regime is complete; the walk-forward test (Section 5.3) uses all monthly data available in the "
          "library, with the first 60-month estimation window starting in July 1963 and the last return in October 2026."),
]

METHODS = [
    ("h2", "5.1 Problem formulation"),
    ("p", "Fig. ⟨fig1_study_design⟩ summarises the study design. Let **w** ∈ Δ^{5} be the vector of concept weights and *y*_{r}(**w**, τ) the value of indicator *r* realised by the weighting **w** "
          "in regime τ. A surrogate is an estimate of *f*_{r,τ}(**w**) = E[*y*_{r}(**w**, τ)] learned from the design D = {**w**_{1}, …, **w**_{63}} in regime τ. "
          "An investor who chooses weights at the end of regime τ for regime τ + 1 applies the decision rule"),
    ("eq", r"\hat{\mathbf{w}}^{*}_{\tau}=\mathrm{arg\,max}_{\mathbf{w}\in\mathcal{C}}\ s\,\hat{f}_{r,\tau}(\mathbf{w}),\qquad s\in\{+1,-1\}"),
    ("p", "where s = +1 for indicators to be maximised (returns, alpha, win rates, return-to-risk) and s = −1 for risk indicators, and C is the "
          "candidate set: the 63 design points for the UCI data, where realised outcomes are known only at those points, and additionally a "
          "{6, 10} simplex lattice of 3,003 weightings in the French walk-forward test, where any weighting can be evaluated exactly. The "
          "quality of the decision depends on how well f̂_{r,τ} ranks weightings under f_{r,τ+1}, not under f_{r,τ}."),
    ("h2", "5.2 Surrogate models"),
    ("p", "*Scheffé mixture polynomials.* Because the weights sum to one, the intercept is absorbed into the linear blending terms (Scheffé, 1958; "
          "Cornell, 2002). We fit the linear (6 parameters) and quadratic (21 parameters) models by ordinary least squares, and the special "
          "cubic model (41 parameters) by ridge regression with the penalty chosen by efficient leave-one-out cross-validation:"),
    ("eq", r"E[y]=\sum_{i}\beta_{i}w_{i}+\sum_{i<j}\beta_{ij}w_{i}w_{j}+\sum_{i<j<k}\beta_{ijk}w_{i}w_{j}w_{k}"),
    ("p", "OLS prediction intervals use the Student-t quantile with the residual degrees of freedom."),
    ("p", "*Bayesian additive regression trees.* BART models the response as a sum of m regression trees (Chipman et al., 2010):"),
    ("eq", r"y=\sum_{j=1}^{m}g\left(\mathbf{w};T_{j},M_{j}\right)+\varepsilon,\qquad \varepsilon\sim N\left(0,\sigma^{2}\right)"),
    ("p", "with the regularising priors P(node at depth d splits) = α(1 + d)^{−β}, α = 0.95, β = 2; leaf values μ ~ N(0, σ_{μ}^{2}) with "
          "σ_{μ} = 0.5/(k√m), k = 2, after rescaling y to [−0.5, 0.5]; and σ^{2} ~ νλ/χ^{2}_{ν} with ν = 3 and λ set so that "
          "P(σ < σ̂) = 0.90, where σ̂ is the residual standard deviation of a linear fit. Splitting rules are drawn uniformly over predictors "
          "with at least two distinct values in the node and over the node's distinct values. The posterior is explored by Bayesian backfitting "
          "with grow, prune and change proposals (probabilities 2.5/9, 2.5/9 and 4/9) and the transition ratios of Kapelner and Bleich (2016); "
          "leaf values are drawn from their Gaussian full conditionals and σ^{2} from its inverse-gamma full conditional. We use m = 50 trees, "
          "1,000 burn-in and 1,000 retained iterations; 90% predictive intervals are quantiles of posterior draws of f plus Gaussian noise. "
          "Because the available Python BART package (PyMC-BART) could not be run efficiently in our computing environment, we implemented the sampler in NumPy and verified it in three ways "
          "(Appendix A): with the likelihood switched off the sampler reproduces the tree prior exactly (deviations ≤ 0.006 in the "
          "probabilities of 1–4 leaves); on the Friedman #1 benchmark it recovers the regression function substantially better than "
          "a random forest and a linear model; and on all 108 within-regime tasks and two common benchmarks it gives the same "
          "predictions and predictive intervals as stochtree, an established C++ BART library (Herren et al., 2025), run with the "
          "same priors."),
    ("p", "*Gaussian process.* A zero-mean GP with an anisotropic squared-exponential kernel plus white noise,"),
    ("eq", r"k\left(\mathbf{w},\mathbf{w}'\right)=c^{2}\exp\left(-\frac{1}{2}\sum_{i=1}^{6}\frac{\left(w_{i}-w'_{i}\right)^{2}}{\ell_{i}^{2}}\right)+\sigma_{n}^{2}\,\delta_{\mathbf{w}\mathbf{w}'}"),
    ("p", "with hyper-parameters fitted by maximising the marginal likelihood (five random restarts) on standardised responses (Rasmussen & "
          "Williams, 2006). Predictive intervals include the fitted noise variance."),
    ("p", "*Other learners.* A random forest (500 trees; Breiman, 2001); ε-support vector regression with an RBF kernel (Smola & Schölkopf, "
          "2004), with C, γ and ε tuned over a 4 × 4 × 3 grid; and a feed-forward neural network (one hidden layer of 4, 8 or 16 units, L2 "
          "penalty 10^{−3}, 10^{−1} or 1, L-BFGS training on standardised inputs and outputs), the multilayer-perceptron class used by Liu and Yeh "
          "(2017). The final network prediction averages five initialisations. All tuning uses an inner five-fold cross-validation that "
          "sees only the outer training fold (nested CV). A constant (training-mean) predictor is the null model."),
    ("h2", "5.3 Evaluation protocols"),
    ("p", "*E1 Within-regime interpolation.* Within each of the four UCI periods (and, for comparison, the overlapping 20-year sheet), each "
          "indicator is predicted by four repetitions of shuffled five-fold cross-validation; the twelve French regimes use one repetition "
          "to bound computation. Accuracy is summarised by the predictive coefficient of determination"),
    ("eq", r"Q^{2}=1-\frac{\sum_{k}\left(y_{k}-\hat{y}_{-k}\right)^{2}}{\sum_{k}\left(y_{k}-\bar{y}\right)^{2}}"),
    ("p", "where ŷ_{−k} is the out-of-fold prediction, by RMSE and by "
          "Spearman's rank correlation ρ, which is what matters for choosing weights."),
    ("p", "*E2 Cross-regime transfer.* Each model is fitted to all 63 points of regime τ and used to predict the 63 outcomes of regime τ + 1 "
          "(three forward transitions for UCI, eleven for French; for UCI we also report pooled expanding windows and all twelve ordered "
          "pairs). Because regime-wide level shifts (for example, a bull versus a bear market) are irrelevant for choosing *among* weightings, "
          "we report the rank correlation ρ and the level-free shape coefficient"),
    ("eq", r"R^{2}_{\mathrm{shape}}=1-\frac{\sum_{k}\left[\left(y_{k}-\bar{y}\right)-\left(\hat{y}_{k}-\bar{\hat{y}}\right)\right]^{2}}{\sum_{k}\left(y_{k}-\bar{y}\right)^{2}}"),
    ("p", "which is negative when the de-meaned predicted surface is a worse description of the next regime than a flat surface. The "
          "benchmark is *persistence*, which predicts each weighting's next-regime outcome by its own observed outcome in the training "
          "regime (no model at all); a surrogate adds value only if it transfers better than persistence, for instance by smoothing noise."),
    ("p", "*E3 Uncertainty.* For models with predictive distributions (BART, GP, Scheffé OLS, null) we record the empirical coverage of "
          "nominal 90% intervals within regimes (E1) and across regimes (E2), and the interval score (Gneiting & Raftery, 2007), which "
          "adds to the interval width a penalty of 2/α times the distance by which an outcome falls outside the interval (α = 0.1). "
          "We divide it by the cross-sectional standard deviation of the outcome in the evaluated regime, so that scores are "
          "comparable across indicators and regimes (lower is better)."),
    ("p", "*E4 Decisions.* For six objectives — maximise annual return, alpha, relative win rate, or return per unit of total risk, and "
          "minimise total or systematic risk — each model selects the design point with the best predicted value in regime τ. We record the "
          "realised percentile of that point among the 63 weightings in regime τ + 1 (1 = best), its standardised regret (shortfall "
          "relative to the ex-post best design point, divided by the cross-sectional standard deviation of the objective in regime τ + 1) "
          "and its gain over the equal-weight centroid (EW). In the French data we additionally run an annual walk-forward test: on 59 "
          "rebalancing dates, every July from 1968 to 2026, the 63 design points are back-tested on the previous 60 months, surrogates "
          "(Scheffé-Q, GP, BART) are fitted to the Sharpe ratio or to total risk, and the predicted optimum over the 3,003-point lattice "
          "becomes the target mix until the next July. The portfolio is reset to the target weights at the start of every month "
          "(constant mix), so trades arise both from the annual change of targets and from the monthly reset of drifted weights. The "
          "out-of-sample period runs from July 1968 to October 2026 (700 months); the last holding period covers the four months from "
          "July to October 2026. Monthly returns are compared with EW, with the best back-tested design point and with long-only "
          "mean–variance maximum-Sharpe and minimum-variance portfolios estimated on the same 60 months. Turnover is measured across "
          "the six concept portfolios as one-way traded value, ½Σ|Δw|, and net returns deduct proportional costs of 10, 25 or 50 basis "
          "points per side, charged on the two-way traded value Σ|Δw| (buys plus sells, twice the one-way turnover); trading inside the concept portfolios is not included. To check that the results are not driven by "
          "single-concept corner solutions, we repeat the decisions and the walk-forward test with every weight capped at 0.5, and we "
          "add gradient-boosted trees (LightGBM, nested tuning) to E1 and E2 as a further learner."),
    ("h2", "5.4 Statistical inference"),
    ("p", "Models are compared across the 24 UCI tasks (4 periods × 6 indicators) and the 84 French tasks (12 regimes × 7 indicators) "
          "with the Friedman test and Nemenyi critical differences (Demšar, 2006); BART is compared with each alternative by Wilcoxon "
          "signed-rank tests with Holm adjustment. Within each UCI task, BART and the neural network are compared with the Nadeau–Bengio "
          "corrected resampled t-test (Nadeau & Bengio, 2003), which accounts for the overlap between cross-validation training sets. Rank "
          "persistence across the eleven French transitions is tested with one-sample Wilcoxon and t tests. Walk-forward Sharpe-ratio "
          "differences against EW are tested with a paired circular block bootstrap (12-month blocks, 4,000 resamples), in the spirit "
          "of Ledoit and Wolf (2008) and Politis and Romano (1994); volatility ratios are tested in the same way."),
    ("p", "These task-level tests treat tasks as independent, which they are not: the indicators of one regime are computed from the "
          "same returns, and consecutive transitions share a regime. We therefore add dependence-aware inference. Within-regime "
          "differences between models are first averaged over the indicators of each regime and then resampled across regimes (4 UCI "
          "periods, 12 French regimes). For the eleven French transitions, confidence intervals of mean rank correlations, of "
          "surrogate-minus-persistence differences and of decision gains come from a circular block bootstrap with blocks of three "
          "transitions (20,000 resamples). Because failing to reject a difference does not establish equivalence, the claim that a "
          "surrogate transfers no better than persistence is tested with two one-sided tests: a surrogate is declared equivalent when "
          "the 90% confidence interval of its mean difference in rank correlation, averaged over the return-type (or risk-type) "
          "indicators of each transition, lies inside ±0.05. This margin is small relative to the difference of about 0.7 between risk and return persistence "
          "that H2 concerns, but it was chosen post hoc, after the primary comparisons, so the equivalence results are exploratory "
          "and complement rather than replace H1–H4. We therefore report how they depend on the margin (±0.025, ±0.05 and ±0.10) and "
          "on the inference scheme: blocks of two, three and four transitions, leave-one-transition-out, and a t interval over the six "
          "transitions that share no regime (B01→B02, B03→B04, …, B11→B12). Resampling cannot create independent information, which "
          "is why the last scheme is included. The same caution applies within regimes: with four UCI periods no sign test can reach "
          "p < 0.125, so the UCI comparison is descriptive and the twelve French regimes carry the inference."),
    ("h2", "5.5 Negative controls"),
    ("p", "To determine what in-sample error figures can and cannot show on this problem, we (i) fit each model to the 63 normalised outcomes "
          "of the 20-year sheet and score it on the same data, replicating an in-sample protocol; (ii) repeat this after randomly permuting "
          "the outcomes, which destroys any relation with the weights; (iii) evaluate the permuted outcomes by five-fold cross-validation; "
          "and (iv) fit and score in-sample on 1,000 i.i.d. uniform inputs and outputs, i.e. pure random numbers. A meaningful "
          "evaluation protocol must return no skill in (ii)–(iv)."),
    ("h2", "5.6 Implementation and reproducibility"),
    ("p", "All code is written in Python 3.11 (NumPy, SciPy, scikit-learn, pandas) and organised as a package with one fit-and-predict "
          "interface for all models, so that every model passes through identical evaluation code. Every random number generator is seeded; "
          "raw input files are verified by SHA-256 checksums; all out-of-fold and cross-regime predictions are stored, and every number in "
          "this paper is produced by scripts from those files. Approximately 13,000 model fits were run on a 12-thread laptop CPU. "
          "The complete package (code, data, results, figures and the script that generates this manuscript) is available as described "
          "in the data and code availability statement."),
]
