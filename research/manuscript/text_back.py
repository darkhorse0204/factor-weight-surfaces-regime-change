"""Limitations, future research, declarations and appendix text."""

LIMITATIONS = [
    "*Construct validity of the UCI indicators.* The UCI back-tests were produced by the data creators, who fixed the stock universe, "
    "the selection rule and the treatment of delisted firms; these choices cannot be varied with the public data. We use the indicators "
    "as distributed (Yeh, 2015), with excess return and systematic risk defined as in Liu and Yeh (2017) and Yeh and Liu (2020), and avoid conclusions that "
    "depend on their units. The French laboratory, whose construction is fully specified, guards against this.",
    "*Mixing versus integration.* The French laboratory mixes six published characteristic portfolios, whereas weighted scoring "
    "integrates the concepts at the stock level; integration creates interactions (Bender & Wang, 2016; Fitzgibbons et al., 2017) that "
    "mixing cannot. Some concept proxies are also imperfect (operating profitability for ROE, cash-flow-to-price for sales-to-price, "
    "12–2-month momentum for prior-quarter return). Agreement between two different constructions strengthens the conclusions, but "
    "they are restricted to the evaluated framework: unconditional weight surfaces over concept portfolios. The French results "
    "should not be read as estimates for any specific scoring product, and a firm-level replication with integrated scoring is the "
    "most valuable extension.",
    "*Few regimes.* The UCI data contain four regimes (three forward transitions), so UCI-only decision statistics are descriptive. The "
    "French data add eleven transitions, but five-year regimes are an arbitrary partition; we therefore report 3-, 5- and 10-year "
    "partitions and value- versus equal-weighted portfolios as robustness checks, and the ten-year partition has only five transitions.",
    "*Scope and costs.* Both data sets are US equities. Trading costs are charged on turnover across the six concept portfolios, "
    "but trading inside those portfolios, market impact, taxes and capacity are not modelled; because momentum portfolios turn over "
    "the most, these omissions favour the return-seeking rules. Results for other markets, rebalancing frequencies and larger designs "
    "(for example, simplex-lattice designs with more interior points) may differ.",
    "*Model and implementation choices.* We use a single, well-tested configuration per learner with nested tuning; a broader search "
    "could change individual rankings, although not the transfer findings, because persistence, which uses no model at all, is the "
    "binding benchmark there; adding gradient-boosted trees (Section 6.6) leaves both findings unchanged. The BART sampler is our own implementation; its correctness checks, its agreement with an established "
    "implementation (stochtree), convergence diagnostics for every task and its sensitivity to the number of trees are reported in "
    "Appendix A.",
    "*Researcher degrees of freedom.* The study was not pre-registered. The UCI data were explored descriptively before the hypotheses "
    "were written, and the French rank-persistence statistics were inspected while the laboratory was being built. We mitigate this by "
    "fixing every protocol before running the model comparisons, reporting all models, indicators, regimes and objectives rather than "
    "a selection, publishing all raw predictions, and using multiplicity-adjusted tests where several comparisons share a claim.",
]

FUTURE = [
    "Hierarchical (multi-regime) surrogates that pool information across regimes and propagate between-regime uncertainty into the "
    "predictive intervals, for example BART or Gaussian-process models with regime random effects.",
    "Risk-budgeting applications in which the surrogate is used only for the transferable part of the problem (risk, beta, drawdown) "
    "while the return side is set by a robust rule such as 1/N or shrinkage toward it.",
    "Firm-level replications with integrated scoring, transaction costs and non-US markets, using larger or sequential (adaptive) mixture designs.",
    "Formal regime-conditioning, i.e., letting the surrogate depend on observable state variables (volatility, valuation spreads) and "
    "testing whether conditional surfaces transfer better than unconditional ones.",
]

DATA_AVAIL = ("The UCI Stock Portfolio Performance data set is publicly available under a CC BY 4.0 licence (https://doi.org/10.24432/C5SC7G). "
              "Kenneth R. French Data Library files are publicly available at https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html; "
              "the exact files used (CRSP vintage 2026-10) are identified by SHA-256 checksums in the replication package.")
REPO_URL = "https://github.com/darkhorse0204/factor-weight-surfaces-regime-change"
ZENODO_DOI = "10.5281/zenodo.25269368"   # version DOI of release v1.0.0 (concept DOI, all versions: 10.5281/zenodo.25269367)
CODE_AVAIL = ("All code, input data with checksums, raw predictions, result tables, figures and the scripts that generate this "
              f"manuscript are available at {REPO_URL}" + (f" and are archived at Zenodo (Jerath & Mishra, 2026), "
                                                              f"https://doi.org/{ZENODO_DOI}." if ZENODO_DOI else "."))
CODE_AVAIL_BLIND = ("All code, raw predictions, result tables, figures and the script that generates this manuscript are available "
                    "in an anonymised replication repository: [anonymised link to be inserted at submission].")
FUNDING = ("This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors.")
COMPETING = ("The authors declare that they have no known competing financial interests or personal relationships that "
             "could have appeared to influence the work reported in this paper.")
CREDIT = ("**Ansh Jerath:** Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Visualization, "
          "Writing – original draft. **Pallavi Mishra:** Conceptualization, Methodology, Validation, Supervision, Project administration, "
          "Writing – review & editing.")

APPENDIX_A_INTRO = (
    "The sampler follows Chipman et al. (2010) with the proposal mechanism and Metropolis–Hastings ratios of Kapelner and Bleich (2016). "
    "For a grow move at leaf η of depth d the log acceptance ratio is the sum of three terms: the transition ratio "
    "log[P(prune)/P(grow)] + log b − log w₂′, where b is the number of leaves and w₂′ the number of internal nodes with two leaf children "
    "after the move; the prior ratio log p_{η} + log(1 − p_{L}) + log(1 − p_{R}) − log(1 − p_{η}), where p = α(1 + d)^{−β} or 0 for nodes "
    "without an admissible rule; and the marginal-likelihood ratio of the affected leaves with leaf means integrated out. The probabilities "
    "of the splitting rule appear in both the proposal and the prior and cancel. Prune moves use the reciprocal ratio; change moves reassign "
    "the rule of a node with two leaf children, so only the children's split probabilities and likelihoods change.")
