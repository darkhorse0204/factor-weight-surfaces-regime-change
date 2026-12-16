# Reproducible research package: learned factor-weight surfaces across market regimes

This folder holds everything needed to reproduce every number, table and figure in the revised manuscript.

## Layout

```
research/
├── data/raw/uci/              UCI "Stock Portfolio Performance" workbook (CC BY 4.0, DOI 10.24432/C5SC7G)
├── data/raw/french/           Kenneth R. French Data Library CSVs (CRSP 202610 vintage) + SHA256SUMS.txt
├── src/wss/
│   ├── bart.py                Bayesian Additive Regression Trees (Chipman et al. 2010), NumPy implementation
│   ├── data.py                loaders with checksum verification; exact simplex-centroid weights
│   ├── design.py              simplex-centroid / simplex-lattice designs, Scheffé polynomial bases
│   ├── models.py              9 surrogate models behind one fit_predict() interface (nested tuning)
│   ├── metrics.py             Q², RMSE, Spearman, shape-R², coverage, interval score, Friedman/Nemenyi,
│   │                          Holm, Nadeau–Bengio corrected t, block-bootstrap Sharpe-difference test
│   ├── transfer.py            cross-regime transfer and decision-level evaluation
│   └── french.py              French-library "concept portfolio" laboratory (UCI-style indicators)
├── scripts/
│   ├── run_uci.py             within | cross | control experiments on the UCI data
│   ├── run_french.py          within | cross | rolling experiments on the French data
│   ├── analyze_uci.py         tables + statistics  -> results/tables, results/stats_uci.json
│   ├── analyze_french.py      tables + statistics  -> results/tables, results/stats_fr.json
│   └── make_figures.py        all figures          -> figures/*.png|pdf
├── tests/test_bart_prior.py   BART correctness: with the likelihood switched off, the sampler must
│                              reproduce the tree prior (passes to within 0.006 in every probability)
├── results/                   raw out-of-fold predictions (CSV) + summary tables + JSON statistics
├── figures/                   publication figures
├── manuscript/                manuscript generator, reference list, Crossref verification log
└── logs/                      run logs
```

## Environment

- Python 3.11.9 (Windows 11; also expected to run unchanged on Linux and macOS). Exact versions are in `requirements.txt`.
- No GPU required. Wall-clock on a 12-thread laptop CPU with 11 workers:

| Step | Time |
|---|---|
| UCI within-period CV (5,400 fits) | 26 min |
| UCI cross-period fits | 6 min |
| UCI controls | 8 min |
| French within-block CV (3,780 fits) | 17 min |
| French cross-block fits | 3.5 min |
| French walk-forward backtest | 4.4 min |
| BART diagnostics | ≈ 5 min |

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Linux/macOS: .venv/bin/python
```

## Reproduce everything

```bash
python tests/test_bart_prior.py            # sampler correctness check
python tests/test_core.py                  # design / data / metric unit tests
python scripts/run_uci.py cross   --jobs 11
python scripts/run_uci.py within  --jobs 11
python scripts/run_uci.py control --jobs 11
python scripts/run_french.py cross   --jobs 11
python scripts/run_french.py within  --jobs 11
python scripts/run_french.py rolling --jobs 11
python scripts/bart_diagnostics.py         # 4-chain split-R-hat, tree-count sensitivity
python scripts/robust_windows.py           # 3/5/10-year regimes, VW vs EW concept portfolios
python scripts/analyze_uci.py
python scripts/analyze_french.py
python scripts/robust_inference.py         # bootstrap block length, Holm-adjusted decisions
python scripts/make_figures.py
python manuscript/verify_references.py     # re-checks every DOI against Crossref
# analyses added at review (robustness learner, weight cap, costs, dependence-aware inference, interval score, regret)
python scripts/run_uci.py within  --jobs 11 --models GBDT --tag gbdt
python scripts/run_uci.py cross   --jobs 11 --models GBDT --tag gbdt
python scripts/run_french.py within --jobs 11 --models GBDT --tag gbdt
python scripts/run_french.py cross  --jobs 11 --models GBDT --tag gbdt
python scripts/run_french.py rolling --jobs 11 --cap 0.5 --tag cap50
python scripts/analyze_revision.py          # -> results/tables/rev_*.csv, results/stats_rev.json
python scripts/bart_validation.py           # BART vs stochtree on all 108 tasks + benchmarks; 4-chain R-hat on every task
python manuscript/build_manuscript.py       # writes the .docx and the .tex (compiled to PDF with pdflatex/MiKTeX)
python manuscript/build_manuscript.py --blind   # anonymised version for double-blind review
python manuscript/build_frl.py               # Finance Research Letters package: letter, blinded letter, Internet Appendix
```

**Randomness.** All randomness is seeded:
- CV split seeds equal the repeat index.
- Model seeds are a deterministic function of (repeat, fold) or fixed constants (see the scripts).
- The BART sampler uses `numpy.random.default_rng(seed)`.

Re-running produces identical files on the same platform and library versions. Floating-point summation order can differ across BLAS builds, which may change the last digits.

## Data provenance and integrity

- **UCI workbook.** SHA-256 `c943fcfa…0021`, checked on every load. The workbook stores rounded weights (0.167, 0.333, …), which are replaced by the exact simplex-centroid values 1/k (maximum change 3.3×10⁻⁴).
- **Normalised responses.** The workbook's normalised responses are per-sheet min-max scalings to [0.2, 0.8] (verified exactly). They are **not** used for modelling because they leak each sheet's range. All modelling uses the raw responses, and normalised-scale RMSEs are only reported for comparison with the original draft.
- **French CSVs.** Downloaded 9 December 2026; checksums are in `data/raw/french/SHA256SUMS.txt`. The library is revised periodically, so later downloads may differ slightly.

## What is simulated and what is real

- **UCI responses.** Historical back-tests by the data creators (Liu & Yeh 2017) on US stocks, 1990–2010.
- **French-laboratory responses.** Computed here from the historical monthly returns of published long-only characteristic-sorted portfolios.
- **Pure-noise controls.** The only synthetic data are the negative controls (permuted targets and i.i.d. uniform noise), which are labelled as such everywhere.
