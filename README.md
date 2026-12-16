# Do learned factor-weight surfaces survive regime change?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25269368.svg)](https://doi.org/10.5281/zenodo.25269368)

Replication package for the paper *Do learned factor-weight surfaces survive regime change? A Bayesian and machine-learning re-evaluation of mixture-designed stock selection*.

**Authors:**
- Ansh Jerath, Department of Information Technology, Vellore Institute of Technology
- Pallavi Mishra (corresponding author), Department of Mathematics, School of Advanced Sciences, Vellore Institute of Technology

## Contents

| Path | What it is |
|---|---|
| `research/src/wss/` | Python package: data loading, mixture designs, the surrogate models (including a NumPy BART sampler, validated against stochtree), metrics and statistical tests |
| `research/scripts/` | Experiment, analysis and figure scripts |
| `research/results/` | Raw out-of-fold and cross-regime predictions, result tables and test statistics |
| `research/figures/` | All figures (PNG, 300 dpi, and PDF) |
| `research/manuscript/` | Script that generates the paper (Word and LaTeX) from the text modules and the result files, plus the reference list and its Crossref verification log |
| `research/data/raw/` | Input data with checksums (see below) |
| `research/tests/` | Tests of the BART sampler and of the core utilities |

## Reproducing the results

See [`research/README.md`](research/README.md) for the environment (Python 3.11, `research/requirements.txt`), the order in which to run the scripts and the expected run times. Every number, table and figure in the paper is read from `research/results/` by `research/manuscript/build_manuscript.py`.

## Data

- **UCI Stock Portfolio Performance data set**:
  - Source: I.-C. Yeh (2015), UCI Machine Learning Repository, <https://doi.org/10.24432/C5SC7G>, licensed under CC BY 4.0.
  - It is redistributed here unchanged.
  - Its SHA-256 checksum is verified on every load.
- **Kenneth R. French Data Library**:
  - Source: <https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html>, files built from the 202610 CRSP database and downloaded on 9 December 2026.
  - The exact files used are included in `research/data/raw/french/` with their SHA-256 checksums.
  - The library is revised periodically, so newer downloads may differ slightly.

## Building the paper

The manuscript is not stored in this repository; it is generated from the text modules and the result files:

```
python research/manuscript/build_frl.py          # Finance Research Letters version and its Internet Appendix
python research/manuscript/build_manuscript.py   # extended version
```

Both write Word and PDF files (PDF via pdflatex, Elsevier elsarticle class included) to `deliverables/`.

## How to cite

If you use this code or its results, please cite the paper and this replication package. The archived version 1.0.0 has the DOI [10.5281/zenodo.25269368](https://doi.org/10.5281/zenodo.25269368). Citation metadata is in `CITATION.cff`, so GitHub's "Cite this repository" button gives a formatted reference.

## Licence

The code is released under the MIT licence (see `LICENSE`). The input data keep their own terms: the UCI data set is licensed under CC BY 4.0, and the Kenneth R. French Data Library files are subject to the library's terms of use.
