"""Evaluation metrics and statistical tests."""
from __future__ import annotations

import numpy as np
from scipy import stats


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def q2(y, p, ref_mean=None):
    """Predictive R^2 (Q^2 = 1 - PRESS/SST). With ref_mean=None the SST uses the mean of y."""
    y, p = np.asarray(y), np.asarray(p)
    m = y.mean() if ref_mean is None else ref_mean
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - m) ** 2))


def shape_r2(y, p):
    """R^2 after removing the level (mean) of both series: how well the *shape* of the
    response surface is predicted, irrespective of a regime-wide level shift."""
    y, p = np.asarray(y), np.asarray(p)
    return q2(y - y.mean(), p - p.mean(), 0.0)


def spearman(y, p):
    if np.ptp(p) < 1e-12 or np.ptp(y) < 1e-12:
        return 0.0
    return float(stats.spearmanr(y, p)[0])


def coverage(y, lo, hi):
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))


def interval_score(y, lo, hi, level=0.9):
    """Gneiting & Raftery (2007) interval score (lower is better)."""
    a = 1 - level
    y = np.asarray(y)
    return float(np.mean((hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)))


# ------------------------------------------------------------------ tests
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def friedman_nemenyi(score_matrix: np.ndarray, higher_is_better=True):
    """score_matrix: (n_tasks, k_models). Returns Friedman chi2, p, average ranks, Nemenyi CD (alpha=.05)."""
    S = np.asarray(score_matrix, float)
    n, k = S.shape
    ranks = stats.rankdata(-S if higher_is_better else S, axis=1)
    chi2, p = stats.friedmanchisquare(*S.T)
    cd = NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n))
    return float(chi2), float(p), ranks.mean(0), float(cd)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def corrected_resampled_t(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for r x K-fold CV score differences."""
    d = np.asarray(diffs, float)
    J = d.size
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), J - 1)
    return float(t), float(p)


def sharpe(r, periods_per_year=12):
    r = np.asarray(r, float)
    return float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(periods_per_year))


def block_bootstrap_sharpe_diff(ra, rb, n_boot=5000, block=12, seed=0, periods_per_year=12):
    """Circular block bootstrap of the difference in annualised Sharpe ratios (excess returns).
    Returns (diff, two-sided p-value, 95% CI). Paired resampling preserves cross-correlation."""
    ra, rb = np.asarray(ra, float), np.asarray(rb, float)
    T = ra.size
    rng = np.random.default_rng(seed)
    obs = sharpe(ra, periods_per_year) - sharpe(rb, periods_per_year)
    nb = int(np.ceil(T / block))
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, T, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        diffs[b] = sharpe(ra[idx], periods_per_year) - sharpe(rb[idx], periods_per_year)
    centred = diffs - diffs.mean()
    p = float(np.mean(np.abs(centred) >= abs(obs)))
    return float(obs), p, (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)))
