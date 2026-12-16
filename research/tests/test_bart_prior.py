"""Correctness check: with the likelihood switched off, the MCMC must sample the tree prior.

The distribution of the number of leaves per tree produced by the sampler is compared
with a direct (forward) simulation from the Chipman et al. (2010) tree prior on the
same covariate matrix.
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from wss.bart import BART


def forward_leaves(X, alpha, beta, rng):
    def grow(idx, d):
        rules = {v: np.unique(X[idx, v])[:-1] for v in range(X.shape[1]) if np.unique(X[idx, v]).size >= 2}
        if not rules or rng.random() >= alpha * (1 + d) ** (-beta):
            return 1
        v = list(rules)[rng.integers(len(rules))]
        c = rules[v][rng.integers(rules[v].size)]
        left = X[idx, v] <= c
        return grow(idx[left], d + 1) + grow(idx[~left], d + 1)
    return grow(np.arange(X.shape[0]), 0)


def test_sampler_recovers_tree_prior():
    rng = np.random.default_rng(0)
    X = rng.random((40, 3))
    y = rng.standard_normal(40)
    b = BART(m=20, n_burn=200, n_draws=1500, seed=3, prior_only=True)
    b.fit(X, y)
    mcmc = np.array(b.n_leaves_trace).ravel()
    fwd = np.array([forward_leaves(X, 0.95, 2.0, rng) for _ in range(30000)])
    for k in (1, 2, 3, 4):
        pm, pf = np.mean(mcmc == k), np.mean(fwd == k)
        print(f"P(leaves={k}): mcmc={pm:.3f} forward={pf:.3f}")
        assert abs(pm - pf) < 0.03
    assert abs(mcmc.mean() - fwd.mean()) < 0.1


if __name__ == "__main__":
    test_sampler_recovers_tree_prior()
    print("OK")
