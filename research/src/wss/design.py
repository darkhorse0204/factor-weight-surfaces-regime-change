"""Mixture-design utilities: simplex-centroid design, simplex lattices and Scheffe polynomial bases."""
from __future__ import annotations

from itertools import combinations

import numpy as np


def simplex_centroid(q: int = 6) -> np.ndarray:
    """All 2^q - 1 points of Scheffe's (1963) simplex-centroid design, ordered by blend size."""
    pts = []
    for k in range(1, q + 1):
        for comb in combinations(range(q), k):
            w = np.zeros(q)
            w[list(comb)] = 1.0 / k
            pts.append(w)
    return np.array(pts)


def simplex_lattice(q: int, m: int) -> np.ndarray:
    """{q, m} simplex lattice: all weight vectors with components in {0, 1/m, ..., 1} summing to one."""
    out = []

    def rec(prefix, remaining, slots):
        if slots == 1:
            out.append(prefix + [remaining])
            return
        for i in range(remaining + 1):
            rec(prefix + [i], remaining - i, slots - 1)

    rec([], m, q)
    return np.array(out, float) / m


def scheffe_features(X: np.ndarray, order: str = "quadratic") -> np.ndarray:
    """Scheffe canonical polynomial terms (no intercept: the mixture constraint absorbs it).

    linear:        x_i
    quadratic:     x_i, x_i x_j (i<j)
    special_cubic: x_i, x_i x_j, x_i x_j x_k (i<j<k)
    """
    X = np.asarray(X, float)
    q = X.shape[1]
    cols = [X]
    if order in ("quadratic", "special_cubic"):
        cols.append(np.column_stack([X[:, i] * X[:, j] for i, j in combinations(range(q), 2)]))
    if order == "special_cubic":
        cols.append(np.column_stack([X[:, i] * X[:, j] * X[:, k] for i, j, k in combinations(range(q), 3)]))
    if order not in ("linear", "quadratic", "special_cubic"):
        raise ValueError(order)
    return np.hstack(cols)
