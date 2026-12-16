"""Unit tests for the design, data and metric utilities. Run: python tests/test_core.py"""
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from wss.data import FACTORS, RESPONSES, design_matrix, load_uci  # noqa: E402
from wss.design import scheffe_features, simplex_centroid, simplex_lattice  # noqa: E402
from wss.metrics import holm, q2, shape_r2, spearman, block_bootstrap_sharpe_diff  # noqa: E402


def test_simplex_centroid_matches_uci_design():
    W = simplex_centroid(6)
    assert W.shape == (63, 6) and np.allclose(W.sum(1), 1)
    X, _ = design_matrix(load_uci(), "P1")
    # same set of points (order-free comparison)
    a = {tuple(np.round(r, 6)) for r in W}
    b = {tuple(np.round(r, 6)) for r in X}
    assert a == b


def test_lattice_size():
    L = simplex_lattice(6, 10)
    assert L.shape == (3003, 6) and np.allclose(L.sum(1), 1)


def test_scheffe_dimensions():
    X = simplex_centroid(6)
    assert scheffe_features(X, "linear").shape[1] == 6
    assert scheffe_features(X, "quadratic").shape[1] == 21
    assert scheffe_features(X, "special_cubic").shape[1] == 41


def test_normalisation_is_per_sheet_minmax_02_08():
    df = load_uci()
    for per in ["P1", "P2", "P3", "P4"]:
        d = df[df.period == per]
        for r in RESPONSES:
            y = d[r]
            yn = 0.2 + 0.6 * (y - y.min()) / (y.max() - y.min())
            assert np.allclose(yn, d[r + "_n"], atol=1e-9)


def test_weights_sum_to_one():
    df = load_uci()
    assert np.allclose(df[FACTORS].sum(axis=1), 1)


def test_metrics():
    y = np.array([1.0, 2, 3, 4])
    assert q2(y, y) == 1.0
    assert abs(q2(y, np.full(4, y.mean()))) < 1e-12
    assert abs(shape_r2(y, y + 10) - 1.0) < 1e-12      # level shift ignored
    assert spearman(y, -y) == -1.0
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    a = rng.normal(0.01, 0.04, 600)
    d, p, ci = block_bootstrap_sharpe_diff(a, a, n_boot=200)
    assert d == 0 and p == 1.0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("PASS", name)
