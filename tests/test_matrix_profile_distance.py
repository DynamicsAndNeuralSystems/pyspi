"""MatrixProfileDistance (``mpdist``): the matrix-profile distance MPdist.

The nearest-neighbour distances of all length-m subsequences, from x to y and
from y to x, are pooled; the value is the k-th smallest (counting from 1),
``k = ceil(percentage * 2 T)``, or the largest when there are fewer than k.
"""
import math
import tracemalloc

import numpy as np
import pytest
import yaml

from pyspi.base import NotAppropriate
from pyspi.calculator import Calculator
from pyspi.data import Data
from pyspi.statistics import distance
from pyspi.statistics.distance import MatrixProfileDistance


def _raw(*series):
    return Data(np.array(series, dtype=float), dim_order="ps", zscore=False)


def _mpdist(x, y, **kwargs):
    return MatrixProfileDistance(**kwargs).bivariate(_raw(x, y), i=0, j=1)


# --------------------------------------------------------------------------
# Independent references
# --------------------------------------------------------------------------

def _subsequence_distance(a, b):
    m = len(a)
    flat_a, flat_b = np.ptp(a) == 0, np.ptp(b) == 0
    if flat_a or flat_b:
        return 0.0 if flat_a and flat_b else math.sqrt(m)
    za = (a - a.mean()) / a.std()
    zb = (b - b.mean()) / b.std()
    return math.sqrt(np.sum((za - zb) ** 2))


def _brute_force(x, y, m, percentage):
    pooled = []
    for a, b in ((x, y), (y, x)):
        for i in range(len(a) - m + 1):
            pooled.append(min(_subsequence_distance(a[i:i + m], b[j:j + m])
                              for j in range(len(b) - m + 1)))
    k = math.ceil(percentage * (len(x) + len(y)))
    return sorted(pooled)[min(k, len(pooled)) - 1]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("m, percentage", [(3, 0.05), (8, 0.05), (8, 0.013),
                                           (12, 0.4), (30, 0.8), (12, 1.0)])
def test_matches_brute_force(seed, m, percentage):
    rng = np.random.default_rng(seed)
    x, y = rng.standard_normal((2, 60))
    if seed % 2:
        x, y = np.cumsum(x), np.cumsum(y)
    assert _mpdist(x, y, m=m, percentage=percentage) == pytest.approx(
        _brute_force(x, y, m, percentage), abs=1e-6)


def _stumpy_inputs():
    rng = np.random.default_rng(42)
    X = np.zeros((2, 300))
    e = rng.standard_normal((2, 300))
    for t in range(1, 300):
        X[:, t] = 0.8 * X[:, t - 1] + e[:, t]
    X[1, 100:200] += 2.0 * X[0, 30:130]
    flat = X.copy()
    flat[0, 50:90] = 1.0
    flat[1, 210:250] = -2.0
    return {"ar": X, "flat": flat}


# From stumpy 1.14.1: ``stumpy.mpdist(x, y, m, k=k - 1)`` with
# ``k = min(ceil(percentage * 600), 2 * (301 - m))``. stumpy's ``k`` is a
# zero-based index into the sorted distances, so ``k - 1`` is the k-th smallest.
_STUMPY = [
    ("ar", 10, 0.05, 0.7426322018154182),
    ("ar", 25, 0.05, 2.4472288531826103),
    ("ar", 25, 0.3, 3.0120285439118413),
    ("ar", 50, 0.05, 3.954865235679423),
    ("ar", 140, 0.9, 14.774311752422594),
    ("flat", 10, 0.05, 0.0),
    ("flat", 25, 0.3, 2.9908498187037917),
    ("flat", 50, 0.05, 3.9795046781358496),
    ("flat", 140, 0.9, 14.879743235579173),
]


@pytest.mark.parametrize("name, m, percentage, expected", _STUMPY)
def test_matches_stumpy(name, m, percentage, expected):
    x, y = _stumpy_inputs()[name]
    assert _mpdist(x, y, m=m, percentage=percentage) == pytest.approx(
        expected, abs=1e-9)


def test_value_does_not_depend_on_the_block_size(monkeypatch):
    x, y = _stumpy_inputs()["flat"]
    whole = _mpdist(x, y, m=25, percentage=0.3)
    monkeypatch.setattr(distance, "_MPDIST_BLOCK_WINDOWS", 37)
    assert _mpdist(x, y, m=25, percentage=0.3) == pytest.approx(whole, abs=1e-12)
    monkeypatch.setattr(distance, "_MPDIST_BLOCK_SAMPLES", 10)  # one window
    assert _mpdist(x, y, m=25, percentage=0.3) == pytest.approx(whole, abs=1e-12)


# --------------------------------------------------------------------------
# Properties
# --------------------------------------------------------------------------

def test_symmetric_and_zero_for_identical_series():
    x, y = np.random.default_rng(1).standard_normal((2, 400))
    assert _mpdist(x, y, m=20) == pytest.approx(_mpdist(y, x, m=20), abs=1e-12)
    assert _mpdist(x, y, m=20) > 1
    assert _mpdist(x, x, m=20) == pytest.approx(0, abs=1e-6)


def test_invariant_to_shift_and_scale():
    x, y = np.random.default_rng(2).standard_normal((2, 400))
    d = _mpdist(x, y, m=20)
    assert _mpdist(5 * x - 3, y, m=20) == pytest.approx(d, abs=1e-9)
    assert _mpdist(x, 0.01 * y + 100, m=20) == pytest.approx(d, abs=1e-9)
    # not to a sign flip
    assert abs(_mpdist(x, -y, m=20) - d) > 1e-3


def _with_motifs(rng, motifs, T=1000):
    """Noise with each motif placed twice, in random order, at random times."""
    x = 0.3 * rng.standard_normal(T)
    order = rng.permutation(np.repeat(np.arange(len(motifs)), 2))
    slot = T // len(order)
    for s, which in enumerate(order):
        L = len(motifs[which])
        start = s * slot + rng.integers(slot - L)
        x[start:start + L] += motifs[which]
    return x


def test_shared_motifs_at_unrelated_times_are_close():
    rng = np.random.default_rng(3)
    shared, different = [], []
    for _ in range(10):
        a, b = (3 * rng.standard_normal((3, 60)) for _ in range(2))
        x = _with_motifs(rng, a)
        shared.append(_mpdist(x, _with_motifs(rng, a), m=50))
        different.append(_mpdist(x, _with_motifs(rng, b), m=50))
    assert max(shared) < 0.5 * min(different)


# --------------------------------------------------------------------------
# Constant subsequences, and input that gives no value
# --------------------------------------------------------------------------

def test_constant_subsequences():
    # `Data` refuses a wholly constant series, so the correlations that stand
    # for the distances 0 and sqrt(m) are checked directly. 0.1 is not exact
    # in binary, so window means round.
    m, T = 16, 100
    noise = np.random.default_rng(4).standard_normal(T)
    flat, other_flat = np.full(T, 0.1), np.full(T, -7.3)
    assert (distance._ab_ba_correlations(flat, other_flat, m) == 1).all()
    assert (distance._ab_ba_correlations(flat, noise, m) == 0.5).all()

    x, y = np.random.default_rng(5).standard_normal((2, 80))
    x[10:40] = 0.1
    one_flat = [_mpdist(x, y, m=8, percentage=p) for p in (0.05, 0.5, 1.0)]
    y[45:70] = 0.3
    both_flat = [_mpdist(x, y, m=8, percentage=p) for p in (0.05, 0.5, 1.0)]
    assert one_flat[0] > 0 and both_flat[0] == 0
    y_one = np.random.default_rng(5).standard_normal((2, 80))[1]
    for p, d1, d2 in zip((0.05, 0.5, 1.0), one_flat, both_flat):
        assert d1 == pytest.approx(_brute_force(x, y_one, 8, p), abs=1e-6)
        assert d2 == pytest.approx(_brute_force(x, y, 8, p), abs=1e-6)


def test_series_shorter_than_two_subsequences_is_not_appropriate():
    x, y = np.random.default_rng(6).standard_normal((2, 40))
    assert np.isfinite(_mpdist(x, y, m=20))
    with pytest.raises(NotAppropriate, match=r"m = 21 .* 42; got T = 40"):
        _mpdist(x, y, m=21)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_sample_gives_nan(bad):
    X = np.random.default_rng(7).standard_normal((3, 60))
    data = _raw(*X)
    broken = X.copy()
    broken[1, 30] = bad
    # `Data` refuses non-finite samples, so they are put behind it.
    data.to_numpy = lambda *args, **kwargs: broken
    spi = MatrixProfileDistance(m=10)
    assert np.isnan(spi.bivariate(data, i=0, j=1))
    assert np.isnan(spi.bivariate(data, i=1, j=2))
    assert np.isfinite(spi.bivariate(data, i=0, j=2))


# --------------------------------------------------------------------------
# Construction and Calculator
# --------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"m": 2}, {"m": -5}, {"m": 10.0}, {"m": "10"}, {"m": True}, {"m": None},
    {"percentage": 0}, {"percentage": -0.1}, {"percentage": 1.01},
    {"percentage": np.nan}, {"percentage": "0.1"}, {"percentage": True},
])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        MatrixProfileDistance(**kwargs)


def test_identifiers_and_labels():
    ident = lambda **kwargs: MatrixProfileDistance(**kwargs).identifier
    assert ident() == "mpdist_m-50"
    assert ident(m=np.int64(25), percentage=0.05) == "mpdist_m-25"
    assert ident(percentage=0.1) == "mpdist_m-50_percentage-0-1"
    assert ident(m=10, percentage=1) == "mpdist_m-10_percentage-1"
    spi = MatrixProfileDistance()
    assert not spi.issigned()
    assert spi.directedness() == "undirected"
    assert "inverted" in spi.labels


def test_calculator(tmp_path):
    cfg = {".statistics.distance": {"MatrixProfileDistance": {
        "labels": ["undirected", "nonlinear", "bivariate", "time-dependent",
                   "inverted"],
        "dependencies": None,
        "configs": [{"m": 10}, {"m": 20, "percentage": 0.2}, {"m": 80}]}}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    X = np.random.default_rng(8).standard_normal((3, 150))
    data = Data(X, dim_order="ps")
    calc = Calculator(dataset=data, config=str(path))
    calc.compute()

    assert calc.errors == {}
    assert set(calc.not_appropriate) == {"mpdist_m-80"}
    assert np.isnan(calc.table["mpdist_m-80"].to_numpy(dtype=float)).all()
    off = ~np.eye(3, dtype=bool)
    for ident, kwargs in (("mpdist_m-10", {"m": 10}),
                          ("mpdist_m-20_percentage-0-2",
                           {"m": 20, "percentage": 0.2})):
        A = calc.table[ident].to_numpy(dtype=float)
        assert np.isnan(np.diag(A)).all() and np.isfinite(A[off]).all()
        np.testing.assert_array_equal(A, A.T)
        assert A[0, 2] == pytest.approx(
            MatrixProfileDistance(**kwargs).bivariate(data, i=0, j=2), abs=1e-12)


# --------------------------------------------------------------------------
# Long series
# --------------------------------------------------------------------------

@pytest.mark.parametrize("m", [50, 5000])
def test_memory_is_bounded_for_long_series(m):
    data = _raw(*np.random.default_rng(9).standard_normal((2, 10000)))
    spi = MatrixProfileDistance(m=m)
    tracemalloc.start()
    try:
        value = spi.bivariate(data, i=0, j=1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert 0 < value < 2 * math.sqrt(m)
    assert peak < 200e6
