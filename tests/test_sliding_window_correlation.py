"""SlidingWindowCorrelation (``swc_*``): Pearson's r in sliding windows.

``r_s`` is the correlation over samples ``s .. s + w - 1``, for every start
``s``; ``rms`` is ``sqrt(mean r_s^2)`` and ``sd`` the ddof-0 standard deviation.
"""
import warnings

import numpy as np
import pytest
import yaml

import pyspi.statistics.basic as basic
from pyspi.base import NotAppropriate
from pyspi.calculator import Calculator
from pyspi.data import Data
from pyspi.statistics.basic import SlidingWindowCorrelation

STATS = ("rms", "sd")


def _data(X):
    return Data(np.asarray(X, dtype=float), dim_order="ps", zscore=False)


def _unchecked(X):
    """A ``Data`` holding series that the constructor refuses."""
    return Data._from_prepared_array(np.asarray(X, dtype=float)[..., None])


def _reference(x, y, statistic, w):
    """Loop over the windows with ``numpy.corrcoef``."""
    r = []
    for s in range(len(x) - w + 1):
        a, b = x[s:s + w], y[s:s + w]
        if np.ptp(a) > 0 and np.ptp(b) > 0:
            r.append(np.corrcoef(a, b)[0, 1])
    r = np.array(r)
    return np.sqrt(np.mean(r**2)) if statistic == "rms" else np.std(r)


def _swc(x, y, statistic="rms", w=50):
    return SlidingWindowCorrelation(statistic, w=w).bivariate(_data([x, y]))


# --------------------------------------------------------------------------
# Agreement with the definition
# --------------------------------------------------------------------------

@pytest.mark.parametrize("statistic", STATS)
@pytest.mark.parametrize("w", [4, 5, 20, 50, 100])
def test_matches_loop_over_windows(statistic, w):
    rng = np.random.default_rng(1)
    X = rng.standard_normal((4, 230))
    X[1] += 0.7 * X[0]
    X[2] = np.cumsum(X[2])
    X[3] = X[3]**3 - 0.5 * X[0]
    spi = SlidingWindowCorrelation(statistic, w=w)
    data = _data(X)
    A = spi.multivariate(data)
    for i in range(4):
        for j in range(4):
            if i != j:
                ref = _reference(X[i], X[j], statistic, w)
                assert A[i, j] == pytest.approx(ref, rel=0, abs=1e-10)
                assert spi.bivariate(data, i=i, j=j) == pytest.approx(
                    ref, rel=0, abs=1e-10)


@pytest.mark.parametrize("statistic", STATS)
def test_block_size_does_not_change_the_value(statistic, monkeypatch):
    rng = np.random.default_rng(2)
    X = rng.standard_normal((3, 200))
    X[1, 40:90] = 0.0  # some blocks hold no defined window
    spi = SlidingWindowCorrelation(statistic, w=10)
    whole = spi.multivariate(_data(X))
    for values in (1, 30 * 7):  # one window, then seven, per block
        monkeypatch.setattr(basic, "_SWC_BLOCK_VALUES", values)
        np.testing.assert_allclose(spi.multivariate(_data(X)), whole,
                                   rtol=0, atol=1e-13, equal_nan=True)


@pytest.mark.parametrize("statistic", STATS)
@pytest.mark.parametrize("background", ["offset", "trend", "steps"])
def test_stable_under_large_level_changes(statistic, background):
    rng = np.random.default_rng(3)
    T, w = 600, 20
    x = rng.standard_normal(T)
    y = 0.6 * x + 0.8 * rng.standard_normal(T)
    level = {"offset": np.full(T, 1e6),
             "trend": 1e6 * np.sin(np.pi * np.arange(T) / T),
             "steps": 1e6 * (np.arange(T) >= T // 2)}[background]
    x = x + level
    assert _swc(x, y, statistic, w) == pytest.approx(
        _reference(x, y, statistic, w), rel=0, abs=1e-10)
    assert _swc(x, y + level, statistic, w) == pytest.approx(
        _reference(x, y + level, statistic, w), rel=0, abs=1e-10)


# --------------------------------------------------------------------------
# Properties
# --------------------------------------------------------------------------

@pytest.mark.parametrize("statistic", STATS)
def test_symmetric_and_affine_invariant(statistic):
    rng = np.random.default_rng(4)
    X = rng.standard_normal((5, 300))
    X[1] += X[0]
    spi = SlidingWindowCorrelation(statistic, w=25)
    A = spi.multivariate(_data(X))
    np.testing.assert_array_equal(A, A.T)
    assert np.isnan(np.diag(A)).all()
    off = ~np.eye(5, dtype=bool)
    assert ((A[off] >= 0) & (A[off] <= 1)).all()
    assert spi.bivariate(_data(X), i=0, j=1) == spi.bivariate(_data(X), i=1, j=0)

    scale = np.array([3.0, -0.2, 100.0, -1.0, 1e-3])[:, None]
    shift = np.array([5.0, -40.0, 0.0, 1.0, 2.0])[:, None]
    np.testing.assert_allclose(spi.multivariate(_data(scale * X + shift)), A,
                               rtol=0, atol=1e-10, equal_nan=True)


def test_identical_series():
    x = np.random.default_rng(5).standard_normal(400)
    assert _swc(x, x, "rms") == pytest.approx(1.0, abs=1e-12)
    assert _swc(x, x, "sd") == pytest.approx(0.0, abs=1e-12)
    assert _swc(x, -x, "rms") == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("w", [10, 50])
def test_independent_white_noise_level(w):
    """``E[r_s^2] = 1/(w - 1)`` for independent Gaussian white noise."""
    X = np.random.default_rng(6).standard_normal((12, 4000))
    A = SlidingWindowCorrelation("rms", w=w).multivariate(_data(X))
    rms = np.sqrt(np.mean(A[np.triu_indices(12, 1)]**2))
    assert rms == pytest.approx(1 / np.sqrt(w - 1), rel=0.05)


# --------------------------------------------------------------------------
# Local relationships that vanish over the whole record
# --------------------------------------------------------------------------

def test_coupling_whose_sign_flips():
    rng = np.random.default_rng(7)
    T = 2000
    r = np.where(np.arange(T) < T // 2, 0.8, -0.8)
    x = rng.standard_normal(T)
    y = r * x + 0.6 * rng.standard_normal(T)
    # Four standard errors of the whole-record correlation (about 0.03 each).
    assert abs(np.corrcoef(x, y)[0, 1]) < 0.12
    assert _swc(x, y, "rms") == pytest.approx(0.8, abs=0.04)
    assert _swc(x, y, "sd") > 0.7
    # The same coupling with one sign throughout barely varies.
    steady = 0.8 * x + 0.6 * rng.standard_normal(T)
    assert _swc(x, steady, "sd") < 0.15


def _step_pair(rng, shared, T=1000, n_steps=8, size=4.0):
    """Noise plus level steps of independent size and sign in each series.

    The step times are the same in the two series (``shared``) or, if not,
    those of the second fall midway between those of the first.
    """
    spacing = T // (n_steps + 1)
    times = spacing * np.arange(1, n_steps + 1) + rng.integers(-10, 11, n_steps)
    t = np.arange(T)
    series = []
    for offset in (0, 0 if shared else spacing // 2):
        steps = size * rng.standard_normal(n_steps)
        level = (steps * (t[:, None] >= times + offset)).sum(axis=1)
        series.append(level + rng.standard_normal(T))
    return series


def test_level_shifts_at_the_same_moments():
    shared, separate = (
        np.array([_swc(*_step_pair(np.random.default_rng(seed), is_shared))
                  for seed in range(20)])
        for is_shared in (True, False))
    assert shared.mean() > 1.5 * separate.mean()
    assert (shared > separate).mean() >= 0.9


# --------------------------------------------------------------------------
# Undefined windows and input that cannot be handled
# --------------------------------------------------------------------------

@pytest.mark.parametrize("statistic", STATS)
def test_constant_windows_are_left_out(statistic):
    rng = np.random.default_rng(8)
    x, y = rng.standard_normal((2, 300))
    # 0.1 is inexact in binary, so the mean of the constant run is rounded.
    x[100:180] = 0.1
    y[150:200] = -0.3
    got = _swc(x, y, statistic, w=20)
    assert got == pytest.approx(_reference(x, y, statistic, 20), rel=0, abs=1e-10)


def test_no_defined_window_is_not_appropriate():
    rng = np.random.default_rng(9)
    x, y, z = rng.standard_normal((3, 200))
    x[80:] = 0.1
    y[:110] = 0.1
    # x and y never vary within the same window of 20 samples.
    spi = SlidingWindowCorrelation(w=20)
    with pytest.raises(NotAppropriate, match="181 windows of w = 20"):
        spi.bivariate(_data([x, y]))
    with pytest.warns(UserWarning, match="1 of 3 pairs"):
        A = spi.multivariate(_data([x, y, z]))
    assert np.isnan(A[0, 1]) and np.isnan(A[1, 0])
    assert np.isfinite([A[0, 2], A[1, 2]]).all()
    with pytest.raises(NotAppropriate, match="constant"):
        spi.multivariate(_unchecked(np.full((3, 200), 0.1)))


def test_too_short_is_not_appropriate():
    X = np.random.default_rng(10).standard_normal((2, 100))
    assert np.isfinite(SlidingWindowCorrelation(w=50).bivariate(_data(X)))
    for call in ("bivariate", "multivariate"):
        with pytest.raises(NotAppropriate, match="100 samples; got T = 99"):
            getattr(SlidingWindowCorrelation(w=50), call)(_data(X[:, :99]))


@pytest.mark.parametrize("statistic", STATS)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_series_gives_nan(statistic, bad):
    X = np.random.default_rng(11).standard_normal((3, 200))
    spi = SlidingWindowCorrelation(statistic)
    clean = spi.multivariate(_data(X))
    X[1, 60] = bad
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        A = spi.multivariate(_unchecked(X))
        assert np.isnan(spi.bivariate(_unchecked(X), i=0, j=1))
    assert np.isnan(A[1]).all() and np.isnan(A[:, 1]).all()
    assert A[0, 2] == pytest.approx(clean[0, 2], abs=1e-12)


# --------------------------------------------------------------------------
# Construction and Calculator
# --------------------------------------------------------------------------

def test_invalid_arguments():
    with pytest.raises(ValueError, match="statistic"):
        SlidingWindowCorrelation("mean")
    with pytest.raises(ValueError, match="w must be >= 4"):
        SlidingWindowCorrelation(w=3)
    with pytest.raises(TypeError, match="w must be an integer"):
        SlidingWindowCorrelation(w=20.5)


def test_identifiers_and_labels():
    assert SlidingWindowCorrelation().identifier == "swc_rms_w-50"
    assert SlidingWindowCorrelation("sd").identifier == "swc_sd_w-50"
    assert SlidingWindowCorrelation("sd", w=20).identifier == "swc_sd_w-20"
    for statistic in STATS:
        spi = SlidingWindowCorrelation(statistic)
        assert spi.directedness() == "undirected"
        assert not spi.issigned() and "signed" not in spi.labels
        assert ("profile" in spi.labels) == (statistic == "sd")
    assert "profile" not in SlidingWindowCorrelation.labels


def test_calculator_round_trip(tmp_path):
    cfg = {".statistics.basic": {"SlidingWindowCorrelation": {
        "labels": ["undirected", "linear", "bivariate", "time-dependent"],
        "dependencies": None,
        "configs": [{"statistic": "rms", "w": 50}, {"statistic": "sd", "w": 50}]}}}
    path = tmp_path / "swc.yaml"
    path.write_text(yaml.safe_dump(cfg))
    X = np.random.default_rng(12).standard_normal((4, 200))
    X[1] += X[0]
    calc = Calculator(dataset=Data(X, dim_order="ps"), config=str(path))
    calc.compute()
    assert calc.errors == {} and calc.not_appropriate == {}
    assert set(calc.spis) == {"swc_rms_w-50", "swc_sd_w-50"}
    for statistic, kind in (("rms", "strength"), ("sd", "profile")):
        ident = f"swc_{statistic}_w-50"
        labels = calc.spis[ident].labels
        assert [k for k in ("strength", "timing", "profile") if k in labels] == [kind]
        A = calc.table[ident].to_numpy(dtype=float)
        assert A.shape == (4, 4) and np.isnan(np.diag(A)).all()
        np.testing.assert_array_equal(A, A.T)
        ref = SlidingWindowCorrelation(statistic).multivariate(_data(X))
        np.testing.assert_allclose(A, ref, rtol=0, atol=1e-10, equal_nan=True)
