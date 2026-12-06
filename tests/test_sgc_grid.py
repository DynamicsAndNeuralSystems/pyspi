"""Nonparametric spectral GC is equivariant to relabelling the processes, to a small tolerance.

Wilson's factor reproduces the cross-spectral matrix only up to an error that
falls with the frequency grid. On a grid of ``T`` points the Granger value of a
pair differed with the order its two series were factorised in (7e-4 at
``T = 120``, on a matrix whose largest entry is 0.85); the grid is now the
smallest power of two of at least ``8 T`` points.
"""
import warnings

import numpy as np
import pytest

from pyspi.data import Data
from pyspi.statistics import spectral
from pyspi.statistics.spectral import SpectralGrangerCausality, _wilson_fft_samples

# On the 8 T grid the order dependence of this fixture is below 1e-4; on a grid
# of T points it was 2.7e-4 for the permutation used here.
TOLERANCE = 1e-4


def _series():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 120))
    x[1] += 0.6 * x[0]
    x[2, 1:] += 0.5 * x[0, :-1]
    return x


def _run(spi, z):
    data = Data()
    for series in z:
        data.add_process(series)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.array(spi.multivariate(data), dtype=float)


@pytest.mark.parametrize("n", [1, 2, 100, 120, 1000, 8192, 8193])
def test_the_grid_is_the_smallest_power_of_two_of_at_least_8_t(n):
    grid = _wilson_fft_samples(n)
    assert grid >= 8 * n
    assert grid & (grid - 1) == 0
    assert grid // 2 < 8 * n


@pytest.mark.parametrize("statistic", ["mean", "max"])
def test_nonparametric_spectral_gc_is_equivariant_to_relabelling_the_processes(statistic):
    spi = SpectralGrangerCausality(
        method="nonparametric", statistic=statistic, fs=1, fmin=1e-5, fmax=0.5)
    x = _series()
    p = [2, 0, 3, 1]
    np.testing.assert_allclose(
        _run(spi, x[p]), _run(spi, x)[np.ix_(p, p)], rtol=0, atol=TOLERANCE)


def test_the_coarse_grid_would_fail_the_same_check(monkeypatch):
    """The tolerance is tight enough to see the defect it guards against."""
    monkeypatch.setattr(spectral, "_wilson_fft_samples", lambda n_time_samples: n_time_samples)
    spi = SpectralGrangerCausality(
        method="nonparametric", statistic="max", fs=1, fmin=1e-5, fmax=0.5)
    x = _series()
    p = [2, 0, 3, 1]
    assert np.nanmax(abs(_run(spi, x[p]) - _run(spi, x)[np.ix_(p, p)])) > TOLERANCE
