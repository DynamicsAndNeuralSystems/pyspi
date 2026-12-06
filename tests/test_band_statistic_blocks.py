"""
The band statistic of the multitaper spectral SPIs, reduced in blocks of cells.

``NonparametricSpectral._band_statistic`` (``_band_reduce``) reduces the
off-diagonal cells in blocks (``_band_blocks``) rather than copying the band
of every cell at once, which for nonparametric spectral GC on its grid of at
least 8 T frequencies took several times the memory of the cached spectra.
Its values must be those of the statistic of all cells at once, bit for bit,
for blocks of any number of cells (numpy sums a C-ordered block of several
cells row by row, but each column of a Fortran-ordered one, as the copy of
every cell was, pairwise).
"""

import warnings

import numpy as np
import pytest

from pyspi.statistics import spectral


def _all_at_once(statfn, spectra):
    """The band statistic as it was computed before the blocks."""
    n = spectra.shape[-1]
    off = ~np.eye(n, dtype=bool)
    cols = spectra[:, off]
    has_value = ~np.all(np.isnan(cols), axis=0)
    kept = statfn(cols[:, has_value], axis=0) if has_value.any() else None
    adj = np.full((n, n), np.nan,
                  dtype=float if kept is None else np.result_type(kept, float))
    values = np.full(cols.shape[1], np.nan, dtype=adj.dtype)
    if kept is not None:
        values[has_value] = kept
    adj[off] = values
    return adj


def _spectra(n_freq, n, seed, nan_fraction=0.2, all_nan_cells=()):
    rng = np.random.default_rng(seed)
    S = rng.standard_normal((n_freq, n, n)) * 10.0 ** rng.integers(-4, 4, (n_freq, n, n))
    S[rng.random(S.shape) < nan_fraction] = np.nan
    for i, j in all_nan_cells:
        S[:, i, j] = np.nan
    return S


@pytest.mark.parametrize("block_values", [1, 7, 40, 1 << 20])
@pytest.mark.parametrize("statistic", ["mean", "max"])
@pytest.mark.parametrize("case", [
    dict(n=5, all_nan_cells=()),
    dict(n=4, all_nan_cells=[(0, 1), (2, 3), (3, 0)]),
    # Only one cell has a value.
    dict(n=2, all_nan_cells=[(1, 0)]),
    dict(n=3, all_nan_cells=[(0, 1), (0, 2), (1, 0), (1, 2), (2, 0)]),
    dict(n=3, all_nan_cells=[(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]),
], ids=["all", "some-empty", "one-of-two", "one-of-six", "none"])
def test_blocks_give_the_all_at_once_values(monkeypatch, block_values,
                                            statistic, case):
    monkeypatch.setattr(spectral, "_BAND_BLOCK_VALUES", block_values)
    spi = spectral.CoherenceMagnitude(statistic=statistic)
    n_freq = 37
    S = _spectra(n_freq, case["n"], seed=block_values,
                 all_nan_cells=case["all_nan_cells"])
    freq_id = np.arange(3, 30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = _all_at_once(spi._statfn, S[freq_id])
        adj, nan_fraction = spi._band_reduce(S, freq_id)
        statistic_only = spi._band_statistic(S, freq_id)
    np.testing.assert_array_equal(adj, expected)
    np.testing.assert_array_equal(statistic_only, expected)
    expected_fraction = np.isnan(S[freq_id]).mean(axis=0)
    np.fill_diagonal(expected_fraction, 0.0)
    np.testing.assert_array_equal(nan_fraction, expected_fraction)


def test_prepare_changes_each_block_before_it_is_reduced(monkeypatch):
    monkeypatch.setattr(spectral, "_BAND_BLOCK_VALUES", 10)
    spi = spectral.SpectralGrangerCausality()
    S = _spectra(20, 4, seed=1)
    S[S > 2] = np.inf
    dependent = np.zeros((4, 4), dtype=bool)
    dependent[1, 2] = dependent[2, 1] = True

    def prepare(block, rows, cols):
        block[~np.isfinite(block)] = np.nan
        block[:, dependent[rows, cols]] = 0.0

    prepared = np.where(np.isfinite(S), S, np.nan)
    prepared = np.where(dependent, 0.0, prepared)
    adj, nan_fraction = spi._band_reduce(S, None, prepare)
    np.testing.assert_array_equal(adj, _all_at_once(spi._statfn, prepared))
    expected_fraction = np.isnan(prepared).mean(axis=0)
    np.fill_diagonal(expected_fraction, 0.0)
    np.testing.assert_array_equal(nan_fraction, expected_fraction)
    assert np.isinf(S).any()   # `prepare` worked on copies
