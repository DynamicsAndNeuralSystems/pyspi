"""
Nonparametric spectral GC forms each pair's cross-spectral matrix on its own.

``SpectralGrangerCausality._nonparametric_gc`` no longer holds the backend's
cross-spectral matrix of all processes (frequencies x M x M, one copy per
taper before the average), whose memory grew with the square of the number of
processes. Each pair's ``2 x 2`` matrix is formed from its own Fourier
coefficients (``_pair_cross_spectral_matrix``), which must give the backend's
sub-matrix bit for bit, so that no value changes.
"""

import itertools

import numpy as np
import pytest
import spectral_connectivity as sc

from pyspi.data import Data
from pyspi.statistics import spectral


def _connectivity(M, T, n_trials=1, seed=0):
    z = np.random.default_rng(seed).standard_normal((T, n_trials, M))
    m = sc.Multitaper(z, sampling_frequency=1, time_halfbandwidth_product=3,
                      n_fft_samples=spectral._wilson_fft_samples(T))
    return sc.Connectivity.from_multitaper(m)


@pytest.mark.parametrize("M, T, n_trials", [(5, 120, 1), (4, 80, 3)])
def test_a_pairs_matrix_is_the_backends_sub_matrix(M, T, n_trials):
    conn = _connectivity(M, T, n_trials)
    full = conn._expectation_cross_spectral_matrix()
    for i, j in itertools.combinations(range(M), 2):
        pair = spectral._pair_cross_spectral_matrix(conn, i, j)
        np.testing.assert_array_equal(pair, full[..., [i, j], :][..., [i, j]])


def test_spectral_gc_is_the_full_matrix_computation():
    """The SPI's spectra are those of the pairs' sub-matrices of the full matrix."""
    M, T = 5, 120
    rng = np.random.default_rng(3)
    x = rng.standard_normal((M, T))
    x[1, 1:] += 0.6 * x[0, :-1]
    x[4] = x[2] + 1e-12 * rng.standard_normal(T)   # a pair that is refused
    data = Data(x, dim_order="ps")
    sgc = spectral.SpectralGrangerCausality()
    F, _ = sgc._get_cache(data)
    refused = data.spectral_gc[sgc._getkey()]["refused"]
    assert set(refused) == {(2, 4), (4, 2)}

    z = spectral._ensure_time_series_3d(
        np.transpose(data.to_numpy(squeeze=True)))
    m = sc.Multitaper(z, sampling_frequency=1, time_halfbandwidth_product=3,
                      n_fft_samples=spectral._wilson_fft_samples(T))
    conn = sc.Connectivity.from_multitaper(m)
    full = conn._expectation_cross_spectral_matrix()
    pairs = [p for p in itertools.combinations(range(M), 2) if p not in refused]
    expected = spectral._pairwise_spectral_granger(
        conn._power, lambda i, j: full[..., [i, j], :][..., [i, j]], pairs)
    np.testing.assert_array_equal(F, expected)
