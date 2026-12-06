"""
pyspi's Wilson iteration for a pair agrees with spectral_connectivity's.

``spectral.minimum_phase_decomposition`` is the backend's iteration with each
step's ``2 x 2`` solves written out (``_linear_predictor_2x2``). Its factor,
its iteration cap message and the SPIs read from it must agree with the
backend's to rounding.
"""

from pathlib import Path

import numpy as np
import pytest
import spectral_connectivity as sc
from spectral_connectivity.minimum_phase_decomposition import (
    _get_linear_predictor,
)
from spectral_connectivity.minimum_phase_decomposition import (
    minimum_phase_decomposition as backend_decomposition,
)

from pyspi.data import Data
from pyspi.statistics import spectral

FIXTURE = Path(__file__).parent / "data" / "fixtures" / "cml_M5_T100.npy"


def _pair_spectrum(T=200, n_fft=None, seed=0):
    """The multitaper cross-spectral matrix of a coupled pair, ``(1, n_fft, 2, 2)``."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((2, T))
    x[1, 1:] += 0.7 * x[0, :-1]
    for t in range(2, T):
        x[0, t] += 1.5 * x[0, t - 1] - 0.8 * x[0, t - 2]
    m = sc.Multitaper(x.T[:, np.newaxis, :], sampling_frequency=1,
                      time_halfbandwidth_product=3, n_fft_samples=n_fft)
    return sc.Connectivity.from_multitaper(m)._expectation_cross_spectral_matrix()


@pytest.mark.parametrize("real_factor", [True, False], ids=["real", "complex"])
def test_the_closed_form_update_is_the_backends(real_factor):
    rng = np.random.default_rng(1)
    shape = (3, 1, 64, 2, 2)
    G = rng.standard_normal(shape)
    if not real_factor:
        G = G + 1j * rng.standard_normal(shape)
    A = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    S = A @ np.conj(np.swapaxes(A, -1, -2))
    np.testing.assert_allclose(spectral._linear_predictor_2x2(G, S),
                               _get_linear_predictor(G, S, np.eye(2)),
                               rtol=1e-11, atol=1e-11)


def test_a_singular_factor_raises_as_the_backends_solve_does():
    S = _pair_spectrum()
    G = np.broadcast_to(np.eye(2), S.shape).copy()
    G[0, 5] = [[1.0, 2.0], [0.5, 1.0]]
    with pytest.raises(np.linalg.LinAlgError):
        _get_linear_predictor(G, S, np.eye(2))
    with pytest.raises(np.linalg.LinAlgError):
        spectral._linear_predictor_2x2(G, S)


@pytest.mark.parametrize("n_fft", [None, 1024], ids=["T", "1024"])
def test_the_factor_is_the_backends(n_fft):
    S = _pair_spectrum(n_fft=n_fft)
    ours, theirs = spectral.minimum_phase_decomposition(S), backend_decomposition(S)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-10 * np.abs(theirs).max())
    np.testing.assert_allclose(ours @ np.conj(np.swapaxes(ours, -1, -2)),
                               theirs @ np.conj(np.swapaxes(theirs, -1, -2)),
                               rtol=0, atol=1e-10 * np.abs(S).max())


def test_the_iteration_cap_logs_the_backends_message():
    S = _pair_spectrum()
    with spectral._collect_backend_log() as ours:
        A = spectral.minimum_phase_decomposition(S, max_iterations=2)
    with spectral._collect_backend_log() as theirs:
        B = backend_decomposition(S, max_iterations=2)
    assert ours == theirs == ["Maximum iterations reached. 0 of 1 converged"]
    np.testing.assert_allclose(A, B, rtol=0, atol=1e-10 * np.abs(B).max())


def test_any_other_size_is_passed_to_the_backend():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((1, 32, 3, 3)) + 1j * rng.standard_normal((1, 32, 3, 3))
    S = A @ np.conj(np.swapaxes(A, -1, -2))
    assert np.array_equal(spectral.minimum_phase_decomposition(S),
                          backend_decomposition(S))


@pytest.mark.parametrize("spi", [
    spectral.DirectedCoherence(),
    spectral.DirectedCoherence(statistic="max"),
    spectral.SpectralGrangerCausality(),
    spectral.SpectralGrangerCausality(statistic="max"),
], ids=lambda s: s.identifier)
def test_wilson_spis_agree_with_the_backends_iteration(spi, monkeypatch):
    X = np.load(FIXTURE)
    ours = np.array(spi.multivariate(Data(X, dim_order="sp")), float)
    monkeypatch.setattr(spectral, "minimum_phase_decomposition", backend_decomposition)
    theirs = np.array(spi.multivariate(Data(X, dim_order="sp")), float)
    assert np.array_equal(np.isnan(ours), np.isnan(theirs))
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-10)
