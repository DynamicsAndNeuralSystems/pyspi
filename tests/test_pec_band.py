"""Frequency band of ``PowerEnvelopeCorrelation``: filter, trimming, identifiers, and coupling carried by one band."""
import numpy as np
import pytest
import yaml
from scipy import signal

from pyspi.base import NotAppropriate
from pyspi.calculator import Calculator
from pyspi.data import Data
from pyspi.statistics.misc import PowerEnvelopeCorrelation, _envelope_band_filter
from unchecked_data import unchecked_data

VARIANTS = [
    dict(),
    dict(orth=True),
    dict(log=True),
    dict(orth=True, log=True),
    dict(orth=True, absolute=True),
    dict(orth=True, log=True, absolute=True),
]


def _data(rows):
    return Data(np.vstack(rows), dim_order="ps", zscore=False)


def _pec(rows, **kwargs):
    return PowerEnvelopeCorrelation(**kwargs).multivariate(_data(rows))[0, 1]


def _envelope(rng, n, width=60):
    """Positive envelope that varies over about ``width`` samples."""
    kernel = signal.windows.gaussian(6 * width + 1, width)
    slow = np.convolve(rng.standard_normal(n + 6 * width), kernel, mode="valid")
    return np.exp(0.6 * slow / slow.std())


def _carrier(rng, n, f):
    return np.sin(2 * np.pi * f * np.arange(n) + rng.uniform(0, 2 * np.pi))


def _regimes(rng, n, mean_len=100):
    """Alternating 0/1 state with exponential dwell times."""
    state = np.zeros(n, dtype=int)
    t = k = 0
    while t < n:
        d = max(1, int(rng.exponential(mean_len)))
        state[t:t + d] = k % 2
        t += d
        k += 1
    return state


def _switching_ar1(rng, state, phi=(0.9, 0.0)):
    """AR(1) whose coefficient follows ``state``, with unit variance in each regime."""
    a = np.asarray(phi)[state]
    e = np.sqrt(1 - a ** 2) * rng.standard_normal(state.size)
    x = np.zeros(state.size)
    x[0] = rng.standard_normal()
    for t in range(1, state.size):
        x[t] = a[t] * x[t - 1] + e[t]
    return x


# --------------------------------------------------------------------------
# Without a band
# --------------------------------------------------------------------------

# Upper triangle (0,1), (0,2), (1,2) of the broadband statistic on `_mixed`.
BROADBAND = {
    (0, 200): {
        "pec": [0.15720957027218538, -0.10341558693450098, 0.04639696690623788],
        "pec_orth": [0.04391014477895716, -0.0030711236472473584, 0.0687608503814584],
        "pec_log": [0.167734823296208, -0.11841969014244143, -0.043031269993284875],
        "pec_orth_log": [0.06529997580858421, -0.0433606643507952, -0.037881715239504156],
        "pec_orth_abs": [0.04391014477895716, 0.04067494037599026, 0.0687608503814584],
        "pec_orth_log_abs": [0.07396401846770823, 0.0483020472910999, 0.037881715239504156],
    },
    (1, 501): {
        "pec": [0.26612932975196657, -0.0028062703601460385, 0.00038859595115302243],
        "pec_orth": [0.017453087125046826, -0.01010921120727976, -0.05487179947999171],
        "pec_log": [0.17772930622730537, 0.01498103006088694, -0.00831956531992206],
        "pec_orth_log": [0.017639590033708775, -0.0011538256403803796, -0.047717035713774725],
        "pec_orth_abs": [0.017453087125046826, 0.01010921120727976, 0.05487179947999171],
        "pec_orth_log_abs": [0.017639590033708775, 0.010340949173192867, 0.047717035713774725],
    },
}


def _mixed(seed, n):
    z = np.random.default_rng(seed).standard_normal((3, n))
    z[1] += 0.6 * z[0]
    return z


@pytest.mark.parametrize("case", BROADBAND)
def test_no_band_gives_the_broadband_values_and_identifiers(case):
    data = _data(_mixed(*case))
    seen = []
    for kwargs in VARIANTS:
        spi = PowerEnvelopeCorrelation(**kwargs)
        seen.append(spi.identifier)
        got = spi.multivariate(data)[np.triu_indices(3, 1)]
        np.testing.assert_allclose(got, BROADBAND[case][spi.identifier], rtol=0, atol=1e-12)
    assert seen == list(BROADBAND[case])


def test_the_whole_frequency_range_is_the_broadband_statistic():
    """No filter is needed, so nothing is filtered or trimmed."""
    data = _data(_mixed(0, 200))
    want = PowerEnvelopeCorrelation().multivariate(data)
    got = PowerEnvelopeCorrelation(fmin=0, fmax=0.5).multivariate(data)
    np.testing.assert_array_equal(got, want)


# --------------------------------------------------------------------------
# Definition
# --------------------------------------------------------------------------

@pytest.mark.parametrize("band, btype, edges", [
    ((0, 0.2), "lowpass", 0.2),
    ((0.25, 0.5), "highpass", 0.25),
    ((0.1, 0.3), "bandpass", (0.1, 0.3)),
])
@pytest.mark.parametrize("log", [False, True])
def test_value_matches_a_direct_computation(band, btype, edges, log):
    # 1024 samples: a fast transform length, so no zero-padding.
    z = _mixed(2, 1024)
    sos = signal.butter(4, edges, btype=btype, output="sos", fs=1)
    impulse = np.zeros(5000)
    impulse[0] = 1
    energy = np.cumsum(signal.sosfilt(sos, impulse) ** 2)
    edge = 2 * (np.flatnonzero(energy >= 0.99 * energy[-1])[0] + 1)
    amp = np.abs(signal.hilbert(signal.sosfiltfilt(sos, z)))[:, edge:-edge]
    want = np.corrcoef(np.log(amp ** 2) if log else amp)
    got = PowerEnvelopeCorrelation(log=log, fmin=band[0], fmax=band[1]).multivariate(_data(z))
    off = ~np.eye(3, dtype=bool)
    np.testing.assert_allclose(got[off], want[off], atol=1e-9)


def test_band_is_in_the_units_of_fs():
    z = _mixed(3, 600)
    np.testing.assert_allclose(_pec(z, fs=200, fmin=20, fmax=60),
                               _pec(z, fmin=0.1, fmax=0.3), atol=1e-12)


@pytest.mark.parametrize("kwargs", VARIANTS)
def test_symmetric_with_nan_diagonal_and_pairwise(kwargs):
    z = _mixed(4, 500)
    spi = PowerEnvelopeCorrelation(fmin=0.1, fmax=0.3, **kwargs)
    A = spi.multivariate(_data(z))
    off = ~np.eye(3, dtype=bool)
    assert np.isnan(np.diag(A)).all() and np.isfinite(A[off]).all()
    np.testing.assert_allclose(A[off], A.T[off], atol=1e-12)
    # A pair's value does not depend on the other series, nor on their scale.
    pair = spi.multivariate(_data([5 * z[0], -z[2]]))[0, 1]
    assert pair == pytest.approx(A[0, 2], abs=1e-12)


# --------------------------------------------------------------------------
# What the band picks up
# --------------------------------------------------------------------------

def test_shared_envelope_on_different_carriers():
    rng = np.random.default_rng(10)
    n = 4000
    shared, other = _envelope(rng, n), _envelope(rng, n)
    x = shared * _carrier(rng, n, 0.31)
    coupled = shared * _carrier(rng, n, 0.40)
    independent = other * _carrier(rng, n, 0.40)
    noise = 0.05 * rng.standard_normal((3, n))
    x, coupled, independent = np.vstack([x, coupled, independent]) + noise
    for log in (False, True):
        assert _pec([x, coupled], fmin=0.25, log=log) > 0.9
        assert abs(_pec([x, independent], fmin=0.25, log=log)) < 0.25


def test_only_the_band_with_the_shared_envelope_responds():
    rng = np.random.default_rng(11)
    n = 6000
    shared = _envelope(rng, n)
    rows = [_envelope(rng, n) * _carrier(rng, n, f_low)
            + shared * _carrier(rng, n, f_high)
            + 0.05 * rng.standard_normal(n)
            for f_low, f_high in ((0.08, 0.33), (0.12, 0.40))]
    assert _pec(rows, fmin=0.25) > 0.9
    assert abs(_pec(rows, fmax=0.2)) < 0.2


def test_texture_coupling_is_carried_by_the_high_band():
    """Two series that change autocorrelation together, at a fixed variance.

    The innovations are independent, so only the regimes are shared. White
    noise has more power above 0.25 than an AR(1) of the same variance with
    coefficient 0.9, so the high-band amplitudes rise and fall together.
    """
    coupled, independent = [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        n = 2000
        state = _regimes(rng, n)
        coupled.append(_pec([_switching_ar1(rng, state) for _ in range(2)], fmin=0.25))
        independent.append(_pec([_switching_ar1(rng, _regimes(rng, n)) for _ in range(2)],
                                fmin=0.25))
    assert min(coupled) > 0.3
    assert abs(np.mean(independent)) < 0.15
    assert min(coupled) > max(independent) + 0.1


def test_orthogonalisation_removes_a_shared_band_limited_signal():
    """An instantaneous mixture is high without ``orth`` and near zero with it."""
    rng = np.random.default_rng(12)
    x, e = rng.standard_normal((2, 4000))
    rows = [x, x + 0.5 * e]
    assert _pec(rows, fmin=0.1, fmax=0.3) > 0.6
    assert abs(_pec(rows, fmin=0.1, fmax=0.3, orth=True)) < 0.1


def test_absolute_and_sign_with_a_band():
    """Envelopes in antiphase: negative, and folded by ``absolute`` with ``orth``."""
    rng = np.random.default_rng(13)
    n = 4000
    slow = np.sin(2 * np.pi * 0.003 * np.arange(n))
    rows = [(1.5 + slow) * _carrier(rng, n, 0.3), (1.5 - slow) * _carrier(rng, n, 0.41)]
    for log in (False, True):
        plain = PowerEnvelopeCorrelation(fmin=0.25, log=log)
        assert plain.multivariate(_data(rows))[0, 1] < -0.9
        assert plain.issigned() and "signed" in plain.labels
        signed = _pec(rows, fmin=0.25, log=log, orth=True)
        folded = PowerEnvelopeCorrelation(fmin=0.25, log=log, orth=True, absolute=True)
        assert signed < 0
        assert folded.multivariate(_data(rows))[0, 1] == pytest.approx(-signed, abs=1e-12)
        assert not folded.issigned() and "signed" not in folded.labels


# --------------------------------------------------------------------------
# Arguments and identifiers
# --------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, identifier", [
    (dict(fmin=0.25), "pec_fs-1_fmin-0-25_fmax-0-5"),
    (dict(fmax=0.25), "pec_fs-1_fmin-0_fmax-0-25"),
    (dict(fmin=0, fmax=0.25), "pec_fs-1_fmin-0_fmax-0-25"),
    (dict(fs=100, fmin=8, fmax=12.5), "pec_fs-100_fmin-8_fmax-12-5"),
    (dict(fs=100, fmin=8), "pec_fs-100_fmin-8_fmax-50"),
    (dict(orth=True, log=True, absolute=True, fmin=np.float64(0.1), fmax=0.3),
     "pec_orth_log_abs_fs-1_fmin-0-1_fmax-0-3"),
    (dict(fs=100), "pec"),
])
def test_identifier(kwargs, identifier):
    assert PowerEnvelopeCorrelation(**kwargs).identifier == identifier


@pytest.mark.parametrize("kwargs", [
    dict(fmin=-0.1, fmax=0.2),
    dict(fmin=0.3, fmax=0.2),
    dict(fmin=0.2, fmax=0.2),
    dict(fmin=0.1, fmax=0.6),
    dict(fmin=0.5),
    dict(fmax=0),
    dict(fmin=8, fmax=12),
    dict(fmin=np.nan),
    dict(fs=0, fmin=0.1),
    dict(fs=-1),
])
def test_invalid_band_is_refused_at_construction(kwargs):
    with pytest.raises(ValueError):
        PowerEnvelopeCorrelation(**kwargs)


def test_an_edge_at_nyquist_up_to_rounding_is_a_high_pass():
    z = _mixed(5, 400)
    for fmax in (0.5 * (1 - 1e-12), 0.5 * (1 + 1e-12)):
        assert _pec(z, fmin=0.25, fmax=fmax) == _pec(z, fmin=0.25)


# --------------------------------------------------------------------------
# Inputs it cannot handle
# --------------------------------------------------------------------------

@pytest.mark.parametrize("band", [(0, 0.25), (0.25, 0.5), (0.1, 0.3), (0.01, 0.05), (0, 0.48)])
def test_too_short_series_is_not_appropriate(band):
    _, pad, length = _envelope_band_filter(*band)
    shortest = max(8 * length, pad + 1)
    spi = PowerEnvelopeCorrelation(fmin=band[0], fmax=band[1])
    z = np.random.default_rng(6).standard_normal((2, shortest))
    assert np.isfinite(spi.multivariate(_data(z))[0, 1])
    with pytest.raises(NotAppropriate, match=rf"T >= {shortest} .*got T = {shortest - 1}\."):
        spi.multivariate(_data(z[:, 1:]))


@pytest.mark.parametrize("kwargs", VARIANTS)
@pytest.mark.parametrize("bad", ["nan", "inf", "constant"])
def test_unusable_series_gives_nan_for_its_pairs_only(bad, kwargs):
    """A non-finite series, or a constant one, which has only rounding error in the band."""
    z = _mixed(7, 500)
    spi = PowerEnvelopeCorrelation(fmin=0.25, **kwargs)
    clean = spi.multivariate(_data(z))
    if bad == "constant":
        z[1] = 0.1
    else:
        z[1, 100] = float(bad)
    A = spi.multivariate(unchecked_data(z))
    assert np.isnan(A[1]).all() and np.isnan(A[:, 1]).all()
    assert A[0, 2] == pytest.approx(clean[0, 2], abs=1e-12)


# --------------------------------------------------------------------------
# Through the Calculator
# --------------------------------------------------------------------------

def test_calculator_round_trip(tmp_path):
    path = tmp_path / "pec.yaml"
    path.write_text(yaml.safe_dump({".statistics.misc": {"PowerEnvelopeCorrelation": {
        "labels": ["undirected", "nonlinear", "bivariate", "time-dependent", "M11"],
        "configs": [{"labels": ["signed"]},
                    {"fmin": 0.25, "labels": ["signed"]},
                    {"orth": True, "fmin": 0.1, "fmax": 0.3, "labels": ["signed"]},
                    {"fmin": 0.01, "fmax": 0.05, "labels": ["signed"]}],
    }}}))
    z = _mixed(8, 400)
    calc = Calculator(dataset=Data(z, dim_order="ps"), config=str(path), verbose=False)
    calc.compute(progress=False)
    short = "pec_fs-1_fmin-0-01_fmax-0-05"
    assert set(calc.spis) == {"pec", "pec_fs-1_fmin-0-25_fmax-0-5",
                              "pec_orth_fs-1_fmin-0-1_fmax-0-3", short}
    assert calc.errors == {}
    assert set(calc.not_appropriate) == {short}
    off = ~np.eye(3, dtype=bool)
    for identifier, spi in calc.spis.items():
        table = calc.table[identifier].to_numpy(dtype=float)
        if identifier == short:
            assert np.isnan(table).all()
        else:
            direct = spi.multivariate(Data(z, dim_order="ps"))
            np.testing.assert_allclose(table[off], direct[off], atol=1e-12)
