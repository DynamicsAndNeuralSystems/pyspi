"""``TimeLaggedMutualInfo`` at a chosen lag, and its peak over a scan of lags.

A single ``lag`` estimates ``I(x_i(t); x_j(t + lag))`` on all ``T - lag`` sample
pairs. A scan (``max_lag``) estimates every lag on the same ``T - max_lag``
pairs and reports the largest value (``peak``) or the lag it occurs at
(``lag``). ``max_lag='AUTO'`` sets ten lags for each pair from the shorter of
the two correlation times. The estimates are compared with ``MutualInfo`` on windows cut by
hand, and the direction and lag are checked on pure delays, linear and
quadratic.
"""
import copy
import pickle
import re
import warnings
from importlib.resources import files

import numpy as np
import pytest
import yaml

from pyspi.base import NotAppropriate
from pyspi.calculator import Calculator
from pyspi.data import Data
from pyspi.quality import Quality
from pyspi.statistics.infotheory import MutualInfo, TimeLaggedMutualInfo

from unchecked_data import unchecked_data

ESTIMATORS = [
    dict(estimator="gaussian"),
    dict(estimator="kraskov"),
    dict(estimator="kraskov", dyn_corr_excl=3),
    dict(estimator="kernel"),
    dict(estimator="kernel", dyn_corr_excl=3),
]
OFF = ~np.eye(3, dtype=bool)


def _data(X):
    return Data(np.array(X, dtype=float), dim_order="ps")


def _series(T=200):
    """Three processes: persistent, driven by the first, and one with ties."""
    X = np.random.default_rng(42).standard_normal((3, T))
    for t in range(1, T):
        X[0, t] += 0.6 * X[0, t - 1]
    X[1, 1:] += 0.7 * X[0, :-1]
    X[2] = np.round(X[2], 1)
    return X


def _ar1(rng, T, phi, burn=200):
    e = rng.standard_normal(T + burn)
    x = np.zeros(T + burn)
    for t in range(1, T + burn):
        x[t] = phi * x[t - 1] + e[t]
    return x[burn:]


def _delayed(f, delay=5, T=1000, seed=0):
    """White ``x`` and ``y(t) = f(x(t - delay)) + noise``."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(T)
    y = 0.5 * rng.standard_normal(T)
    y[delay:] += f(x[:-delay])
    return _data([x, y])


def _both(data, **kwargs):
    """The value from x to y and from y to x."""
    spi = TimeLaggedMutualInfo(**kwargs)
    return spi.bivariate(data, i=0, j=1), spi.bivariate(data, i=1, j=0)


# ---------------------------------------------------------------------------
# The default: one sample
# ---------------------------------------------------------------------------

# (arguments, identifier, off-diagonal values of `_series()` in row order).
DEFAULTS = [
    (dict(estimator="gaussian"), "tlmi_gaussian",
     [0.19063268320724663, 5.171864592263296e-05, 0.019531940051559296,
      0.006647731666343749, 0.0002101077372970382, 0.0007128904539806364]),
    (dict(estimator="kraskov"), "tlmi_kraskov_NN-4",
     [0.1844967677082332, -0.01969154599950329, 0.029286962534876615,
      -0.09795766124827665, 0.03644602149795961, -0.010582320525882594]),
    (dict(estimator="kraskov", dyn_corr_excl="AUTO"), "tlmi_kraskov_NN-4_DCE-AUTO",
     [0.19250880795766978, -0.007717261119215557, 0.02326920950205036,
      -0.08962758630588219, 0.044664150943942715, -0.012042439542322647]),
    (dict(estimator="kernel"), "tlmi_kernel_W-0.5",
     [0.1842077050034111, 0.0017833918564597348, -0.03902679930835269,
      -0.05337021240152317, 0.020339527330757973, -0.06793602792766151]),
    (dict(estimator="kernel", dyn_corr_excl=3), "tlmi_kernel_W-0.5_DCE-3",
     [0.1880035557211583, 0.0017170621839043092, -0.0417008239693443,
      -0.046634661170433425, 0.022969548069809796, -0.0700549504551897]),
]


@pytest.mark.parametrize("kwargs, identifier, expected", DEFAULTS,
                         ids=[d[1] for d in DEFAULTS])
def test_the_default_is_one_sample(kwargs, identifier, expected):
    data = _data(_series())
    for lag in ({}, {"lag": 1}):
        spi = TimeLaggedMutualInfo(**kwargs, **lag)
        assert spi.identifier == identifier
        assert "timing" not in spi.labels
        A = spi.multivariate(data)
        assert np.isnan(np.diag(A)).all()
        np.testing.assert_allclose(A[OFF], expected, rtol=1e-9, atol=1e-13)
        pairs = [spi.bivariate(data, i=i, j=j) for i, j in np.argwhere(OFF)]
        np.testing.assert_allclose(pairs, expected, rtol=1e-9, atol=1e-13)


# ---------------------------------------------------------------------------
# Which samples each lag uses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lag", [1, 2, 5, 17])
def test_gaussian_at_a_lag_is_the_lagged_correlation(lag):
    data = _data(_series())
    z = data.to_numpy(squeeze=True)
    A = TimeLaggedMutualInfo(lag=lag).multivariate(data)
    for i, j in np.argwhere(OFF):
        r = np.corrcoef(z[i, :-lag], z[j, lag:])[0, 1]
        assert A[i, j] == pytest.approx(-0.5 * np.log(1 - r ** 2), abs=1e-7)


@pytest.mark.parametrize("kwargs", ESTIMATORS, ids=str)
def test_a_lag_uses_every_pair_and_a_scan_the_same_pairs_at_each_lag(kwargs):
    """Against ``MutualInfo`` on the windows, whose ``x`` leads by the lag."""
    data = _data(_series())
    z = data.to_numpy(squeeze=True)
    T, L = z.shape[1], 6
    mi = MutualInfo(**kwargs)

    def window(i, j, lag, n):
        return mi.bivariate(unchecked_data([z[i, :n], z[j, lag:lag + n]]), i=0, j=1)

    single = TimeLaggedMutualInfo(lag=4, **kwargs).multivariate(data)
    peak = TimeLaggedMutualInfo(max_lag=L, **kwargs).multivariate(data)
    at = TimeLaggedMutualInfo(max_lag=L, statistic="lag", **kwargs).multivariate(data)
    for A in (single, peak, at):
        assert np.isnan(np.diag(A)).all()
    for i, j in np.argwhere(OFF):
        assert single[i, j] == pytest.approx(window(i, j, 4, T - 4), abs=1e-10)
        profile = [window(i, j, l, T - L) for l in range(1, L + 1)]
        assert peak[i, j] == pytest.approx(max(profile), abs=1e-10)
        assert at[i, j] == 1 + np.argmax(profile)


@pytest.mark.parametrize("kwargs", ESTIMATORS, ids=str)
@pytest.mark.parametrize("scan", [dict(lag=3), dict(max_lag=4),
                                  dict(max_lag=4, statistic="lag")], ids=str)
def test_bivariate_and_multivariate_agree(kwargs, scan):
    data = _data(_series())
    spi = TimeLaggedMutualInfo(**scan, **kwargs)
    A = spi.multivariate(data)
    pairs = [spi.bivariate(data, i=i, j=j) for i, j in np.argwhere(OFF)]
    assert all(isinstance(v, float) for v in pairs)
    np.testing.assert_allclose(A[OFF], pairs, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kwargs", ESTIMATORS, ids=str)
def test_a_scan_of_one_lag_drops_no_samples(kwargs):
    data = _data(_series())
    np.testing.assert_array_equal(
        TimeLaggedMutualInfo(max_lag=1, **kwargs).multivariate(data),
        TimeLaggedMutualInfo(**kwargs).multivariate(data))


@pytest.mark.parametrize("kwargs", ESTIMATORS, ids=str)
def test_an_exact_tie_goes_to_the_shortest_lag(kwargs):
    """A target of period 3 has identical windows at lags l and l + 3."""
    rng = np.random.default_rng(3)
    data = _data([rng.standard_normal(60), np.tile([0.0, 1.0, 2.5], 20)])
    short, long = (TimeLaggedMutualInfo(max_lag=L, statistic="lag", **kwargs)
                   .bivariate(unchecked_data(data.to_numpy(squeeze=True)[:, :T]),
                              i=0, j=1)
                   for L, T in ((3, 53), (9, 59)))
    assert long == short
    assert long in (1, 2, 3)


# ---------------------------------------------------------------------------
# Delayed coupling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("estimator", ["gaussian", "kraskov", "kernel"])
def test_a_linear_delay_is_found_with_its_direction_and_lag(estimator):
    data = _delayed(lambda x: x)
    forward, backward = _both(data, estimator=estimator, max_lag=10)
    # The noise-free value is 0.5 ln(1 + 1 / 0.25) = 0.80 nats.
    assert 0.6 < forward < 1.0
    assert abs(backward) < 0.06
    assert _both(data, estimator=estimator, max_lag=10, statistic="lag")[0] == 5
    assert abs(_both(data, estimator=estimator)[0]) < 0.06
    assert _both(data, estimator=estimator, lag=5)[0] == pytest.approx(
        forward, abs=0.02)


@pytest.mark.parametrize("seed", range(3))
def test_a_quadratic_delay_is_found_by_the_nonlinear_peak_only(seed):
    data = _delayed(np.square, seed=seed)
    forward, backward = _both(data, estimator="kraskov", max_lag=10)
    assert forward > 0.6
    assert abs(backward) < 0.06
    assert _both(data, estimator="kraskov", max_lag=10, statistic="lag")[0] == 5
    assert abs(_both(data, estimator="kraskov")[0]) < 0.06
    assert _both(data, estimator="gaussian", max_lag=10)[0] < 0.02


# (generator, arguments, bound on the mean peak, bound on any one peak).
INDEPENDENT = [
    ("white", {}, 0.05, 0.1),
    ("white", dict(dyn_corr_excl="AUTO"), 0.05, 0.1),
    ("ar1", {}, 0.1, 0.15),
    ("ar1", dict(dyn_corr_excl="AUTO"), 0.04, 0.1),
]


@pytest.mark.parametrize("kind, window, mean_bound, bound", INDEPENDENT)
def test_the_peak_stays_small_for_independent_series(kind, window, mean_bound, bound):
    spi = TimeLaggedMutualInfo(estimator="kraskov", max_lag=10, **window)
    peaks = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        X = (rng.standard_normal((2, 1000)) if kind == "white"
             else [_ar1(rng, 1000, 0.9) for _ in range(2)])
        peaks.append(spi.bivariate(_data(X), i=0, j=1))
    assert abs(np.mean(peaks)) < mean_bound
    assert np.max(np.abs(peaks)) < bound


# ---------------------------------------------------------------------------
# Arguments, identifiers and labels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, identifier, timing", [
    (dict(lag=5), "tlmi_gaussian_lag-5", False),
    (dict(lag=5, estimator="kraskov"), "tlmi_kraskov_NN-4_lag-5", False),
    (dict(lag=5, estimator="kraskov", dyn_corr_excl="AUTO"),
     "tlmi_kraskov_NN-4_DCE-AUTO_lag-5", False),
    (dict(lag=2, estimator="kernel", kernel_width=0.25),
     "tlmi_kernel_W-0.25_lag-2", False),
    (dict(max_lag=10), "tlmi_peak_L-10_gaussian", False),
    (dict(max_lag=10, statistic="lag"), "tlmi_lag_L-10_gaussian", True),
    (dict(max_lag=10, statistic="peak", estimator="kraskov"),
     "tlmi_peak_L-10_kraskov_NN-4", False),
    (dict(max_lag=10, statistic="lag", estimator="kraskov", dyn_corr_excl="AUTO"),
     "tlmi_lag_L-10_kraskov_NN-4_DCE-AUTO", True),
    (dict(max_lag=10, estimator="kernel", kernel_width=0.25),
     "tlmi_peak_L-10_kernel_W-0.25", False),
    (dict(max_lag=10, statistic="lag", estimator="kernel", dyn_corr_excl=3),
     "tlmi_lag_L-10_kernel_W-0.5_DCE-3", True),
    (dict(max_lag="AUTO"), "tlmi_peak_L-AUTO_gaussian", False),
    (dict(max_lag="AUTO", statistic="lag"), "tlmi_lag_L-AUTO_gaussian", True),
    (dict(max_lag="AUTO", estimator="kraskov", dyn_corr_excl="AUTO"),
     "tlmi_peak_L-AUTO_kraskov_NN-4_DCE-AUTO", False),
    (dict(max_lag="AUTO", statistic="lag", estimator="kernel"),
     "tlmi_lag_L-AUTO_kernel_W-0.5", True),
])
def test_identifiers_and_labels(kwargs, identifier, timing):
    spi = TimeLaggedMutualInfo(**kwargs)
    assert spi.identifier == identifier
    assert ("timing" in spi.labels) == timing
    assert spi.directedness() == "directed"
    assert not spi.issigned()
    linear = kwargs.get("estimator", "gaussian") == "gaussian"
    assert ("linear" in spi.labels, "nonlinear" in spi.labels) == (linear, not linear)
    # The class itself is not changed by an instance.
    assert TimeLaggedMutualInfo.identifier == "tlmi"
    assert "timing" not in TimeLaggedMutualInfo.labels


@pytest.mark.parametrize("kwargs, error, match", [
    (dict(lag=0), ValueError, "lag must be >= 1"),
    (dict(lag=-2), ValueError, "lag must be >= 1"),
    (dict(lag=2.0), TypeError, "lag must be an integer"),
    (dict(lag=True), TypeError, "lag must be an integer"),
    (dict(max_lag=0), ValueError, "max_lag must be >= 1"),
    (dict(max_lag=2.5), TypeError, "max_lag must be an integer"),
    (dict(max_lag=True), TypeError, "max_lag must be an integer"),
    (dict(max_lag="auto"), TypeError, "max_lag must be an integer.*got 'auto'"),
    (dict(max_lag="AUTO "), TypeError, "max_lag must be an integer.*got 'AUTO '"),
    (dict(max_lag="10"), TypeError, "max_lag must be an integer.*got '10'"),
    (dict(lag=2, max_lag="AUTO"), ValueError, "cannot be given together"),
    (dict(max_lag="AUTO", statistic="mean"), ValueError, "Unknown statistic 'mean'"),
    (dict(lag=2, max_lag=5), ValueError, "cannot be given together"),
    (dict(lag=1, max_lag=5), ValueError, "cannot be given together"),
    (dict(max_lag=5, statistic="mean"), ValueError, "Unknown statistic 'mean'"),
    (dict(statistic="peak"), ValueError, "without max_lag"),
    (dict(lag=3, statistic="lag"), ValueError, "without max_lag"),
])
def test_invalid_arguments_are_refused(kwargs, error, match):
    with pytest.raises(error, match=match):
        TimeLaggedMutualInfo(**kwargs)


@pytest.mark.parametrize("estimator", ["gaussian", "kraskov", "kernel"])
def test_copies_keep_the_scan(estimator):
    data = _data(_series())
    spi = TimeLaggedMutualInfo(estimator=estimator, max_lag=4, statistic="lag")
    for twin in (copy.deepcopy(spi), pickle.loads(pickle.dumps(spi))):
        assert (twin.identifier, twin.labels) == (spi.identifier, spi.labels)
        np.testing.assert_array_equal(twin.multivariate(data), spi.multivariate(data))


# ---------------------------------------------------------------------------
# Input it cannot handle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, fewest", [
    (dict(estimator="gaussian"), 3),
    (dict(estimator="kraskov"), 5),
    (dict(estimator="kraskov", dyn_corr_excl=2), 9),
], ids=str)
@pytest.mark.parametrize("scan", [dict(lag=10), dict(max_lag=10),
                                  dict(max_lag=10, statistic="lag")], ids=str)
def test_the_shortest_series(kwargs, fewest, scan):
    """``fewest`` sample pairs suffice at the longest lag, and one less does not."""
    X = np.random.default_rng(5).standard_normal((2, 40))
    spi = TimeLaggedMutualInfo(**kwargs, **scan)
    enough, short = _data(X[:, :10 + fewest]), _data(X[:, :10 + fewest - 1])
    assert np.isfinite(spi.bivariate(enough, i=0, j=1))
    assert np.isfinite(spi.multivariate(enough)[~np.eye(2, dtype=bool)]).all()
    for refused in (lambda: spi.bivariate(short, i=0, j=1),
                    lambda: spi.multivariate(short)):
        with pytest.raises(NotAppropriate, match=rf"\b(n|N) ?= ?{fewest - 1}\b"):
            refused()


@pytest.mark.parametrize("estimator", ["gaussian", "kraskov", "kernel"])
@pytest.mark.parametrize("scan", [dict(lag=10), dict(max_lag=10)], ids=str)
@pytest.mark.parametrize("T", [6, 10])
def test_a_series_no_longer_than_the_lag_is_not_appropriate(estimator, scan, T):
    data = _data(np.random.default_rng(5).standard_normal((2, T)))
    spi = TimeLaggedMutualInfo(estimator=estimator, **scan)
    for refused in (lambda: spi.bivariate(data, i=0, j=1),
                    lambda: spi.multivariate(data)):
        with pytest.raises(NotAppropriate, match=rf"lag of 10 .* T = {T} "):
            refused()


def test_a_pair_refused_at_one_scanned_lag_is_refused():
    """Every joint kernel box is empty at lag 2 alone."""
    x = [0.0, 0.0, 5.0, 10.0]
    y = [9.0, 0.0, 0.1, 5.0, -5.0, 3.0]
    data = unchecked_data([x + [1.0, 2.0], y])
    kwargs = dict(estimator="kernel", kernel_width=0.1)
    windows = [unchecked_data([x, y[l:l + 4]]) for l in (1, 2)]
    assert np.isfinite(MutualInfo(**kwargs).bivariate(windows[0], i=0, j=1))
    with pytest.raises(NotAppropriate):
        MutualInfo(**kwargs).bivariate(windows[1], i=0, j=1)
    for statistic in ("peak", "lag"):
        spi = TimeLaggedMutualInfo(max_lag=2, statistic=statistic, **kwargs)
        with pytest.raises(NotAppropriate, match=(
                r"At lag 2 of 1 to 2, with T - max_lag = 6 - 2 = 4 sample pairs")):
            spi.bivariate(data, i=0, j=1)


@pytest.mark.parametrize("scan", [dict(lag=3), dict(max_lag=4),
                                  dict(max_lag=4, statistic="lag")], ids=str)
def test_nan_input(scan):
    X = _series()
    X[1, 100] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        _data(X)
    data = unchecked_data(X)
    A = TimeLaggedMutualInfo(**scan).multivariate(data)
    clean = np.zeros((3, 3), dtype=bool)
    clean[0, 2] = clean[2, 0] = True
    np.testing.assert_array_equal(np.isfinite(A), clean)
    for estimator in ("kraskov", "kernel"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            A = TimeLaggedMutualInfo(estimator=estimator, **scan).multivariate(data)
        np.testing.assert_array_equal(np.isfinite(A), clean)


# ---------------------------------------------------------------------------
# Through the Calculator
# ---------------------------------------------------------------------------

def _calculator(tmp_path, X, configs):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({".statistics.infotheory": {
        "TimeLaggedMutualInfo": {
            "labels": ["directed", "bivariate", "time-dependent", "MXX"],
            "configs": configs}}}))
    calc = Calculator(dataset=_data(X), config=str(config), verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc.compute(progress=False)
    return calc


def test_through_the_calculator(tmp_path):
    X = np.random.default_rng(9).standard_normal((3, 400))
    X[1, 5:] += X[0, :-5] ** 2
    calc = _calculator(tmp_path, X, [
        dict(estimator="kraskov"),
        dict(estimator="kraskov", lag=5),
        dict(estimator="kraskov", max_lag=8),
        dict(estimator="kraskov", max_lag=8, statistic="lag")])
    kinds = {"tlmi_kraskov_NN-4": "strength",
             "tlmi_kraskov_NN-4_lag-5": "strength",
             "tlmi_peak_L-8_kraskov_NN-4": "strength",
             "tlmi_lag_L-8_kraskov_NN-4": "timing"}
    assert set(calc.spis) == set(kinds)
    assert not calc.errors and not calc.not_appropriate
    for key, kind in kinds.items():
        labels = calc.spis[key].labels
        assert [k for k in ("strength", "timing", "profile") if k in labels] == [kind]
        A = calc.table[key].to_numpy(dtype=float)
        assert np.isnan(np.diag(A)).all()
        assert np.isfinite(A[OFF]).all()
        assert not np.allclose(A[OFF], A.T[OFF])
    peak = calc.table["tlmi_peak_L-8_kraskov_NN-4"].to_numpy(dtype=float)
    lag = calc.table["tlmi_lag_L-8_kraskov_NN-4"].to_numpy(dtype=float)
    # Row = source, column = target.
    assert np.nanargmax(peak) == 1
    assert lag[0, 1] == 5
    assert set(lag[OFF]) <= set(range(1, 9))


def test_a_short_series_is_not_appropriate_in_the_calculator(tmp_path):
    X = np.random.default_rng(9).standard_normal((3, 12))
    calc = _calculator(tmp_path, X, [
        dict(estimator=e, max_lag=10) for e in ("gaussian", "kraskov")])
    assert not calc.errors
    for key in ("tlmi_peak_L-10_gaussian", "tlmi_peak_L-10_kraskov_NN-4"):
        assert (calc.quality[key].to_numpy() == Quality.NAN).all()
        assert calc.table[key].isna().to_numpy().all()
        assert key in calc.not_appropriate


# ---------------------------------------------------------------------------
# max_lag="AUTO": lags set by the correlation times of the pair
# ---------------------------------------------------------------------------

def _smooth(rng, T, tau):
    """Smoothed noise with autocorrelation close to ``exp(-(k / tau)^2)``."""
    k = np.arange(-5 * tau, 5 * tau + 1)
    x = np.convolve(rng.standard_normal(T + 10 * tau),
                    np.exp(-2 * (k / tau) ** 2), "valid")
    return (x - x.mean()) / x.std()


def _correlation_time(x):
    """First lag at which the biased sample autocorrelation is below 1/e."""
    x = x - x.mean()
    for k in range(1, len(x) // 4 + 1):
        if x[:-k] @ x[k:] < np.exp(-1) * (x @ x):
            return k
    return len(x) // 4


def _grid(z, i, j):
    """The lags for processes ``i`` and ``j`` of ``z``, by the stated rule."""
    tau = min(_correlation_time(z[i]), _correlation_time(z[j]))
    R = max(10, min(3 * tau, z.shape[1] // 10))
    return np.unique(np.rint(np.linspace(1, R, 10)).astype(int))


def _mixed(T=600):
    """Slow, slower and fast processes, whose pairs have different scans."""
    rng = np.random.default_rng(11)
    return _data([_ar1(rng, T, 0.9), _smooth(rng, T, 15), _smooth(rng, T, 9),
                  rng.standard_normal(T)])


@pytest.mark.parametrize("kwargs", ESTIMATORS + [
    dict(estimator="kraskov", dyn_corr_excl="AUTO")], ids=str)
@pytest.mark.parametrize("statistic", ["peak", "lag"])
def test_auto_is_ten_lags_for_short_correlation_times(kwargs, statistic):
    data = _data(_series())
    z = data.to_numpy(squeeze=True)
    assert max(_correlation_time(x) for x in z) <= 3
    auto, ten = (TimeLaggedMutualInfo(max_lag=L, statistic=statistic, **kwargs)
                 for L in ("AUTO", 10))
    np.testing.assert_array_equal(auto.multivariate(data), ten.multivariate(data))
    for i, j in np.argwhere(OFF):
        assert auto.bivariate(data, i=i, j=j) == ten.bivariate(data, i=i, j=j)


@pytest.mark.parametrize("make, T, times, reach", [
    # The scan reaches 3 tau, or T // 10 if that is less.
    (lambda rng, T: _ar1(rng, T, 0.95), 2000, (12, 30), None),
    (lambda rng, T: _smooth(rng, T, 15), 2000, (12, 18), None),
    (lambda rng, T: _ar1(rng, T, 0.95), 300, (8, 30), 30),
    (lambda rng, T: _smooth(rng, T, 15), 250, (9, 20), 25),
    # A tenth of the series is less than ten lags: the scan 1 .. 10.
    (lambda rng, T: _smooth(rng, T, 15), 90, (4, 22), 10),
    # A short trend stays above 1/e over the T // 4 lags searched.
    (lambda rng, T: np.arange(T) + 0.1 * rng.standard_normal(T), 15, (3, 3), 10),
], ids=["ar1", "smooth", "ar1-capped", "smooth-capped", "short", "trend"])
def test_the_auto_grid(make, T, times, reach):
    rng = np.random.default_rng(4)
    data = _data([make(rng, T), make(rng, T)])
    z = data.to_numpy(squeeze=True)
    spi = TimeLaggedMutualInfo(max_lag="AUTO")
    taus = [spi._correlation_time(data, i) for i in range(2)]
    assert taus == [_correlation_time(x) for x in z]
    assert all(times[0] <= tau <= times[1] for tau in taus)
    if reach is None:
        reach = 3 * min(taus)
        assert 10 < reach < T // 10
    assert spi._reach(data, 0, 1) == spi._reach(data, 1, 0) == reach
    lags = spi._lags(reach)
    np.testing.assert_array_equal(lags, _grid(z, 0, 1))
    assert (lags[0], lags[-1], len(lags)) == (1, reach, 10)


@pytest.mark.parametrize("reach, lags", [
    (10, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    (12, [1, 2, 3, 5, 6, 7, 8, 10, 11, 12]),
    (46, [1, 6, 11, 16, 21, 26, 31, 36, 41, 46]),
    (100, [1, 12, 23, 34, 45, 56, 67, 78, 89, 100]),
])
def test_the_auto_lags_are_evenly_spaced(reach, lags):
    assert TimeLaggedMutualInfo(max_lag="AUTO")._lags(reach) == lags


def test_the_auto_grid_follows_the_faster_series():
    data = _mixed()
    z = data.to_numpy(squeeze=True)
    spi = TimeLaggedMutualInfo(max_lag="AUTO")
    reaches = set()
    for i, j in np.argwhere(~np.eye(4, dtype=bool)):
        reach = spi._reach(data, i, j)
        assert reach == spi._reach(data, j, i)
        np.testing.assert_array_equal(spi._lags(reach), _grid(z, i, j))
        reaches.add(reach)
        if 3 in (i, j):
            assert spi._lags(reach) == list(range(1, 11))
    assert len(reaches) >= 3


@pytest.mark.parametrize("kwargs", ESTIMATORS, ids=str)
def test_an_auto_scan_uses_the_same_pairs_at_each_lag(kwargs):
    """Against ``MutualInfo`` on the ``T - R`` pairs of each lag, ``x`` leading."""
    data = _mixed()
    z = data.to_numpy(squeeze=True)
    T, off = z.shape[1], ~np.eye(4, dtype=bool)
    mi = MutualInfo(**kwargs)
    spis = [TimeLaggedMutualInfo(max_lag="AUTO", statistic=s, **kwargs)
            for s in ("peak", "lag")]
    peak, at = (spi.multivariate(data) for spi in spis)
    for A, spi in zip((peak, at), spis):
        assert np.isnan(np.diag(A)).all()
        pairs = [spi.bivariate(data, i=i, j=j) for i, j in np.argwhere(off)]
        assert all(isinstance(v, float) for v in pairs)
        np.testing.assert_allclose(A[off], pairs, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(A, spi.multivariate(data))
    for i, j in np.argwhere(off):
        lags = _grid(z, i, j)
        n = T - lags[-1]
        profile = [mi.bivariate(unchecked_data([z[i, :n], z[j, l:l + n]]), i=0, j=1)
                   for l in lags]
        assert peak[i, j] == pytest.approx(max(profile), abs=1e-10)
        assert at[i, j] == lags[np.argmax(profile)]


@pytest.mark.parametrize("f", [np.square, np.abs], ids=["square", "abs"])
@pytest.mark.parametrize("seed", range(3))
def test_auto_finds_a_long_nonlinear_delay_of_a_slow_source(f, seed):
    rng = np.random.default_rng(seed)
    T, delay = 1000, 25
    x = _smooth(rng, T + delay, 15)
    y = f(x[:-delay]) + 0.1 * rng.standard_normal(T)
    data = _data([x[delay:], y])
    kwargs = dict(estimator="kraskov", dyn_corr_excl="AUTO")
    forward, backward = _both(data, max_lag="AUTO", **kwargs)
    assert forward > 1.0
    assert abs(backward) < 0.12
    assert forward > _both(data, max_lag=10, **kwargs)[0] + 0.9
    lags = _grid(data.to_numpy(squeeze=True), 0, 1)
    nearest = np.argmin(np.abs(lags - delay))
    at = _both(data, max_lag="AUTO", statistic="lag", **kwargs)[0]
    assert at in lags[max(nearest - 1, 0):nearest + 2]


def test_the_auto_peak_stays_small_for_independent_slow_series():
    spi = TimeLaggedMutualInfo(estimator="kraskov", max_lag="AUTO",
                               dyn_corr_excl="AUTO")
    peaks = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        data = _data([_smooth(rng, 1000, 15), _smooth(rng, 1000, 15)])
        assert spi._reach(data, 0, 1) > 25
        peaks.append(spi.bivariate(data, i=0, j=1))
    assert abs(np.mean(peaks)) < 0.05
    assert np.max(np.abs(peaks)) < 0.15


def test_auto_reads_each_autocorrelation_once(monkeypatch):
    from pyspi.statistics import basic
    calls = []
    acf = basic.acf
    monkeypatch.setattr(basic, "acf", lambda x: calls.append(1) or acf(x))
    data = _mixed()
    for estimator in ("gaussian", "kernel"):
        TimeLaggedMutualInfo(estimator=estimator, max_lag="AUTO").multivariate(data)
    assert len(calls) == data.n_processes


@pytest.mark.parametrize("estimator", ["gaussian", "kraskov", "kernel"])
@pytest.mark.parametrize("statistic", ["peak", "lag"])
def test_copies_keep_the_auto_scan(estimator, statistic):
    data = _mixed(300)
    spi = TimeLaggedMutualInfo(estimator=estimator, max_lag="AUTO",
                               statistic=statistic)
    A = spi.multivariate(data)
    for twin in (copy.deepcopy(spi), pickle.loads(pickle.dumps(spi))):
        assert (twin.identifier, twin.labels) == (spi.identifier, spi.labels)
        np.testing.assert_array_equal(twin.multivariate(data), A)
        np.testing.assert_array_equal(twin.multivariate(_mixed(300)), A)


@pytest.mark.parametrize("estimator", ["gaussian", "kraskov", "kernel"])
def test_auto_is_not_appropriate_for_a_constant_process(estimator):
    X = _series()
    X[1] = 0.1
    data = unchecked_data(X)
    spi = TimeLaggedMutualInfo(estimator=estimator, max_lag="AUTO")
    for i, j in ((0, 1), (1, 0)):
        with pytest.raises(NotAppropriate, match="process 1 is constant"):
            spi.bivariate(data, i=i, j=j)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        A = spi.multivariate(data)
    clean = np.zeros((3, 3), dtype=bool)
    clean[0, 2] = clean[2, 0] = True
    np.testing.assert_array_equal(np.isfinite(A), clean)
    with pytest.raises(NotAppropriate, match="is constant"):
        spi.multivariate(unchecked_data(np.ones((2, 100))))


@pytest.mark.parametrize("kwargs, T, match", [
    (dict(estimator="gaussian"), 6, "lag of 10 .* T = 6 "),
    (dict(estimator="kraskov"), 10, "lag of 10 .* T = 10 "),
    (dict(estimator="kernel"), 10, "lag of 10 .* T = 10 "),
    (dict(estimator="gaussian"), 12, "n = 2 samples .* up to 10 samples later"),
    (dict(estimator="kraskov"), 14, r"N=4 .* At lag 1 of 1 to 10, with "
     r"T - R = 14 - 10 = 4 sample pairs, where R = 10 is the longest lag"),
])
def test_auto_is_not_appropriate_for_a_short_series(kwargs, T, match):
    data = _data(np.random.default_rng(5).standard_normal((2, T)))
    spi = TimeLaggedMutualInfo(max_lag="AUTO", **kwargs)
    for refused in (lambda: spi.bivariate(data, i=0, j=1),
                    lambda: spi.multivariate(data)):
        with pytest.raises(NotAppropriate) as err:
            refused()
        assert re.search(match, str(err.value).replace("(", ""))


def test_an_auto_refusal_names_the_reach_of_its_pair():
    data = _mixed()
    spi = TimeLaggedMutualInfo(max_lag="AUTO", estimator="kraskov",
                               dyn_corr_excl=300)
    reach = _grid(data.to_numpy(squeeze=True), 0, 1)[-1]
    assert reach > 10
    with pytest.raises(NotAppropriate, match=(
            rf"At lag 1 of 1 to {reach}, with T - R = 600 - {reach} = "
            rf"{600 - reach} sample pairs, where R = {reach} is the longest")):
        spi.bivariate(data, i=0, j=1)


def test_auto_through_the_calculator(tmp_path):
    rng = np.random.default_rng(2)
    x = _smooth(rng, 625, 15)
    X = [x[25:], x[:-25] ** 2 + 0.1 * rng.standard_normal(600),
         rng.standard_normal(600)]
    calc = _calculator(tmp_path, X, [
        dict(estimator="kraskov", max_lag="AUTO", dyn_corr_excl="AUTO"),
        dict(estimator="kraskov", max_lag="AUTO", statistic="lag")])
    assert not calc.errors and not calc.not_appropriate
    peak = calc.table["tlmi_peak_L-AUTO_kraskov_NN-4_DCE-AUTO"].to_numpy(dtype=float)
    lag = calc.table["tlmi_lag_L-AUTO_kraskov_NN-4"].to_numpy(dtype=float)
    # Row = source, column = target.
    assert np.nanargmax(peak) == 1
    assert 20 <= lag[0, 1] <= 30


def test_the_scans_in_the_bundled_configs():
    """Two scans over lags 1 to 10 in ``full`` only, and none with 'AUTO'."""
    configs = [f for f in (files("pyspi") / "configs").iterdir()
               if f.name.endswith(".yaml")]
    assert configs
    for config in configs:
        scans = [
            (kwargs["statistic"], kwargs["max_lag"])
            for module in yaml.safe_load(config.read_text(encoding="utf-8")).values()
            for kwargs in ((module or {}).get("TimeLaggedMutualInfo") or {}).get("configs") or []
            if {"max_lag", "statistic"} & set(kwargs or {})]
        expected = [("peak", 10), ("lag", 10)] if config.name == "full.yaml" else []
        assert scans == expected, config.name
