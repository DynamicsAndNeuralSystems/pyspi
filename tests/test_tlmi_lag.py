"""``TimeLaggedMutualInfo`` at a chosen lag, and its peak over a scan of lags.

A single ``lag`` estimates ``I(x_i(t); x_j(t + lag))`` on all ``T - lag`` sample
pairs. A scan (``max_lag``) estimates every lag on the same ``T - max_lag``
pairs and reports the largest value (``peak``) or the lag it occurs at
(``lag``). The estimates are compared with ``MutualInfo`` on windows cut by
hand, and the direction and lag are checked on pure delays, linear and
quadratic.
"""
import copy
import pickle
import warnings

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
