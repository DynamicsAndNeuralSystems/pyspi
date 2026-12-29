"""``FeatureMutualInfo`` and ``FeaturePairMutualInfo``: windowed-feature MI.

``fmi`` is the mutual information between a feature of the source's window
ending at ``t`` and the target at ``t + 1``; ``ffmi`` is that between the same
feature of both processes over the same windows. The features are compared with
a loop over windows, the alignment with a target built from the feature series,
and the estimates with the correlation formula and a direct KSG call.
"""
import copy
import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

import pyspi
from pyspi.base import NotAppropriate
from pyspi.calculator import Calculator, load_spis_from_yaml, resolve_config
from pyspi.data import Data
from pyspi.quality import Quality
from pyspi.statistics import infotheory
from pyspi.statistics.infotheory import (
    FeatureMutualInfo, FeaturePairMutualInfo, _gaussian_mi_from_r, _ksg_mi_pair,
    _window_feature)

from unchecked_data import unchecked_data

FEATURES = ["mean", "sd", "acf1", "skewness", "trev"]
CLASSES = [FeatureMutualInfo, FeaturePairMutualInfo]
ESTIMATORS = ["gaussian", "kraskov"]
CAP = float(_gaussian_mi_from_r(1.0))


def _data(X):
    return Data(np.array(X, dtype=float), dim_order="ps")


def _series(M=4, T=300, seed=42):
    """Persistent skewed processes, each driven by the one before."""
    rng = np.random.default_rng(seed)
    X = rng.standard_exponential((M, T))
    for t in range(1, T):
        X[:, t] += 0.5 * X[:, t - 1]
        X[1:, t] += 0.4 * X[:-1, t - 1]
    return X


def _drifting_ar1(rng, T, timescale=100):
    """An AR(1) whose coefficient drifts at random between -0.9 and 0.9."""
    drift = np.convolve(rng.standard_normal(T + timescale - 1),
                        np.hanning(timescale), mode="valid")
    phi = 0.9 * np.tanh(2 * drift / drift.std())
    e = rng.standard_normal(T)
    x = np.zeros(T)
    x[0] = e[0]
    for t in range(1, T):
        x[t] = phi[t] * x[t - 1] + np.sqrt(1 - phi[t] ** 2) * e[t]
    return x


def _follow(x, feature, window, rng, noise=0.0):
    """``y(t + 1)`` = the standardised feature of ``x``'s window ending at ``t``."""
    z = _window_feature(x, feature, window)[:-1]
    y = rng.standard_normal(x.size)
    y[window:] = (z - z.mean()) / z.std() + noise * y[window:]
    return y


def _loop_feature(x, feature, window):
    """The definitions, one window and one sample at a time."""
    out = []
    for s in range(len(x) - window + 1):
        v = [float(u) for u in x[s:s + window]]
        w = len(v)
        m = sum(v) / w
        var = sum((u - m) ** 2 for u in v) / w
        out.append({
            "mean": lambda: m,
            "sd": lambda: var ** 0.5,
            "acf1": lambda: (sum((v[i] - m) * (v[i + 1] - m) for i in range(w - 1))
                             / sum((u - m) ** 2 for u in v)),
            "skewness": lambda: (sum((u - m) ** 3 for u in v) / w) / var ** 1.5,
            "trev": lambda: sum((v[i + 1] - v[i]) ** 3 for i in range(w - 1)) / (w - 1),
        }[feature]())
    return np.array(out)


# ---------------------------------------------------------------------------
# The features
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("window", [5, 12, 50])
@pytest.mark.parametrize("feature", FEATURES)
def test_each_feature_is_its_definition(feature, window):
    x = _series(1, 130)[0]
    z = _window_feature(x, feature, window)
    assert z.shape == (130 - window + 1,)
    np.testing.assert_allclose(z, _loop_feature(x, feature, window),
                               rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("feature", FEATURES)
def test_a_feature_does_not_depend_on_the_block_size(feature, monkeypatch):
    x = _series(1, 130)[0]
    whole = _window_feature(x, feature, 10)
    monkeypatch.setattr(infotheory, "_WINDOW_CHUNK", 70)
    np.testing.assert_allclose(_window_feature(x, feature, 10), whole,
                               rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("level", [0.0, 0.1, -1.7])
def test_the_features_of_a_window_of_equal_values(level):
    x = np.random.default_rng(0).standard_normal(60)
    x[20:41] = level
    flat = np.zeros(51, dtype=bool)
    flat[20:32] = True
    for feature in ("acf1", "skewness"):
        z = _window_feature(x, feature, 10)
        np.testing.assert_array_equal(np.isnan(z), flat)
    for feature in ("sd", "trev"):
        z = _window_feature(x, feature, 10)
        np.testing.assert_array_equal(z == 0, flat)


# ---------------------------------------------------------------------------
# Which samples are paired
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("feature", FEATURES)
def test_the_window_ends_one_sample_before_the_target(feature):
    rng = np.random.default_rng(1)
    x = rng.standard_normal(600)
    y = _follow(x, feature, 10, rng)
    spi = FeatureMutualInfo(feature=feature, window=10)

    def value(target):
        return spi.bivariate(_data([x, target]), i=0, j=1)

    assert value(y) == pytest.approx(CAP, abs=1e-6)
    for shift in (-1, 1):
        assert value(np.roll(y, shift)) < CAP - 3


@pytest.mark.parametrize("feature", FEATURES)
def test_the_gaussian_estimate_is_the_correlation_formula(feature):
    data = _data(_series())
    x = data.to_numpy(squeeze=True)
    w = 20
    z = [_loop_feature(row, feature, w) for row in x]
    fmi = FeatureMutualInfo(feature=feature, window=w).multivariate(data)
    ffmi = FeaturePairMutualInfo(feature=feature, window=w).multivariate(data)
    for i, j in np.argwhere(~np.eye(4, dtype=bool)):
        r = np.corrcoef(z[i][:-1], x[j, w:])[0, 1]
        assert fmi[i, j] == pytest.approx(-0.5 * np.log(1 - r ** 2), abs=1e-6)
        r = np.corrcoef(z[i], z[j])[0, 1]
        assert ffmi[i, j] == pytest.approx(-0.5 * np.log(1 - r ** 2), abs=1e-6)


@pytest.mark.parametrize("dyn_corr_excl, theiler", [
    (None, 20), (0, 20), (7, 20), (20, 20), (33, 33)])
def test_the_kraskov_estimate_excludes_at_least_the_window(dyn_corr_excl, theiler):
    data = _data(_series(2))
    x, y = data.to_numpy(squeeze=True)
    kwargs = dict(feature="sd", window=20, estimator="kraskov", prop_k=3,
                  dyn_corr_excl=dyn_corr_excl)
    zx, zy = (_window_feature(v, "sd", 20) for v in (x, y))
    assert (FeatureMutualInfo(**kwargs).bivariate(data, i=0, j=1)
            == _ksg_mi_pair(zx[:-1], y[20:], 3, theiler))
    assert (FeaturePairMutualInfo(**kwargs).bivariate(data, i=0, j=1)
            == _ksg_mi_pair(zx, zy, 3, theiler))


def test_an_automatic_exclusion_applies_where_it_exceeds_the_window():
    rng = np.random.default_rng(3)
    X = np.cumsum(rng.standard_normal((2, 400)), axis=1)
    data = _data(X)
    x, y = data.to_numpy(squeeze=True)
    spi = FeatureMutualInfo(feature="mean", window=5, estimator="kraskov",
                            dyn_corr_excl="AUTO")
    auto = spi._resolve_theiler(data, 0, 1)
    assert auto > 5
    assert spi.bivariate(data, i=0, j=1) == _ksg_mi_pair(
        _window_feature(x, "mean", 5)[:-1], y[5:], 4, auto)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("cls", CLASSES)
def test_multivariate_is_the_pairwise_loop(cls, feature, estimator):
    X = _series()
    spi = cls(feature=feature, window=20, estimator=estimator)
    A = spi.multivariate(_data(X))
    assert np.isnan(np.diag(A)).all()
    for i, j in np.argwhere(~np.eye(4, dtype=bool)):
        value = spi.bivariate(_data(X), i=i, j=j)
        assert isinstance(value, float)
        assert A[i, j] == pytest.approx(value, abs=1e-10)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_dropped_windows_are_dropped_from_both_variables(estimator):
    X = _series(3)
    X[0, 100:140] = 1.0
    data = _data(X)
    x = data.to_numpy(squeeze=True)
    z = [_window_feature(row, "acf1", 20) for row in x]
    keep = np.isfinite(z[0])
    assert np.count_nonzero(~keep) == 21

    def estimate(a, b):
        if estimator == "kraskov":
            return _ksg_mi_pair(a, b, 4, 20)
        return _gaussian_mi_from_r(np.corrcoef(a, b)[0, 1])

    fmi, ffmi = (cls(feature="acf1", window=20, estimator=estimator)
                 .multivariate(data) for cls in CLASSES)
    k = keep[:-1]
    assert fmi[0, 1] == pytest.approx(estimate(z[0][:-1][k], x[1, 20:][k]), abs=1e-10)
    # As a target, process 0 loses no samples.
    assert fmi[1, 0] == pytest.approx(estimate(z[1][:-1], x[0, 20:]), abs=1e-10)
    assert ffmi[0, 1] == pytest.approx(estimate(z[0][keep], z[1][keep]), abs=1e-10)
    assert ffmi[1, 2] == pytest.approx(estimate(z[1], z[2]), abs=1e-10)


@pytest.mark.parametrize("cls", CLASSES)
def test_a_feature_series_is_computed_once_per_dataset(cls, monkeypatch):
    calls = []

    def counted(x, feature, window):
        calls.append((feature, window))
        return _window_feature(x, feature, window)

    monkeypatch.setattr(infotheory, "_window_feature", counted)
    data = _data(_series())
    for estimator in ESTIMATORS:
        cls(feature="sd", window=20, estimator=estimator).multivariate(data)
    assert calls == [("sd", 20)] * 4
    # The feature and the window both distinguish cached series.
    for feature, window in (("mean", 20), ("sd", 21)):
        spi = cls(feature=feature, window=window)
        np.testing.assert_array_equal(spi.multivariate(data),
                                      spi.multivariate(_data(_series())))


# ---------------------------------------------------------------------------
# Direction, and what each feature detects
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_row_is_source_and_column_is_target(estimator):
    rng = np.random.default_rng(5)
    x = rng.standard_normal(1500)
    y = _follow(x, "mean", 20, rng, noise=0.3)
    A = FeatureMutualInfo(feature="mean", window=20, estimator=estimator
                          ).multivariate(_data([x, y]))
    assert A[0, 1] > 0.7
    assert abs(A[1, 0]) < 0.15


@pytest.mark.parametrize("kwargs", [
    dict(estimator="gaussian"), dict(estimator="kraskov"),
    dict(estimator="kraskov", dyn_corr_excl="AUTO")], ids=str)
def test_ffmi_is_symmetric_with_ties(kwargs):
    X = np.round(_series(3))
    spi = FeaturePairMutualInfo(feature="mean", window=20, **kwargs)
    data = _data(X)
    A = spi.multivariate(data)
    np.testing.assert_array_equal(A, A.T)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert spi.bivariate(data, i=i, j=j) == spi.bivariate(data, i=j, j=i)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_target_that_follows_the_autocorrelation(estimator):
    """Against an independent source of the same kind, and another feature."""
    coupled, independent, mean = [], [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x, other = (_drifting_ar1(rng, 4000) for _ in range(2))
        data = _data([x, _follow(x, "acf1", 50, rng, noise=0.3), other])
        A = FeatureMutualInfo(feature="acf1", estimator=estimator).multivariate(data)
        coupled.append(A[0, 1])
        independent.append(A[2, 1])
        mean.append(FeatureMutualInfo(feature="mean", estimator=estimator)
                    .bivariate(data, i=0, j=1))
    assert min(coupled) > 1.0
    assert np.max(np.abs(independent)) < 0.2
    # The variance of a window's mean rises with the autocorrelation, a weak
    # dependence that only the nonlinear estimate can see.
    assert np.max(np.abs(mean)) < (0.1 if estimator == "gaussian" else 0.3)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_ffmi_detects_a_shared_modulation_of_variance(estimator):
    rng = np.random.default_rng(7)
    amplitude = np.exp(np.sin(2 * np.pi * np.arange(3000) / 500))
    X = rng.standard_normal((3, 3000))
    X[:2] *= amplitude
    A = FeaturePairMutualInfo(feature="sd", estimator=estimator).multivariate(_data(X))
    assert A[0, 1] > 1.0
    # The kraskov estimate is biased low between two smooth feature series.
    assert abs(A[0, 2]) < 0.3


# ---------------------------------------------------------------------------
# Arguments, identifiers and labels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls, directedness", [
    (FeatureMutualInfo, "directed"), (FeaturePairMutualInfo, "undirected")])
@pytest.mark.parametrize("kwargs, suffix", [
    (dict(), "mean_w-50_gaussian"),
    (dict(feature="acf1"), "acf1_w-50_gaussian"),
    (dict(feature="trev", window=np.int64(20)), "trev_w-20_gaussian"),
    (dict(feature="sd", estimator="kraskov"), "sd_w-50_kraskov_NN-4"),
    (dict(feature="skewness", window=100, estimator="kraskov", prop_k=8,
          dyn_corr_excl="AUTO"), "skewness_w-100_kraskov_NN-8_DCE-AUTO"),
])
def test_identifiers_and_labels(cls, directedness, kwargs, suffix):
    base = cls.identifier
    assert base in ("fmi", "ffmi")
    spi = cls(**kwargs)
    assert spi.identifier == f"{base}_{suffix}"
    assert spi.directedness() == directedness
    assert not spi.issigned()
    linear = kwargs.get("estimator", "gaussian") == "gaussian"
    assert spi.labels == ["infotheory", "temporal", directedness,
                          "linear" if linear else "nonlinear"]
    # The class itself is not changed by an instance.
    assert cls.identifier == base
    assert cls.labels == ["infotheory", "temporal", directedness]


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("kwargs, error, match", [
    (dict(feature="kurtosis"), ValueError, "Unknown feature 'kurtosis'"),
    (dict(feature=None), ValueError, "Unknown feature None"),
    (dict(window=4), ValueError, "window must be >= 5"),
    (dict(window=50.0), TypeError, "window must be an integer"),
    (dict(window=True), TypeError, "window must be an integer"),
    (dict(estimator="kernel"), ValueError, "estimator='kernel' is not available"),
    (dict(estimator="kozachenko"), ValueError, "is not available"),
    (dict(estimator="symbolic"), ValueError, "is not available"),
    (dict(estimator="other"), ValueError, "is not available"),
    (dict(prop_k=4), ValueError, "not used by estimator='gaussian'"),
])
def test_invalid_arguments_are_refused(cls, kwargs, error, match):
    with pytest.raises(error, match=match):
        cls(**kwargs)


def test_the_variants_in_the_bundled_configs():
    """Four of the source-feature SPI and two of the paired one, in ``full`` only."""
    configs = sorted(Path(pyspi.__file__).parent.rglob("*.yaml"))
    assert configs
    for path in configs:
        text = path.read_text(encoding="utf-8")
        for cls in CLASSES:
            assert (cls.__name__ in text) == (path.name == "full.yaml"), path.name
    bundled = [ident for ident in load_spis_from_yaml(resolve_config("full"), quiet=True)
               if ident.startswith(("fmi_", "ffmi_"))]
    assert bundled == ["fmi_acf1_w-50_gaussian", "fmi_sd_w-50_gaussian",
                       "fmi_acf1_w-25_gaussian", "fmi_sd_w-25_gaussian",
                       "ffmi_acf1_w-50_gaussian", "ffmi_sd_w-50_gaussian"]


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("cls", CLASSES)
def test_copies_and_repeat_calls_agree(cls, estimator):
    X = np.round(_series(3), 1)
    spi = cls(feature="skewness", window=15, estimator=estimator)
    A = spi.multivariate(_data(X))
    for twin in (spi, copy.deepcopy(spi), pickle.loads(pickle.dumps(spi))):
        assert (twin.identifier, twin.labels) == (spi.identifier, spi.labels)
        np.testing.assert_array_equal(twin.multivariate(_data(X)), A)


# ---------------------------------------------------------------------------
# Input it cannot handle
# ---------------------------------------------------------------------------

def _refused(spi, data, match):
    for call in (lambda: spi.bivariate(data, i=0, j=1),
                 lambda: spi.multivariate(data)):
        with pytest.raises(NotAppropriate, match=match):
            call()


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("cls", CLASSES)
def test_the_shortest_series(cls, feature):
    X = np.random.default_rng(5).standard_normal((2, 41))
    spi = cls(feature=feature, window=20)
    assert np.isfinite(spi.multivariate(_data(X))[0, 1])
    _refused(spi, _data(X[:, :40]), r"at least 2 \* 20 \+ 1 = 41 samples, got T = 40")
    _refused(spi, _data(X[:, :8]), "got T = 8")


@pytest.mark.parametrize("cls, fewest", [(FeatureMutualInfo, 65),
                                         (FeaturePairMutualInfo, 64)])
def test_the_shortest_series_for_kraskov(cls, fewest):
    """k = 4 neighbours outside a Theiler window of 20 need N = 45 samples."""
    X = np.random.default_rng(5).standard_normal((2, fewest))
    spi = cls(feature="mean", window=20, estimator="kraskov")
    assert np.isfinite(spi.multivariate(_data(X))[0, 1])
    _refused(spi, _data(X[:, :-1]), r"N=44 observations with Theiler window w=20")


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("cls", CLASSES)
def test_a_constant_process_costs_only_its_own_pairs(cls, feature, estimator):
    X = _series(3)
    X[1] = 0.1
    data = unchecked_data(X)
    spi = cls(feature=feature, window=20, estimator=estimator)
    with pytest.warns(UserWarning, match="undefined and set to NaN.*NotAppropriate"):
        A = spi.multivariate(data)
    finite = np.zeros((3, 3), dtype=bool)
    finite[0, 2] = finite[2, 0] = True
    np.testing.assert_array_equal(np.isfinite(A), finite)
    for i, j in ((0, 1), (1, 0)):
        with pytest.raises(NotAppropriate):
            spi.bivariate(data, i=i, j=j)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_feature_that_never_varies_is_not_appropriate(estimator):
    """A sinusoid's mean over whole periods is constant up to rounding."""
    t = np.arange(400)
    data = _data([np.sin(2 * np.pi * t / 10),
                  np.random.default_rng(0).standard_normal(400)])
    kwargs = dict(feature="mean", window=20, estimator=estimator)
    fmi, ffmi = (cls(**kwargs) for cls in CLASSES)
    with pytest.raises(NotAppropriate, match="source's mean is the same in all 380"):
        fmi.bivariate(data, i=0, j=1)
    assert np.isfinite(fmi.bivariate(data, i=1, j=0))
    _refused(ffmi, data, "mean of one process is the same in all 381")


def test_a_target_constant_over_the_samples_used():
    X = np.random.default_rng(0).standard_normal((2, 100))
    X[1, 20:] = 0.5
    with pytest.raises(NotAppropriate, match="target is constant over the 80 samples"):
        FeatureMutualInfo(feature="mean", window=20).bivariate(_data(X), i=0, j=1)


@pytest.mark.parametrize("cls, usable, of", [(FeatureMutualInfo, 19, 80),
                                             (FeaturePairMutualInfo, 19, 81)])
def test_too_few_usable_windows(cls, usable, of):
    X = np.random.default_rng(0).standard_normal((2, 100))
    # Windows starting at 0 .. 18 hold a sample before the constant stretch.
    X[0, 19:] = 0.5
    spi = cls(feature="acf1", window=20)
    with pytest.raises(NotAppropriate, match=f"{usable} of {of} samples are usable"):
        spi.bivariate(_data(X), i=0, j=1)
    X[0, 19] = 1.5
    assert np.isfinite(spi.bivariate(_data(X), i=0, j=1))


# ---------------------------------------------------------------------------
# Through the Calculator
# ---------------------------------------------------------------------------

def _calculator(tmp_path, X):
    configs = [dict(feature=f, window=20, estimator=e)
               for f in ("mean", "acf1") for e in ESTIMATORS]
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({".statistics.infotheory": {
        cls.__name__: {
            "labels": [cls.labels[-1], "bivariate", "time-dependent", "MXX"],
            "configs": configs} for cls in CLASSES}}))
    calc = Calculator(dataset=_data(X), config=str(config), verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc.compute(progress=False)
    assert len(calc.spis) == 8
    return calc


def test_through_the_calculator(tmp_path):
    calc = _calculator(tmp_path, _series(3))
    assert not calc.errors and not calc.not_appropriate
    for key, spi in calc.spis.items():
        assert "strength" in spi.labels
        A = calc.table[key].to_numpy(dtype=float)
        assert np.isfinite(A[~np.eye(3, dtype=bool)]).all()
        assert np.allclose(A, A.T, equal_nan=True) == key.startswith("ffmi")


def test_a_short_series_is_not_appropriate_in_the_calculator(tmp_path):
    calc = _calculator(tmp_path, _series(3, 40))
    assert not calc.errors
    for key in calc.spis:
        assert (calc.quality[key].to_numpy() == Quality.NAN).all()
        assert "41 samples, got T = 40" in str(calc.not_appropriate[key])
