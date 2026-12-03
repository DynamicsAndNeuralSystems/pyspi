"""A Gaussian conditional entropy set by the ridge is not appropriate.

Every Gaussian estimate carries a relative ridge of ``GAUSSIAN_RIDGE`` on its
covariance. When the target is a linear function of what it is conditioned on
(an exact lagged copy of a source sample in the conditioning window, or a
series that its own past predicts exactly), its residual variance is the
ridge's, and the cross-map entropy, conditional entropy, causally conditioned
entropy, directed information, Gaussian transfer entropy and stochastic
interaction take values that the ridge sets. Such a pair is NaN with its
reason in ``calc.pair_not_appropriate``, and every other pair keeps its value.
"""
import warnings

import numpy as np
import pytest
import yaml

import pyspi.statistics.infotheory as it
from pyspi.base import NotAppropriate
from pyspi.calculator import Calculator
from pyspi.data import Data
from pyspi.quality import Quality

SPIS = {
    "xme_k1": lambda: it.CrossmapEntropy(estimator="gaussian", history_length=1),
    "xme_k10": lambda: it.CrossmapEntropy(estimator="gaussian", history_length=10),
    "ce": lambda: it.ConditionalEntropy(estimator="gaussian"),
    "cce_n-5": lambda: it.CausalEntropy(estimator="gaussian"),
    "di_n-5": lambda: it.DirectedInfo(estimator="gaussian"),
    "gc_k-1_l-1": lambda: it.TransferEntropy(estimator="gaussian"),
    "gc_auto": lambda: it.TransferEntropy(
        estimator="gaussian", auto_embed_method="MAX_CORR_AIS",
        k_search_max=10, tau_search_max=2),
    "si_k-1": lambda: it.StochasticInteraction(estimator="gaussian"),
}

# The lag d of y(t) = x(t - d) that each SPI conditions on: x(t - 1) for the
# cross-map entropies, the transfer entropies and stochastic interaction,
# and x(t) for the conditional entropy, the causally conditioned entropy and
# directed information. Each is also refused at the other lag where it
# conditions on it (xme_k10 at d = 1..9, si at d = 0 and 1).
LAG = {"xme_k1": 1, "xme_k10": 6, "ce": 0, "cce_n-5": 0, "di_n-5": 0,
       "gc_k-1_l-1": 1, "gc_auto": 1, "si_k-1": 1}


def _ar1(rng, T, phi=0.5):
    e = rng.standard_normal(T + 200)
    x = np.zeros(T + 200)
    for t in range(1, T + 200):
        x[t] = phi * x[t - 1] + e[t]
    return x[200:]


def _lagged_copy(d, noise=0.0, T=500, seed=0):
    """Rows x, y = x(t - d) + noise * (unit-variance AR(1)), and an independent z."""
    rng = np.random.default_rng(seed)
    base = _ar1(rng, T + 20)
    x = base[20:]
    y = base[20 - d: 20 - d + T]
    y = y + noise * y.std() * _ar1(rng, T) / 1.155
    return np.vstack([x, y, _ar1(rng, T)])


def _ridged(r, fn):
    """``fn()`` with the ridge of every Gaussian log-determinant set to ``r``."""
    saved = it._gaussian_log_det.__defaults__
    it._gaussian_log_det.__defaults__ = (r,)
    try:
        return fn()
    finally:
        it._gaussian_log_det.__defaults__ = saved


@pytest.mark.parametrize("name", list(SPIS))
def test_an_exact_lagged_copy_is_not_appropriate(name):
    data = Data(_lagged_copy(LAG[name]), dim_order="ps")
    with pytest.raises(NotAppropriate, match="set by the ridge"):
        SPIS[name]().bivariate(data, i=0, j=1)
    # The independent pairs are computed, and so is the reverse direction
    # for a delayed copy (at d = 0 each is a copy of the other, and
    # stochastic interaction is undirected).
    reverse = [(1, 0)] if LAG[name] > 0 and name != "si_k-1" else []
    for i, j in [(0, 2), (2, 1)] + reverse:
        assert np.isfinite(SPIS[name]().bivariate(data, i=i, j=j)), (i, j)


@pytest.mark.parametrize("name", list(SPIS))
def test_a_near_copy_within_the_ridge_is_not_appropriate(name):
    """Noise of relative size 1e-5 leaves a residual of 1e-10, below the ridge."""
    data = Data(_lagged_copy(LAG[name], noise=1e-5), dim_order="ps")
    with pytest.raises(NotAppropriate, match="set by the ridge"):
        SPIS[name]().bivariate(data, i=0, j=1)


@pytest.mark.parametrize("name", list(SPIS))
def test_a_noisy_copy_is_computed_and_does_not_depend_on_the_ridge(name):
    """At relative noise 1e-2 the residual is 1e-4 of the variance: the data set it."""
    X = _lagged_copy(LAG[name], noise=1e-2)

    def value():
        return SPIS[name]().bivariate(Data(X, dim_order="ps"), i=0, j=1)

    v = value()
    assert np.isfinite(v)
    assert abs(_ridged(1e-10, value) - v) < 1e-3


@pytest.mark.parametrize("noise,refused", [(3e-4, True), (3e-3, False)])
def test_the_threshold_sits_between_these_noise_levels(noise, refused):
    """At relative noise 3e-4 the ridge supplies about 0.2 of the residual
    variance, above the limit of 0.1; at 3e-3 about 0.002."""
    data = Data(_lagged_copy(6, noise=noise, T=1000), dim_order="ps")
    if refused:
        with pytest.raises(NotAppropriate, match="set by the ridge"):
            SPIS["xme_k10"]().bivariate(data, i=0, j=1)
    else:
        assert np.isfinite(SPIS["xme_k10"]().bivariate(data, i=0, j=1))


def test_a_copy_outside_the_window_is_computed():
    """xme_k10 conditions on x(t - 1), ..., x(t - 9): a copy at lag 10 is not in it."""
    data = Data(_lagged_copy(10), dim_order="ps")
    assert np.isfinite(SPIS["xme_k10"]().bivariate(data, i=0, j=1))


def test_a_singular_conditioning_set_alone_is_not_refused():
    """A sinusoid's lags span two dimensions, so H(source past) is set by the
    ridge, but it cancels in H(y | source past) for a target it does not
    predict."""
    T = 500
    t = np.arange(T)
    rng = np.random.default_rng(1)
    X = np.vstack([np.sin(0.3 * t), _ar1(rng, T)])
    data = Data(X, dim_order="ps")
    v = SPIS["xme_k10"]().bivariate(data, i=0, j=1)
    assert np.isfinite(v)
    # A value set by the ridge would move by about 2.3 nats. The two
    # log-determinants each move by about 16 nats here, with condition numbers
    # near 1e10 at ridge 1e-10, so their difference keeps about 1e-6 nats of
    # rounding, which depends on the LAPACK build.
    assert abs(_ridged(1e-10, lambda: SPIS["xme_k10"]().bivariate(
        Data(X, dim_order="ps"), i=0, j=1)) - v) < 1e-3
    # A sinusoid predicts itself, so a sinusoidal target is refused.
    with pytest.raises(NotAppropriate, match="set by the ridge"):
        SPIS["cce_n-5"]().bivariate(data, i=1, j=0)


@pytest.mark.parametrize("noise", [0.0, 1e-4, 1e-3, 1e-1])
def test_the_share_is_twice_the_derivative_in_the_log_ridge(noise):
    X = _lagged_copy(3, noise=noise)
    x, y = X[0], X[1]
    k = 10
    joint = np.column_stack([np.column_stack(
        [x[k - i: -i] for i in range(1, k)]), y[k:]])
    cov = np.cov(joint, rowvar=False, ddof=1)

    def H(r):
        return 0.5 * (it._gaussian_log_det(cov, r)
                      - it._gaussian_log_det(cov[:-1, :-1], r))

    r, h = it.GAUSSIAN_RIDGE, 1e-3
    numeric = 2 * (H(r * np.exp(h)) - H(r * np.exp(-h))) / (2 * h)
    share = it._gaussian_ridge_share(cov, k - 1)
    assert share == pytest.approx(numeric, rel=1e-3, abs=1e-9)


@pytest.mark.parametrize("r", [0.0, 0.5, 0.99, 1 - 1e-7, 1.0])
def test_the_pair_closed_form_matches_the_general_share(r):
    cov = np.array([[2.0, r * np.sqrt(6.0)], [r * np.sqrt(6.0), 3.0]])
    assert it._gaussian_pair_ridge_share(r) == pytest.approx(
        it._gaussian_ridge_share(cov, 1), rel=1e-6)


def test_conditional_entropy_multivariate_matches_bivariate():
    X = np.vstack([_lagged_copy(0)[:2], _lagged_copy(0, seed=1)[2]])
    data = Data(X, dim_order="ps")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        A = SPIS["ce"]().multivariate(data)
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            if {i, j} == {0, 1}:
                assert np.isnan(A[i, j])
                with pytest.raises(NotAppropriate):
                    SPIS["ce"]().bivariate(data, i=i, j=j)
            else:
                assert A[i, j] == pytest.approx(
                    SPIS["ce"]().bivariate(data, i=i, j=j), rel=1e-12)


def test_through_the_calculator_only_the_copy_is_not_appropriate(tmp_path):
    """xme_k10 with y(t) = x(t - 6), as in a series and its lagged copy."""
    X = _lagged_copy(6)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({".statistics.infotheory": {
        "CrossmapEntropy": {"labels": ["test"], "configs": [
            {"estimator": "gaussian", "history_length": 10}]}}}))
    calc = Calculator(dataset=Data(X, dim_order="ps"), config=str(config),
                      verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc.compute(progress=False)
    key = "xme_gaussian_k10"
    assert not calc.errors and not calc.pair_errors
    q = calc.quality[key].to_numpy()
    procs = list(calc.dataset.procnames)
    assert q[0, 1] == Quality.NAN
    off = ~np.eye(3, dtype=bool)
    off[0, 1] = False
    assert (q[off] == Quality.GOOD).all(), q
    reasons = {(a, b): msg for a, b, msg in calc.pair_not_appropriate[key]}
    assert set(reasons) == {(procs[0], procs[1])}
    assert "set by the ridge" in reasons[(procs[0], procs[1])]
