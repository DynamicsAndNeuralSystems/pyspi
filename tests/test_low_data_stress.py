"""Representative SPIs against small, deliberately awkward fixtures.

The contract this file enforces:

    A statistic either produces a defensible result, or fails explicitly for a
    documented reason. It must not silently produce a misleading value.

Every fixture is M=3 at T=64 and T=256, from two fixed seeds -- short enough
that the estimators are working near their limits, where silent failures
occur, and small enough that the whole file runs in
seconds. Each fixture is routed to the SPIs it can actually say something
about; nothing here runs the full config.

What is asserted, by kind:

* **Analytic or independent references** where one exists (Gaussian MI from
  rho, continuous KSG references, a known lag).
* **Structure**: symmetry, antisymmetry, orientation, permutation covariance.
* **Invariance** where it is mathematically required (per-coordinate rescaling
  for KSG, affine rescaling for the causal scores).
* **Serial/parallel equality.**
* **Direction only for identifiable synthetic models** -- and only where the
  estimator claims identifiability, which CDS and IGCI do not.
* **Explicit rejection** on input a statistic cannot support, rather than a
  number.
"""
import re

import numpy as np
import pytest

from pyspi.base import NotAppropriate
from pyspi.data import Data

from unchecked_data import unchecked_data

T_SHORT, T_LONG = 64, 256
SEEDS = (0, 7)
M = 3


# ---------------------------------------------------------------------------
# Fixtures: (M, T) arrays, deterministic in (seed, T)
# ---------------------------------------------------------------------------

def _independent_gaussian(rng, T):
    return rng.standard_normal((M, T))


def _correlated_gaussian(rng, T, rho=0.7):
    z = rng.standard_normal(T)
    return np.vstack([z,
                      rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(T),
                      rng.standard_normal(T)])


def _coupled_var(rng, T):
    """Process 0 -> 1 at lag 1, 1 -> 2 at lag 1; no feedback."""
    X = np.zeros((M, T))
    for t in range(1, T):
        X[0, t] = 0.5 * X[0, t - 1] + rng.standard_normal()
        X[1, t] = 0.3 * X[1, t - 1] + 0.8 * X[0, t - 1] + rng.standard_normal()
        X[2, t] = 0.3 * X[2, t - 1] + 0.8 * X[1, t - 1] + rng.standard_normal()
    return X


def _nonlinear_coupled(rng, T):
    x = rng.standard_normal(T)
    return np.vstack([x, np.tanh(2 * x) + 0.3 * rng.standard_normal(T),
                      rng.standard_normal(T)])


def _quantised(rng, T, levels=2):
    return rng.integers(0, levels, (M, T)).astype(float)


def _delayed_oscillation(rng, T, lag=4):
    t = np.arange(T + lag)
    base = np.sin(2 * np.pi * t / 9.0) + 0.3 * rng.standard_normal(T + lag)
    return np.vstack([base[lag:], base[:-lag] + 0.2 * rng.standard_normal(T),
                      rng.standard_normal(T)])


def _heavy_tailed(rng, T):
    X = rng.standard_t(df=2, size=(M, T))
    X[0, T // 3] = 40.0            # deterministic outliers, not drawn
    X[1, 2 * T // 3] = -35.0
    return X


def _duplicate_and_collinear(rng, T):
    x = rng.standard_normal(T)
    return np.vstack([x, x.copy(), 3.0 * x + 1e-9 * rng.standard_normal(T)])


FIXTURES = {
    "independent_gaussian": _independent_gaussian,
    "correlated_gaussian": _correlated_gaussian,
    "coupled_var": _coupled_var,
    "nonlinear_coupled": _nonlinear_coupled,
    "binary": lambda rng, T: _quantised(rng, T, 2),
    "four_level": lambda rng, T: _quantised(rng, T, 4),
    "delayed_oscillation": _delayed_oscillation,
    "heavy_tailed": _heavy_tailed,
    "duplicate_and_collinear": _duplicate_and_collinear,
}

ALL_CASES = [(name, seed, T) for name in FIXTURES for seed in SEEDS
             for T in (T_SHORT, T_LONG)]


def make(name, seed, T, **data_kwargs):
    return Data(data=FIXTURES[name](np.random.default_rng(seed), T),
                dim_order="ps", **data_kwargs)


def _off(matrix):
    return np.asarray(matrix, float)[~np.eye(M, dtype=bool)]


# ---------------------------------------------------------------------------
# The low-data contract: a number or an explicit refusal, never a silent lie
# ---------------------------------------------------------------------------

def _representative_spis():
    """(label, factory) -- one per estimator family, not the full SPI set."""
    import pyspi.statistics.basic as basic
    import pyspi.statistics.causal as causal
    import pyspi.statistics.distance as distance
    import pyspi.statistics.infotheory as it
    import pyspi.statistics.spectral as spectral

    return [
        ("mi_gaussian", lambda: it.MutualInfo(estimator="gaussian")),
        ("mi_kraskov", lambda: it.MutualInfo(estimator="kraskov")),
        ("tlmi_gaussian", lambda: it.TimeLaggedMutualInfo(estimator="gaussian")),
        ("tlmi_kraskov", lambda: it.TimeLaggedMutualInfo(estimator="kraskov")),
        ("te_gaussian_fixed", lambda: it.TransferEntropy(estimator="gaussian")),
        ("te_kraskov_fixed", lambda: it.TransferEntropy(estimator="kraskov")),
        ("te_gaussian_auto",
         lambda: it.TransferEntropy(estimator="gaussian",
                                    auto_embed_method="MAX_CORR_AIS",
                                    k_search_max=3, tau_search_max=2)),
        ("te_kraskov_auto",
         lambda: it.TransferEntropy(estimator="kraskov",
                                    auto_embed_method="MAX_CORR_AIS",
                                    k_search_max=3, tau_search_max=2)),
        ("di_gaussian", lambda: it.DirectedInfo(estimator="gaussian", n=3)),
        ("di_kraskov", lambda: it.DirectedInfo(estimator="kraskov", n=3)),
        ("xcorr_max_sig", lambda: basic.CrossCorrelation(statistic="max",
                                                         sigonly=True)),
        ("xcorr_mean", lambda: basic.CrossCorrelation(statistic="mean",
                                                      sigonly=False)),
        ("gd_delay", lambda: spectral.GroupDelay(statistic="delay", fmin=0,
                                                 fmax=0.5)),
        ("dcoh_mean", lambda: spectral.DirectedCoherence(statistic="mean",
                                                         fmin=0, fmax=0.5)),
        ("phasealigned", spectral.PhaseAlignedCorrelation),
        ("anm", causal.AdditiveNoiseModel),
        ("cds", causal.ConditionalDistributionSimilarity),
        ("reci", causal.RegressionErrorCausalInference),
        ("igci", causal.InformationGeometricCausalInference),
        ("pdist", lambda: distance.PairwiseDistance(metric="euclidean")),
        ("xpdist", lambda: distance.CrossPairwiseDistance(tau=2)),
    ]


# Frozen observations, not claims that these input families must always make
# GroupDelay empty. On precisely these deterministic fixtures the significance
# gate keeps no frequency cluster. Pinning the full case makes any future change
# visible instead of treating every sample from the family as guaranteed-empty.
OBSERVED_EMPTY_CASES = {
    ("gd_delay", name, seed, T)
    for name in ("independent_gaussian", "binary", "four_level", "heavy_tailed")
    for seed in SEEDS
    for T in (T_SHORT, T_LONG)
} | {
    # At T=64 the three independent frequencies GroupDelay fits are six bins
    # apart, so its significant run must cover 13 of the 33 bins; none of these
    # three has one.
    ("gd_delay", "correlated_gaussian", 0, T_SHORT),
    ("gd_delay", "delayed_oscillation", 0, T_SHORT),
    ("gd_delay", "delayed_oscillation", 7, T_SHORT),
}

# (SPI label, fixture, seed, T) -> (exception class, message regex).
# Every pair of the duplicate-process fixture is linearly dependent, so its
# spectral matrix has no factor and DirectedCoherence refuses every pair. No
# other refusal is accepted.
EXPECTED_REFUSALS = {
    ("dcoh_mean", "duplicate_and_collinear", seed, T):
        (NotAppropriate, r"linearly dependent")
    for seed in SEEDS
    for T in (T_SHORT, T_LONG)
}

# CDS compares P(y | x = a) across x-bins with more than 12 points and is not
# appropriate with fewer than two such bins. All three processes here are one
# series up to scale, and at T=64 it fills at most one bin.
EXPECTED_REFUSALS.update({
    ("cds", "duplicate_and_collinear", seed, T_SHORT):
        (NotAppropriate, r"^CDS needs 2 bins .* has [01] such bin")
    for seed in SEEDS
})

# Gaussian directed information conditions the target on the source at lag 0,
# so for a copy its residual variance is the ridge's, and every pair here is
# a copy: each is set by the ridge and refused, and so is the SPI.
EXPECTED_REFUSALS.update({
    ("di_gaussian", "duplicate_and_collinear", seed, T):
        (NotAppropriate, r"set by the ridge, not by the data")
    for seed in SEEDS
    for T in (T_SHORT, T_LONG)
})


@pytest.mark.parametrize("name,seed,T", ALL_CASES)
def test_representative_spis_give_a_result_or_an_explicit_refusal(name, seed, T):
    """No unexplained exception, infinity, or entirely empty output.

    A refusal is accepted only when its exact case, exception type and message
    pattern appear in `EXPECTED_REFUSALS`. An arbitrary nonempty exception is
    not evidence that the estimator declined for the intended reason.
    """
    import warnings

    data = make(name, seed, T)
    problems = []
    for label, factory in _representative_spis():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                table = np.asarray(factory().multivariate(data), dtype=float)
        except Exception as err:                       # noqa: BLE001
            expected = EXPECTED_REFUSALS.get((label, name, seed, T))
            if expected is None:
                problems.append(f"{label}: {type(err).__name__}: {err}")
            else:
                error_type, message = expected
                if type(err) is not error_type or re.search(message, str(err)) is None:
                    problems.append(
                        f"{label}: expected {error_type.__name__} /{message}/, "
                        f"got {type(err).__name__}: {err}"
                    )
            continue

        off = _off(table)
        if np.isinf(off).any():
            problems.append(f"{label}: infinite values")
        elif not np.isfinite(off).any():
            if (label, name, seed, T) not in OBSERVED_EMPTY_CASES:
                problems.append(f"{label}: no finite off-diagonal value")
        elif (label, name, seed, T) in OBSERVED_EMPTY_CASES:
            problems.append(f"{label}: frozen empty observation now produced a "
                            f"value; review the observation table")
    assert not problems, f"[{name} seed={seed} T={T}]\n  " + "\n  ".join(problems)


# ---------------------------------------------------------------------------
# Analytic and independent references
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_gaussian_mi_tracks_the_sample_correlation_on_short_records(seed):
    """-0.5*log(1 - r^2) from the sample r, so this is exact at any T."""
    import pyspi.statistics.infotheory as it

    for T in (T_SHORT, T_LONG):
        data = make("correlated_gaussian", seed, T)
        Z = data.to_numpy(squeeze=True)
        table = it.MutualInfo(estimator="gaussian").multivariate(data)
        for i in range(M):
            for j in range(i + 1, M):
                r = np.corrcoef(Z[i], Z[j])[0, 1]
                assert table[i, j] == pytest.approx(
                    -0.5 * np.log(1 - r ** 2), abs=1e-6), (T, i, j)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("levels", [2, 4])
def test_ksg_mi_of_a_duplicated_quantised_process_approaches_its_entropy(seed, levels):
    """Identical discrete series get independent tie-break jitter (seeds 0, 1),
    so their MI is finite and close to H = ln(levels); tolerance 0.4 nats at
    T=256 covers the estimator's finite-sample error."""
    import pyspi.statistics.infotheory as it

    rng = np.random.default_rng(seed)
    x = rng.integers(0, levels, T_LONG).astype(float)
    data = Data(data=np.vstack([x, x.copy(), rng.standard_normal(T_LONG)]),
                dim_order="ps", zscore=False)
    mi = it.MutualInfo(estimator="kraskov").bivariate(data, i=0, j=1)
    assert abs(mi - np.log(levels)) < 0.4, mi


@pytest.mark.parametrize("seed", SEEDS)
def test_group_delay_recovers_the_oscillation_lag(seed):
    """A known lag on a genuinely narrowband signal, at T=256.

    On the T=64 instances used here the significance gate keeps no cluster;
    that is a fixture observation covered by the contract test, not a theorem
    that short records must return NaN.
    """
    from pyspi.statistics.spectral import GroupDelay

    data = make("delayed_oscillation", seed, T_LONG)
    table = GroupDelay(statistic="delay", fmin=0, fmax=0.5).multivariate(data)
    assert table[0, 1] == pytest.approx(4, abs=1.0)
    assert table[1, 0] == pytest.approx(-table[0, 1], rel=1e-9)


# ---------------------------------------------------------------------------
# Structure: symmetry, antisymmetry, orientation, permutation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,seed,T", ALL_CASES)
def test_declared_structure_holds_on_every_fixture(name, seed, T):
    """Symmetric statistics are symmetric; antisymmetric ones antisymmetric."""
    import warnings

    import pyspi.statistics.basic as basic
    import pyspi.statistics.distance as distance
    import pyspi.statistics.infotheory as it
    from pyspi.statistics.causal import InformationGeometricCausalInference
    from pyspi.statistics.spectral import PhaseAlignedCorrelation

    symmetric = [("mi_gaussian", it.MutualInfo(estimator="gaussian")),
                 ("phasealigned", PhaseAlignedCorrelation()),
                 ("xcorr_mean", basic.CrossCorrelation(statistic="mean",
                                                       sigonly=False)),
                 ("pdist", distance.PairwiseDistance(metric="euclidean")),
                 ("xpdist", distance.CrossPairwiseDistance(tau=2))]
    antisymmetric = [("igci", InformationGeometricCausalInference())]

    data = make(name, seed, T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, spi in symmetric:
            A = np.asarray(spi.multivariate(data), float)
            assert np.allclose(A, A.T, equal_nan=True, rtol=1e-9), f"{label}"
        for label, spi in antisymmetric:
            A = np.asarray(spi.multivariate(data), float)
            assert np.allclose(A, -A.T, equal_nan=True, rtol=1e-9), f"{label}"


@pytest.mark.parametrize("seed", SEEDS)
def test_permuting_processes_permutes_the_matrix(seed):
    """Nothing may depend on the order the processes were handed over."""
    import warnings

    import pyspi.statistics.causal as causal
    import pyspi.statistics.infotheory as it

    order = [2, 0, 1]
    for T in (T_SHORT, T_LONG):
        Z = FIXTURES["coupled_var"](np.random.default_rng(seed), T)
        for spi in (it.TransferEntropy(estimator="gaussian"),
                    it.MutualInfo(estimator="kraskov"),
                    causal.RegressionErrorCausalInference()):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                base = np.asarray(spi.multivariate(
                    Data(data=Z, dim_order="ps")), float)
                moved = np.asarray(spi.multivariate(
                    Data(data=Z[order], dim_order="ps")), float)
            assert np.allclose(base[np.ix_(order, order)], moved,
                               equal_nan=True, rtol=1e-9), (T, spi.identifier)


# ---------------------------------------------------------------------------
# Invariance where it is mathematically required
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,seed,T", [
    case for case in ALL_CASES if case[0] not in {"binary", "four_level"}
])
def test_ksg_measures_are_invariant_to_per_process_rescaling(name, seed, T):
    """Per-coordinate standardisation provides affine marginal covariance.

    Exact duplicate processes are excluded from contemporaneous MI: their
    joint law is supported on a diagonal, has no two-dimensional density, and
    has infinite continuous MI. A finite-sample KSG value on that singular
    pair has no finite affine-invariance target. The fixture's near-collinear
    third process remains covered.
    """
    import warnings

    import pyspi.statistics.infotheory as it

    scale = np.array([1e-3, 1.0, 1e3])[:, None]
    Z = FIXTURES[name](np.random.default_rng(seed), T)
    for spi in (it.MutualInfo(estimator="kraskov"),
                it.TimeLaggedMutualInfo(estimator="kraskov")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = spi.multivariate(Data(data=Z, dim_order="ps", zscore=False))
            moved = spi.multivariate(Data(data=Z * scale, dim_order="ps",
                                          zscore=False))
        valid = ~np.eye(M, dtype=bool)
        if spi.identifier.startswith("mi_"):
            for i in range(M):
                for j in range(i):
                    if np.array_equal(Z[i], Z[j]):
                        valid[i, j] = valid[j, i] = False
        assert np.allclose(np.asarray(base, float)[valid],
                           np.asarray(moved, float)[valid],
                           equal_nan=True, atol=1e-12), spi.identifier


@pytest.mark.parametrize("seed", SEEDS)
def test_causal_scores_are_invariant_to_affine_rescaling(seed):
    """CDS, RECI and IGCI scale their inputs internally, so units must not matter.

    ANM also standardises its inputs, but its kernel matrix is ill-conditioned,
    so it agrees only to a looser tolerance; it has its own test below.
    """
    import pyspi.statistics.causal as causal

    for T in (T_SHORT, T_LONG):
        Z = FIXTURES["nonlinear_coupled"](np.random.default_rng(seed), T)
        moved = 4.0 * Z + 3.0
        for spi in (causal.ConditionalDistributionSimilarity(),
                    causal.RegressionErrorCausalInference(),
                    causal.InformationGeometricCausalInference()):
            a = np.asarray(spi.multivariate(Data(data=Z, dim_order="ps",
                                                 zscore=False)), float)
            b = np.asarray(spi.multivariate(Data(data=moved, dim_order="ps",
                                                 zscore=False)), float)
            assert np.allclose(a, b, equal_nan=True, atol=1e-12), spi.identifier


@pytest.mark.parametrize("seed", SEEDS)
def test_anm_does_not_depend_on_units_when_the_data_are_not_z_scored(seed):
    """With ``zscore=False`` ANM z-scores both series itself before the fit.

    The GP kernel's length scale is fixed at 1, so on raw values the fit would
    depend on the units of the cause. Standardised, ``Z`` and ``4Z + 3`` give
    the same table, and so do ``zscore=False`` and the default
    ``zscore=True``. Not exactly: ``Z`` and ``4Z + 3`` agree only to float
    precision once z-scored, and the ill-conditioned kernel matrix amplifies
    that to about 1e-4 relative (the tolerance is the one the repeat tests
    give ``anm``).
    """
    import pyspi.statistics.causal as causal

    Z = FIXTURES["nonlinear_coupled"](np.random.default_rng(seed), T_LONG)
    anm = causal.AdditiveNoiseModel()
    raw = np.asarray(anm.multivariate(Data(data=Z, dim_order="ps",
                                           zscore=False)), float)
    moved = np.asarray(anm.multivariate(Data(data=4.0 * Z + 3.0, dim_order="ps",
                                             zscore=False)), float)
    default = np.asarray(anm.multivariate(Data(data=Z, dim_order="ps")), float)
    assert np.isfinite(raw[~np.eye(len(Z), dtype=bool)]).all()
    np.testing.assert_allclose(moved, raw, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(raw, default, rtol=1e-3, atol=1e-6)


# ---------------------------------------------------------------------------
# Direction, only for identifiable models
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_transfer_entropy_finds_the_coupling_direction_at_the_longer_length(seed):
    """0 -> 1 -> 2 with no feedback, so TE must be larger in the true direction.

    Asserted at T=256 only. At T=64 the estimators are within their own noise on
    a coupling this weak, and asserting direction there would pin luck rather
    than behaviour -- the contract test above still requires a defensible number.
    """
    import pyspi.statistics.infotheory as it

    data = make("coupled_var", seed, T_LONG)
    for spi in (it.TransferEntropy(estimator="gaussian"),
                it.TransferEntropy(estimator="kraskov")):
        table = np.asarray(spi.multivariate(data), float)
        assert table[0, 1] > table[1, 0], spi.identifier
        assert table[1, 2] > table[2, 1], spi.identifier


@pytest.mark.parametrize("seed", SEEDS)
def test_anm_prefers_the_true_direction_on_the_nonlinear_fixture(seed):
    """ANM is identifiable for a nonlinear map with independent additive noise.

    RECI is **not** asserted here, and that is a finding rather than an
    omission: on this saturating `tanh` pair it prefers the wrong direction at
    both seeds (0.0225 vs 0.0087, 0.0155 vs 0.0095). On the cubic pair in
    `tests/test_pairwise_causal.py` it gets the direction right. RECI is a
    regression-error heuristic whose
    published argument needs assumptions about the input distribution,
    mechanism and regression; it does not impose a simple "near-uniform cause"
    precondition. CDS and IGCI are absent for the same reason -- this fixture
    supplies no general direction oracle for them.
    """
    import pyspi.statistics.causal as causal

    data = make("nonlinear_coupled", seed, T_LONG)
    table = np.asarray(causal.AdditiveNoiseModel().multivariate(data), float)
    # Lower score = more independent residual, so the true direction is lower.
    assert table[0, 1] < table[1, 0]


# ---------------------------------------------------------------------------
# Explicit refusal, and serial/parallel equality
# ---------------------------------------------------------------------------

def test_short_records_are_refused_with_a_reason_not_a_number():
    """The estimators must say why, not return something plausible.

    T=8 with kNN=4 leaves fewer usable neighbours than k once the embedding is
    aligned; the auto-embedding search has no scorable candidate at all.
    """
    import pyspi.statistics.infotheory as it

    # T=5 is the boundary: the aligned sample count is T - 1 - (dim-1)*delay,
    # so dimension 1 leaves 4 points and 3 usable neighbours against k=4. T=6
    # already succeeds, which is why the fixture is this small.
    tiny = Data(data=np.random.default_rng(0).standard_normal((3, 5)),
                dim_order="ps")
    with pytest.raises(NotAppropriate, match="usable neighbour|can be scored"):
        it.TransferEntropy(estimator="kraskov", auto_embed_method="MAX_CORR_AIS",
                           k_search_max=3, tau_search_max=2).bivariate(
                               tiny, i=0, j=1)


def test_constant_process_is_refused_by_the_ksg_estimators():
    """A constant marginal carries no information and is almost always a broken
    input for a continuous-density estimator."""
    import pyspi.statistics.infotheory as it

    Z = np.random.default_rng(0).standard_normal((2, 128))
    Z[1] = 3.0
    data = unchecked_data(Z)
    with pytest.raises(ValueError, match="constant"):
        it.MutualInfo(estimator="kraskov").bivariate(data, i=0, j=1)


@pytest.mark.parametrize("module,cls,kwargs", [
    ("basic", "CrossCorrelation", {"statistic": "max"}),
    ("basic", "CrossCorrelation", {"statistic": "mean", "sigonly": False}),
    ("causal", "AdditiveNoiseModel", {}),
    ("causal", "ConditionalDistributionSimilarity", {}),
], ids=["xcorr_max_sig-True", "xcorr_mean_sig-False", "anm", "cds"])
@pytest.mark.parametrize("level", [3.0, 0.1], ids=["exact", "inexact"])
def test_constant_process_gives_nan_for_its_pairs_only(module, cls, kwargs, level):
    """No value of these statistics is defined for a constant series, so its
    pairs are NaN in both directions rather than a finite 0, and every other
    pair is still finite.

    ``0.1`` is a constant whose sample mean and standard deviation are not
    exact, so a check on ``std == 0`` would let it through.
    """
    import importlib

    spi = getattr(importlib.import_module(f"pyspi.statistics.{module}"), cls)(**kwargs)
    Z = np.random.default_rng(0).standard_normal((3, 128))
    Z[1] = level
    data = unchecked_data(Z)
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            value = spi.bivariate(data, i=i, j=j)
            if 1 in (i, j):
                assert np.isnan(value), (i, j, value)
            else:
                assert np.isfinite(value), (i, j, value)


def test_pairwise_causal_scores_are_nan_on_a_constant_input():
    """The HSIC and CDS scores cannot standardise a constant input."""
    from pyspi.lib.pairwise_causal import cds_score, normalized_hsic

    x = np.random.default_rng(0).standard_normal(200)
    c = np.full(200, 0.1)
    for score in (normalized_hsic, cds_score):
        assert np.isnan(score(x, c))
        assert np.isnan(score(c, x))


@pytest.mark.parametrize("name", ["heavy_tailed", "coupled_var"])
def test_serial_and_parallel_agree_on_the_awkward_fixtures(name, tmp_path):
    """Bit-for-bit, on exactly the inputs where the estimators branch."""
    from pyspi.calculator import Calculator

    config = tmp_path / "stress.yaml"
    config.write_text(
        ".statistics.infotheory:\n"
        "  MutualInfo:\n    labels: [x]\n    configs:\n"
        "      - {estimator: kraskov, prop_k: 4}\n"
        "      - {estimator: gaussian}\n"
        "  DirectedInfo:\n    labels: [x]\n    configs:\n"
        "      - {estimator: kraskov, prop_k: 4, n: 3}\n"
        ".statistics.basic:\n"
        "  CrossCorrelation:\n    labels: [x]\n    configs:\n"
        "      - {statistic: max, sigonly: true}\n"
    )
    Z = FIXTURES[name](np.random.default_rng(0), T_LONG)

    tables = []
    for kwargs in ({"n_jobs": 1}, {"n_jobs": 2, "mp_context": "spawn"}):
        calc = Calculator(dataset=Data(data=Z, dim_order="ps"),
                          config=str(config))
        calc.compute(**kwargs)
        assert not calc.errors, calc.errors
        tables.append({k: calc.table[k].to_numpy() for k in calc.spis})
    for key in tables[0]:
        assert np.array_equal(tables[0][key], tables[1][key], equal_nan=True), key


@pytest.mark.slow
@pytest.mark.parametrize("seed", SEEDS)
def test_convergent_cross_mapping_on_the_coupled_fixtures(seed):
    """CCM is the one genuinely expensive representative, so it is marked slow.

    One fixed embedding and one automatic, checked for a defensible bounded
    result rather than a direction: CCM's convergence criterion needs far more
    than 256 samples to separate coupling from shared driving.
    """
    from pyspi.statistics.causal import ConvergentCrossMapping

    data = make("coupled_var", seed, T_LONG)
    for spi in (ConvergentCrossMapping(statistic="mean", embedding_dimension=2),
                ConvergentCrossMapping(statistic="mean",
                                       embedding_dimension=None)):
        table = np.asarray(spi.multivariate(data), float)
        off = _off(table)
        assert np.isfinite(off).all(), spi.identifier
        assert np.abs(off).max() <= 1.0 + 1e-9, spi.identifier
