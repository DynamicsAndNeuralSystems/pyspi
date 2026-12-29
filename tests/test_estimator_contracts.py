"""An SPI must compute the estimator it advertises, or refuse.

Each class below accepting ``estimator="kraskov"`` must either compute a
genuine k-NN estimate or reject the argument, never embed ``kraskov_NN-4`` in
its identifier and run the Gaussian estimator. The contract matters mostly for
hand-written configs.
"""
import numpy as np
import pytest

from pyspi.base import NotAppropriate
from pyspi.data import Data
from pyspi.statistics import infotheory as it

from table_differences import REPEAT_TOLERANCES, table_differences
from unchecked_data import unchecked_data

# Classes whose kraskov variant must be genuine or rejected.
FALSE_KRASKOV = [
    "JointEntropy",
    "ConditionalEntropy",
    "CrossmapEntropy",
    "CausalEntropy",
    "DirectedInfo",
    "StochasticInteraction",
]


def _data(seed=0, m=3, t=200):
    rng = np.random.default_rng(seed)
    return Data(data=rng.standard_normal((m, t)), dim_order="ps", zscore=True)


# --------------------------------------------------------------------------
# Estimator honesty
# --------------------------------------------------------------------------

@pytest.mark.parametrize("cls_name", FALSE_KRASKOV)
def test_kraskov_is_not_silently_gaussian(cls_name):
    """Either compute a genuine k-NN estimate, or reject the argument."""
    cls = getattr(it, cls_name)
    data = _data()

    try:
        kraskov = cls(estimator="kraskov")
    except (ValueError, NotImplementedError):
        return  # Rejecting the estimator satisfies the contract.

    gaussian = cls(estimator="gaussian")
    kv = kraskov.multivariate(data)
    gv = gaussian.multivariate(data)

    assert not np.allclose(kv, gv, equal_nan=True), (
        f"{cls_name}(estimator='kraskov') returned exactly the Gaussian result "
        f"while advertising itself as {kraskov.identifier!r}."
    )


def test_invalid_auto_embed_method_is_rejected():
    with pytest.raises((ValueError, KeyError, NotImplementedError)):
        it.TransferEntropy(auto_embed_method="NOT_A_METHOD").multivariate(_data())


def test_unsupported_parameters_are_rejected():
    """A parameter that the chosen estimator ignores must not be accepted silently."""
    with pytest.raises((ValueError, TypeError)):
        # kernel_width is meaningless for the gaussian estimator.
        it.MutualInfo(estimator="gaussian", kernel_width=0.5)


# --------------------------------------------------------------------------
# Symbolic transfer entropy
# --------------------------------------------------------------------------

def test_symbolic_k_history_1_is_rejected():
    with pytest.raises(ValueError):
        it.TransferEntropy(estimator="symbolic", k_history=1)


def test_bundled_configs_exclude_degenerate_symbolic_variants():
    from pyspi.calculator import bundled_configs, load_spis_from_yaml, resolve_config

    offenders = []
    for name in bundled_configs():
        for ident in load_spis_from_yaml(resolve_config(name), quiet=True):
            if "symbolic" in ident and ("_k-1_" in ident or ident.endswith("_k-1")):
                offenders.append(f"{name}:{ident}")
            if "symbolic" in ident and "_k-10" in ident:
                offenders.append(f"{name}:{ident}")

    assert not offenders, (
        "Degenerate symbolic TE variants in bundled configs: " + ", ".join(offenders)
    )


def _reference_symbolic_te(src, targ, k):
    """Independent symbolic TE using Python tuples as histogram keys.

    Deliberately avoids any integer packing, so it cannot share the overflow
    failure mode of the implementation it checks.
    """
    from collections import Counter
    from math import log

    from pyspi.statistics.infotheory import _series_to_ordinal_symbols

    s = _series_to_ordinal_symbols(np.asarray(src, dtype=float), k)
    t = _series_to_ordinal_symbols(np.asarray(targ, dtype=float), k)
    n = min(len(s), len(t)) - 1
    tn, tp, sc = t[1:n + 1], t[:n], s[:n]

    def H(*cols):
        counts = Counter(zip(*(list(map(int, c)) for c in cols)))
        total = sum(counts.values())
        # nats, matching the module-wide convention (see InfoTheoryBase).
        return -sum((c / total) * log(c / total) for c in counts.values())

    return H(tn, tp) - H(tp) - H(tn, tp, sc) + H(tp, sc)


@pytest.mark.parametrize("k", [2, 5, 10])
def test_symbolic_encoding_is_collision_free(k):
    """Joint symbol counting must be injective at every k.

    Packing symbols into one integer can overflow int64 for large alphabets
    (e.g. ordinal patterns at k=10), so this checks the implementation against
    a reference that cannot overflow.
    """
    from pyspi.statistics.infotheory import SymbolicTECalculator

    rng = np.random.default_rng(0)
    src = rng.standard_normal(600)
    targ = np.roll(src, 1) + 0.5 * rng.standard_normal(600)

    calc = SymbolicTECalculator()
    calc.setProperty("k_HISTORY", str(k))
    calc.setObservations(src, targ)
    got = calc.computeAverageLocalOfObservations()

    expected = _reference_symbolic_te(src, targ, k)
    assert np.isclose(got, expected, rtol=1e-9, atol=1e-12), (
        f"Symbolic TE at k={k} disagrees with a tuple-keyed reference: "
        f"{got!r} vs {expected!r}."
    )


# --------------------------------------------------------------------------
# KSG preconditions
# --------------------------------------------------------------------------

# NOTE: parse_bivariate's signature is (self, data, data2=None, i=None,
# j=None), so bivariate(data, 0, 1) binds data2=0, i=1 and is rejected. Pass
# i/j by keyword so these tests reach the check they are written for.

@pytest.mark.parametrize("k", [30, 100])
def test_ksg_rejects_k_at_or_above_sample_size(k):
    small = _data(m=2, t=20)
    spi = it.MutualInfo(estimator="kraskov", prop_k=k)
    with pytest.raises(ValueError):
        spi.bivariate(small, i=0, j=1)


def test_ksg_rejects_degenerate_samples():
    const = np.zeros((2, 200))
    const[1] = np.arange(200)
    data = unchecked_data(const)
    with pytest.raises(ValueError):
        it.MutualInfo(estimator="kraskov").bivariate(data, i=0, j=1)


# --------------------------------------------------------------------------
# Directed information
# --------------------------------------------------------------------------

def _di_system(phi, c, T=4000, seed=0):
    """y_t = phi*y_{t-1} + c*x_{t-1} + e_t, with x i.i.d."""
    r = np.random.default_rng(seed)
    x = r.standard_normal(T)
    e = r.standard_normal(T)
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = phi * y[t - 1] + c * x[t - 1] + e[t]
    return Data(data=np.vstack([x, y]), dim_order="ps", zscore=True)


@pytest.mark.parametrize("phi", [0.0, 0.6, 0.95])
def test_directed_info_is_zero_for_an_independent_source(phi):
    """DI(X->Y) must not grow with the target's own autocorrelation.

    Massey's definition is zero for an independent source; it does not measure
    how predictable the target is from its own past.
    """
    di = it.DirectedInfo(estimator="gaussian").bivariate(_di_system(phi, 0.0), i=0, j=1)
    assert abs(di) < 0.02, (
        f"DI with an independent source is {di:.5f} at phi={phi}; it must be ~0 "
        f"regardless of the target's autocorrelation."
    )


def test_directed_info_matches_the_analytic_gaussian_value():
    """With phi=0 and lag-1 coupling, DI over horizon n=2 is 0.5*ln(1+c^2)."""
    for c in (0.5, 1.0):
        r = np.random.default_rng(1)
        T = 200_000
        x = r.standard_normal(T)
        e = r.standard_normal(T)
        y = np.zeros(T)
        y[1:] = c * x[:-1] + e[1:]
        d = Data(data=np.vstack([x, y]), dim_order="ps", zscore=True)
        got = it.DirectedInfo(estimator="gaussian", n=2).bivariate(d, i=0, j=1)
        expected = 0.5 * np.log(1 + c ** 2)
        assert abs(got - expected) < 5e-3, (
            f"DI={got:.6f} vs analytic {expected:.6f} for c={c}."
        )


def test_directed_info_is_directional():
    d = _di_system(0.5, 1.0)
    fwd = it.DirectedInfo(estimator="gaussian").bivariate(d, i=0, j=1)
    rev = it.DirectedInfo(estimator="gaussian").bivariate(d, i=1, j=0)
    assert fwd > 20 * max(rev, 1e-6), f"DI(X->Y)={fwd:.5f} not >> DI(Y->X)={rev:.5f}"


def test_ksg_validation_reaches_the_transfer_entropy_path():
    """The TE path embeds first, so its usable N is smaller than len(targ)."""
    small = _data(m=2, t=20)
    with pytest.raises(ValueError):
        it.TransferEntropy(estimator="kraskov", prop_k=30).bivariate(small, i=0, j=1)


def test_ksg_rejects_negative_theiler_window():
    from pyspi.statistics.infotheory import _validate_ksg_sample
    with pytest.raises(ValueError, match="Theiler"):
        _validate_ksg_sample(200, 4, -5)


def test_ksg_transfer_entropy_rejects_a_constant_process():
    """A constant process has no spread to standardise, so it is rejected."""
    const = np.zeros((2, 200))
    const[1] = np.arange(200)
    data = unchecked_data(const)
    with pytest.raises(ValueError):
        it.TransferEntropy(estimator="kraskov").bivariate(data, i=0, j=1)


def test_directed_info_kraskov_matches_the_analytic_value():
    """The direct CMI estimator must hit the same closed form as Gaussian.

    DI built from separate entropies would not: a fixed-bandwidth estimator's
    bias in ~11 dimensions does not shrink with sample size.
    """
    c = 1.0
    r = np.random.default_rng(1)
    T = 4000
    x = r.standard_normal(T)
    e = r.standard_normal(T)
    y = np.zeros(T)
    y[1:] = c * x[:-1] + e[1:]
    d = Data(data=np.vstack([x, y]), dim_order="ps", zscore=True)

    got = it.DirectedInfo(estimator="kraskov", n=2).bivariate(d, i=0, j=1)
    expected = 0.5 * np.log(1 + c ** 2)
    assert abs(got - expected) < 0.05, f"kraskov DI={got:.4f} vs analytic {expected:.4f}"


@pytest.mark.parametrize("T", [200, 1000])
def test_directed_info_kraskov_is_zero_for_independent_source(T):
    r = np.random.default_rng(0)
    d = Data(data=r.standard_normal((2, T)), dim_order="ps", zscore=True)
    di = it.DirectedInfo(estimator="kraskov").bivariate(d, i=0, j=1)
    assert abs(di) < 0.15, f"kraskov DI={di:.4f} on independent data at T={T}"


@pytest.mark.parametrize("w", [0, 1, 3, 10])
def test_ksg_cmi_reduces_to_mi_when_conditioning_set_is_empty(w):
    """I(A;B|nothing) is I(A;B), at every Theiler window.

    A constant conditioning count of N-(2w+1) would match the MI estimator only
    at w=0. DirectedInfo's first term has an empty history, so this path runs
    whenever a Theiler window is configured.
    """
    from pyspi.statistics.infotheory import _ksg_cmi, _ksg_mi_general

    r = np.random.default_rng(0)
    n = 400
    a = r.standard_normal((n, 1))
    b = 0.6 * a + 0.8 * r.standard_normal((n, 1))
    empty = np.empty((n, 0))

    assert _ksg_cmi(a, b, empty, 4, w) == pytest.approx(
        _ksg_mi_general(a, b, 4, w), abs=1e-12
    )


def test_conditional_entropy_is_directed():
    """H(X|Y) != H(Y|X): the label describes the measure, not one estimator.

    The Gaussian form is symmetric under the default z-scoring only because
    equal marginal variances make it so; kozachenko and kernel are asymmetric
    even there, and Gaussian becomes asymmetric with zscore=False.
    """
    data = _data(m=3, t=200)
    asym = {}
    for est in ("gaussian", "kozachenko", "kernel"):
        A = np.asarray(it.ConditionalEntropy(estimator=est).multivariate(data))
        off = ~np.eye(3, dtype=bool)
        asym[est] = float(np.nanmax(np.abs(A - A.T)[off]))

    assert max(asym.values()) > 1e-6, f"no estimator is asymmetric: {asym}"
    for est in ("gaussian", "kozachenko", "kernel"):
        spi = it.ConditionalEntropy(estimator=est)
        assert "directed" in spi.labels, f"{est} lost the directed label"
        assert "undirected" not in spi.labels


def test_wilson_non_convergence_is_reported_not_swallowed(monkeypatch):
    """A failed spectral factorisation must reach the caller's warnings.

    Wilson's algorithm is iterative and, on hitting its iteration cap, reports
    "Maximum iterations reached. N of M converged" through
    ``logging.Logger.warning`` and returns the unconverged factor anyway. Every
    Wilson-derived measure (DC, DTF, dDTF, PDC, gPDC, nonparametric spectral
    GC) is built from that factor.

    pyspi collects per-SPI diagnostics from the ``warnings`` channel only, so
    ``statistics/spectral.py`` bridges the log message into a warning. On the
    ``8 T`` frequency grid Wilson's iteration converges for the bundled
    ``kuramoto_M7_T100`` fixture, so the cap is forced at one step.
    """
    import functools
    import os
    import warnings

    from pyspi.data import Data
    from pyspi.statistics import spectral
    from pyspi.statistics.spectral import DirectedCoherence

    monkeypatch.setattr(
        spectral, "minimum_phase_decomposition",
        functools.partial(spectral.minimum_phase_decomposition, max_iterations=1))

    fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "data", "fixtures", "kuramoto_M7_T100.npy")
    data = Data(data=fixture, dim_order="sp")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        DirectedCoherence(statistic="mean", fmin=0, fmax=0.5).multivariate(data)

    messages = [str(w.message) for w in caught]
    assert any("Maximum iterations reached" in m for m in messages), (
        "the backend's factorisation-convergence warning was swallowed; "
        f"caught instead: {messages}"
    )


def test_ccm_auto_embedding_maximises_skill_rather_than_returning_max_e():
    """``E=None`` must select an embedding, not return the largest candidate.

    ``pyEDM.EmbedDimension(...).max()["E"]`` would be the largest *candidate*
    E, because ``DataFrame.max()`` reduces column-wise; the skill-maximising E
    is ``rho.idxmax()``.

    This pins the selection against pyEDM's own per-E skill, and pins that the
    answer is data-dependent rather than a constant.
    """
    import os

    import pandas as pd
    import pyEDM

    from pyspi.data import Data
    from pyspi.statistics.causal import _optimal_embedding_dimension

    fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "data", "fixtures", "var1_M3_T100.npy")
    z = Data(data=fixture, dim_order="sp").to_numpy(squeeze=True)
    M, N = z.shape
    df = pd.DataFrame(
        np.concatenate([np.atleast_2d(np.arange(N)), z]).T,
        columns=["index"] + [f"proc{p}" for p in range(M)],
    )
    lib_pred = f"10 {N - 10}"

    chosen = []
    for i in range(M):
        col = df.columns.values[i + 1]
        reference = pyEDM.EmbedDimension(dataFrame=df, lib=lib_pred, pred=lib_pred,
                                         columns=col, target=col, showPlot=False,
                                         numProcess=1)
        expected = int(reference.loc[reference["rho"].idxmax(), "E"])
        got = _optimal_embedding_dimension(df, col, lib_pred)
        assert got == expected, (
            f"{col}: chose E={got}, pyEDM's skill curve peaks at E={expected}"
        )
        chosen.append(got)

    assert any(E != 10 for E in chosen), (
        f"every process selected the maximum candidate E ({chosen}); that is "
        f"the symptom of reading max(E) instead of argmax(rho)"
    )


# ---------------------------------------------------------------------------
# KSG input conditioning: standardisation and an explicit no-ties policy
# ---------------------------------------------------------------------------

def _correlated_pair(n=2000, rho=0.8, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    return z, rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_ksg_mi_is_invariant_to_per_coordinate_rescaling(scale):
    """MI is invariant under nonzero affine marginal transformations.

    The KSG estimator's L-infinity neighbour radius is not, which is why each
    column is normalised first, as JIDT does by default (``normalise = true``
    on MutualInfoMultiVariateCommon). Without it, rescaling one member of a
    correlated pair by 1e-3 or 1e3 drives the estimate far below the true MI.
    """
    from pyspi.statistics.infotheory import _ksg_mi_pair

    x, y = _correlated_pair()
    analytic = -0.5 * np.log(1 - np.corrcoef(x, y)[0, 1] ** 2)
    got = _ksg_mi_pair(x, scale * y, 4, 0)
    assert abs(got - analytic) < 0.05, (
        f"MI = {got:.4f} at scale {scale:g}; analytic {analytic:.4f}"
    )


@pytest.mark.parametrize("w", [0, 5])
@pytest.mark.parametrize("levels", [2, 4, None])
def test_ksg_mi_of_independent_quantised_marginals_is_near_zero(levels, w):
    """Ties are broken by seeded jitter, so independent data give MI ~ 0.

    Without a tie-break, quantised inputs give values far from zero, of either
    sign. The tolerance of 0.15 is more than four sampling SDs of the estimator
    at N=400, k=4, so it does not flake.
    """
    from pyspi.statistics.infotheory import _ksg_mi_pair

    rng = np.random.default_rng(0)
    def draw():
        if levels is None:
            return np.round(rng.standard_normal(400), 1)
        return rng.integers(0, levels, 400).astype(float)

    mi = _ksg_mi_pair(draw(), draw(), 4, w)
    assert abs(mi) < 0.15, f"MI = {mi:.4f} on independent data (levels={levels}, w={w})"


def test_ksg_mi_on_dependent_binary_data_is_positive():
    """The jitter must not erase real dependence between quantised variables."""
    from pyspi.statistics.infotheory import _ksg_mi_pair

    rng = np.random.default_rng(1)
    x = (rng.random(2000) < 0.5)
    y = np.where(rng.random(2000) < 0.9, x, ~x)
    assert _ksg_mi_pair(x.astype(float), y.astype(float), 4, 0) > 0.2


def test_tie_break_jitters_every_repeated_entry_of_a_mostly_unique_series():
    """Three repeats in 200 values (98.5% unique) still get broken."""
    from pyspi.statistics.infotheory import _tie_break

    rng = np.random.default_rng(3)
    x = rng.standard_normal(200)
    x[[10, 11]] = x[9]
    x[50] = x[40]
    out = _tie_break(x, 0)
    assert np.unique(out).size == x.size
    repeated = np.isin(np.arange(200), [9, 10, 11, 40, 50])
    assert np.array_equal(out[~repeated], x[~repeated])      # singletons untouched
    # entry i gets draw i of the seeded stream, scaled by 1e-10 * std
    draws = np.random.default_rng(0).standard_normal(200)
    assert np.array_equal(out[repeated],
                          x[repeated] + 1e-10 * x.std(ddof=1) * draws[repeated])
    assert np.array_equal(x[[9, 10, 11]], np.repeat(x[9], 3))  # input not modified


def test_tie_break_is_deterministic_and_seed_specific_on_quantised_data():
    from pyspi.statistics.infotheory import _tie_break

    q = np.random.default_rng(3).integers(0, 4, 200).astype(float)
    a, b = _tie_break(q, 0), _tie_break(q, 0)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, _tie_break(q, 1))
    assert np.unique(a).size == q.size
    assert np.max(np.abs(a - q)) < 1e-8 * q.std(ddof=1)
    assert np.array_equal(_tie_break(a, 0), a)                 # idempotent
    assert np.array_equal(_tie_break(np.ones(50), 0), np.ones(50))  # constant: untouched


def test_tie_break_returns_a_series_without_repeats_bit_for_bit():
    from pyspi.statistics.infotheory import _tie_break

    x = np.random.default_rng(6).standard_normal(500)
    out = _tie_break(x, 0)
    assert out.tobytes() == x.tobytes()
    grid = np.arange(100.0)        # equal spacings are distance ties, not repeats
    assert _tie_break(grid, 1).tobytes() == grid.tobytes()


def test_tie_break_resolves_a_large_tie_block():
    """1e-10 jitter on 10000 copies of one value collides at round-off
    resolution; the repeated passes still leave every value distinct."""
    from pyspi.statistics.infotheory import _tie_break

    x = np.r_[np.zeros(10000), np.ones(10000)]
    out = _tie_break(x, 0)
    assert np.unique(out).size == x.size
    assert np.max(np.abs(out - x)) < 1e-8


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("kind", ["duplicated_points", "repeated_value"])
def test_ksg_mi_with_a_few_exact_ties_moves_towards_the_untied_value(kind, seed, monkeypatch):
    """Exact ties in a mostly unique pair bias KSG; breaking them gives the
    value of the same data with the ties separated at a larger scale."""
    import pyspi.statistics.infotheory as it

    n = 400
    x, y = _correlated_pair(n=n, rho=0.6, seed=seed)
    rng = np.random.default_rng(seed + 10)
    if kind == "duplicated_points":     # 10 joint points copied: 97.5% unique
        src = rng.choice(n, 10, replace=False)
        dst = rng.choice(np.setdiff1d(np.arange(n), src), 10, replace=False)
        x[dst], y[dst] = x[src], y[src]
        tied = np.isin(np.arange(n), np.r_[src, dst])
    else:                               # one x value in 8% of entries: 92.25% unique
        tied = np.isin(np.arange(n), rng.choice(n, 32, replace=False))
        x[tied] = np.median(x)
    sep = np.random.default_rng(99).standard_normal((2, n)) * tied
    untied = it._ksg_mi_pair(x + 1e-6 * sep[0], y + 1e-6 * sep[1], 4, 0)
    broken = it._ksg_mi_pair(x, y, 4, 0)
    monkeypatch.setattr(it, "_tie_break", lambda v, seed=0: np.asarray(v, float))
    exact = it._ksg_mi_pair(x, y, 4, 0)
    assert abs(broken - untied) < 0.5 * abs(exact - untied), (exact, broken, untied)


def test_tie_break_does_not_touch_the_global_rng():
    from pyspi.statistics.infotheory import _tie_break

    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    _tie_break(np.zeros(10) + np.arange(10) % 2, 0)
    assert np.array_equal(np.random.get_state()[1], before)


def test_ksg_is_deterministic_and_independent_of_call_context():
    """No random state or surrounding processes participate in conditioning."""
    import pyspi.statistics.infotheory as it
    from pyspi.data import Data

    rng = np.random.default_rng(2)
    Z = rng.standard_normal((4, 300))
    data = Data(data=Z, dim_order="ps", zscore=False)

    for cls in (it.MutualInfo, it.TimeLaggedMutualInfo):
        spi = cls(estimator="kraskov")
        table = spi.multivariate(data)
        assert spi.bivariate(data, i=0, j=2) == table[0, 2]
        assert np.array_equal(spi.multivariate(data), table, equal_nan=True)


def test_kraskov_spis_compute_finite_values_on_the_quantised_bundled_dataset():
    """Every `forex` process is tied (24--212 distinct values in 250 samples)."""
    import pyspi.statistics.infotheory as it
    from pyspi.data import load_dataset

    data = load_dataset("forex")
    Z = data.to_numpy(squeeze=True)
    assert [np.unique(x).size for x in Z] == [212, 212, 24, 198, 209, 197, 207]
    for spi in (it.MutualInfo(estimator="kraskov"),
                it.TimeLaggedMutualInfo(estimator="kraskov"),
                it.TransferEntropy(estimator="kraskov"),
                it.TransferEntropy(estimator="kraskov",
                                   auto_embed_method="MAX_CORR_AIS"),
                it.DirectedInfo(estimator="kraskov")):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            first = spi.bivariate(data, i=i, j=j)
            assert np.isfinite(first), (spi.identifier, i, j)
            assert spi.bivariate(data, i=i, j=j) == first   # deterministic
    for cls in (it.MutualInfo, it.TimeLaggedMutualInfo):
        table = cls(estimator="kraskov").multivariate(data)
        off = ~np.eye(len(Z), dtype=bool)
        assert np.all(np.isfinite(table[off]))


def test_kozachenko_entropy_refuses_tied_data_rather_than_dithering():
    """A deliberate divergence from JIDT, and the reason is not stylistic.

    JIDT dithers its Kozachenko calculator. For differential entropy,
    H(X + e*xi) -> -inf as e -> 0 for discrete X, so a dithered estimate on
    quantised data reports the dither level. pyspi names the problem instead
    of returning a number set by an implementation constant.
    """
    import warnings
    import pyspi.statistics.infotheory as it
    from pyspi.data import load_dataset

    spi = it.JointEntropy(estimator="kozachenko")
    data = load_dataset("forex")
    # An undefined pair is NaN with a warning (`pyspi.base.fill_pairwise`); the
    # refusal is named at the pair level, and re-raised if every pair is tied.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            A = spi.multivariate(data)
        except NotAppropriate as err:
            assert "tied observations" in str(err)
        else:
            msgs = [str(w.message) for w in caught if "tied observations" in str(w.message)]
            assert msgs, "tied pairs were neither refused nor reported"
            assert np.isnan(A).sum() > A.shape[0], "tied pairs returned a (dithered) number"


# ---------------------------------------------------------------------------
# TransferEntropy embedding parameters
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("estimator,extra", [
    ("symbolic", {"k_tau": 2}),
    ("symbolic", {"l_history": 2}),
    ("symbolic", {"l_tau": 2}),
    ("kernel", {"l_history": 1}),
    ("kernel", {"k_tau": 1}),
])
def test_transfer_entropy_refuses_embedding_parameters_it_does_not_implement(
        estimator, extra):
    """The identifier must not advertise an embedding that was never applied.

    `SymbolicTECalculator` reads only `k_HISTORY` and uses that one ordinal
    pattern length for source *and* destination, at unit delay -- which is how
    Staniek & Lehnertz (2008) define it. The kernel calculator has the same
    single-history contract. Both therefore reject `k_tau`, `l_history` and
    `l_tau`, and symbolic identifiers are `te_symbolic_k-<k>`, as the kernel
    ones are.
    """
    import pyspi.statistics.infotheory as it

    with pytest.raises(ValueError, match="not used by estimator"):
        it.TransferEntropy(estimator=estimator, k_history=2, **extra)


@pytest.mark.parametrize("bad", [
    {"k_history": 0}, {"k_history": -1},
    {"k_tau": 0}, {"l_history": 0}, {"l_tau": -2},
])
def test_transfer_entropy_rejects_non_positive_embedding_parameters(bad):
    """Validated at the API boundary, not discovered as an empty embedding."""
    import pyspi.statistics.infotheory as it

    with pytest.raises(ValueError, match=">= 1"):
        it.TransferEntropy(estimator="gaussian", **({"k_history": 1} | bad))


def test_symbolic_transfer_entropy_identifier_matches_what_is_computed():
    import pyspi.statistics.infotheory as it

    assert it.TransferEntropy(estimator="symbolic",
                              k_history=3).identifier == "te_symbolic_k-3"


@pytest.mark.parametrize("estimator", ["kernel", "symbolic"])
@pytest.mark.parametrize("clone", ["pickle", "copy", "deepcopy"])
def test_transfer_entropy_history_survives_copy_and_pickle(estimator, clone):
    """A copied TE computes the history length its identifier names.

    Pickling drops the calculator, so ``__setstate__`` must rebuild it with its
    history; with k=1, symbolic TE is identically zero.
    """
    import copy
    import pickle

    clones = {"pickle": lambda s: pickle.loads(pickle.dumps(s)),
              "copy": copy.copy, "deepcopy": copy.deepcopy}
    spi = it.TransferEntropy(estimator=estimator, k_history=3)
    expected = spi.bivariate(_data(m=2, t=300), i=0, j=1)

    other = clones[clone](spi)
    assert other.identifier == spi.identifier
    assert other.bivariate(_data(m=2, t=300), i=0, j=1) == expected


# ---------------------------------------------------------------------------
# CrossCorrelation
# ---------------------------------------------------------------------------

def _xcorr_data(zscore=True, seed=0, T=500):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(T)
    b = np.r_[0.0, a[:-1]] + 0.1 * rng.standard_normal(T)   # b lags a by 1
    from pyspi.data import Data
    return Data(data=np.vstack([a, b]), dim_order="ps", zscore=zscore)


def test_cross_correlation_of_a_series_with_itself_is_one():
    """A correlation, so the self-pair must be exactly 1 and nothing exceeds it.

    Lag sums are divided by T (the biased normalisation), so the zero lag of a
    series with itself is exactly 1; dividing by T - 1 would put it at T/(T-1).
    """
    from pyspi.data import Data
    from pyspi.statistics.basic import CrossCorrelation

    x = np.arange(10.0)
    for zscore in (True, False):
        data = Data(data=np.vstack([x, x.copy()]), dim_order="ps", zscore=zscore)
        got = CrossCorrelation(statistic="max", sigonly=False).bivariate(
            data, i=0, j=1)
        assert got == pytest.approx(1.0, abs=1e-12), f"zscore={zscore}: {got}"


def test_cross_correlation_demeans_and_stays_bounded():
    """The series are demeaned before correlating, as the divisor's std() is.

    So values stay within [-1, 1] even with a large offset and zscore=False.
    """
    from pyspi.statistics.basic import CrossCorrelation

    rng = np.random.default_rng(1)
    u = rng.standard_normal(300) + 50.0        # large offset, small variance
    v = 0.5 * u + rng.standard_normal(300)
    data = Data(data=np.vstack([u, v]), dim_order="ps", zscore=False)

    spi = CrossCorrelation(statistic="max", sigonly=False)
    assert abs(spi.bivariate(data, i=0, j=1)) <= 1.0
    lags = data.xcorr[(0, 1)]
    assert np.abs(lags).max() <= 1.0
    # Zero lag is Pearson's r by construction.
    assert lags[len(lags) // 2] == pytest.approx(np.corrcoef(u, v)[0, 1], abs=1e-12)


@pytest.mark.parametrize("statistic", ["max", "mean"])
@pytest.mark.parametrize("sigonly", [True, False])
def test_cross_correlation_is_symmetric_in_its_arguments(statistic, sigonly):
    """It is declared undirected, so both orientations must agree.

    This needs three things: the lag window is centred on zero lag (index
    T - 1 of the full correlation), the opposite orientation is cached as the
    reversed profile (r_yx(l) = r_xy(-l)), and the `sigonly` lobe is a set of
    lags invariant under l -> -l. The data include a pair where i leads j by
    one sample, so r(0) is insignificant and a lobe grown outwards from the
    centre would differ between orientations.
    """
    from pyspi.statistics.basic import CrossCorrelation

    data = _xcorr_data()
    spi = CrossCorrelation(statistic=statistic, sigonly=sigonly)
    assert spi.bivariate(data, i=0, j=1) == pytest.approx(
        spi.bivariate(data, i=1, j=0), abs=1e-12)


def test_cross_correlation_cache_stores_the_reversed_lag_profile():
    from pyspi.statistics.basic import CrossCorrelation

    data = _xcorr_data()
    CrossCorrelation(sigonly=False).bivariate(data, i=0, j=1)
    assert np.array_equal(data.xcorr[(0, 1)], data.xcorr[(1, 0)][::-1])
    # Odd length, so the centre index is exactly the zero lag.
    assert len(data.xcorr[(0, 1)]) % 2 == 1


def test_cross_correlation_significance_band_scales_with_the_sample_size():
    """1.96/sqrt(T), not 1.96/sqrt(T//4).

    The band depends on the record length, not on the width of the lag window.
    """
    from pyspi.data import Data
    from pyspi.statistics.basic import CrossCorrelation

    rng = np.random.default_rng(2)
    T = 4000
    data = Data(data=rng.standard_normal((2, T)), dim_order="ps")
    spi = CrossCorrelation(statistic="max", sigonly=True)
    spi.bivariate(data, i=0, j=1)
    lags = data.xcorr[(0, 1)]
    # Under independence about 5% of lags clear 1.96/sqrt(T); a 2x wider band
    # would let through far fewer.
    assert (np.abs(lags) > 1.96 / np.sqrt(T)).mean() < 0.15


# ---------------------------------------------------------------------------
# Parameter/identifier/cache-key coverage
# ---------------------------------------------------------------------------

def test_dyn_corr_excl_value_reaches_the_identifier_and_the_cache_key():
    """The identifier and cache key carry the Theiler window's value.

    `_DCE-5`, `_DCE-10` and `_DCE-AUTO` are distinct, so configs differing only
    in dyn_corr_excl do not collide.
    """
    import pyspi.statistics.infotheory as it

    spis = [it.MutualInfo(estimator="kraskov", dyn_corr_excl=v)
            for v in (5, 10, "AUTO")]
    assert len({s.identifier for s in spis}) == 3, [s.identifier for s in spis]
    assert len({s._getkey() for s in spis}) == 3


@pytest.mark.parametrize("cls_name, param", [
    ("CrossmapEntropy", "history_length"),
    ("StochasticInteraction", "delay"),
])
@pytest.mark.parametrize("bad", [-2, 0])
def test_history_and_delay_must_be_positive_integers(cls_name, param, bad):
    """Refused at construction, as CausalEntropy's ``n`` is.

    A negative value would index wrapped slices, and zero would fail later
    with an unrelated shape error; a float is a type error.
    """
    import pyspi.statistics.infotheory as it

    def make(value):
        return getattr(it, cls_name)(**{param: value})

    with pytest.raises((ValueError, TypeError)):
        make(bad)
    with pytest.raises(TypeError):
        make(2.5)


@pytest.mark.parametrize("k, dims", [(6, [6, 5]), (2, [2, 1]), (1, [2, 1])])
def test_crossmap_entropy_embedding_dimension(k, dims):
    """`history_length=k` gives k-1 source lags and a k-column joint space.

    Pinned rather than corrected: both readings of the parameter are internally
    consistent, cross-map entropy has no canonical published definition to
    arbitrate between them, and re-picking one would change every `xme_*` value
    on a guess about intent. See the class docstring. The exception is the
    bundled k=1, which keeps the one source lag X_{t-1} (as k=2 does).
    """
    import pyspi.statistics.infotheory as it
    from pyspi.data import Data

    rng = np.random.default_rng(0)
    data = Data(data=rng.standard_normal((2, 200)), dim_order="ps")

    seen = {}
    spi = it.CrossmapEntropy(history_length=k, estimator="gaussian")
    real_initialise = spi._entropy_calc.initialise

    def record(d):
        seen.setdefault("dims", []).append(d)
        return real_initialise(d)

    spi._entropy_calc.initialise = record
    spi.bivariate(data, i=0, j=1)
    assert seen["dims"] == dims, seen["dims"]


def test_cointegration_statistics_are_unsigned():
    """Every statistic is a strength of evidence on a one-ended scale.

    The Engle-Granger t-statistic is on an inverted scale (more negative is
    stronger evidence); Johansen's trace and maximum-eigenvalue statistics
    are non-negative.
    """
    from pyspi.statistics.misc import Cointegration

    assert not Cointegration(method="aeg", statistic="tstat").issigned()
    assert not Cointegration(method="johansen", statistic="trace_stat").issigned()
    assert not Cointegration(method="johansen", statistic="max_eig_stat").issigned()


def test_itakura_dtw_normalisation_agrees_between_bivariate_and_multivariate():
    """Under `normalise=True` every path divides by sqrt(T).

    That covers the bivariate path, the dtaidistance path and the itakura
    branch of `multivariate`, so the entry points agree for every constraint.
    """
    from pyspi.data import Data
    from pyspi.statistics.distance import DynamicTimeWarping

    rng = np.random.default_rng(0)
    data = Data(data=rng.standard_normal((3, 120)), dim_order="ps")
    spi = DynamicTimeWarping(global_constraint="itakura", normalise=True)
    assert spi.bivariate(data, i=0, j=1) == pytest.approx(
        spi.multivariate(data)[0, 1], rel=1e-12)


def test_itakura_mask_is_tslearns():
    """pyspi's vectorised mask equals tslearn's for every size it admits.

    Infeasible sizes raise in both. The rows of the parallelogram are
    contiguous, which `_itakura_rows` relies on.
    """
    import tslearn.metrics
    from pyspi.statistics.distance import _itakura_mask, _itakura_rows

    sizes = [(n, n) for n in range(2, 301)] + [(800, 800), (1000, 1000)]
    sizes += [(n, m) for n in range(2, 30) for m in range(2, 30) if n != m]
    for n, m in sizes:
        try:
            ref = tslearn.metrics.itakura_mask(n, m)
        except RuntimeWarning:
            with pytest.raises(RuntimeWarning):
                _itakura_mask(n, m)
            continue
        band = _itakura_mask(n, m)
        assert np.array_equal(band, ref), (n, m)
        lo, hi = _itakura_rows(n, m)
        cols = np.arange(m)
        assert np.array_equal(band, (cols >= lo[:, None]) & (cols < hi[:, None]))


@pytest.mark.parametrize("T", [3, 4, 7, 100, 257])
def test_itakura_dtw_is_bitwise_tslearns(T):
    """Both entry points equal `tslearn.metrics.dtw(..., "itakura")` exactly."""
    import tslearn.metrics
    from pyspi.statistics.distance import DynamicTimeWarping

    rng = np.random.default_rng(T)
    z = rng.standard_normal((4, T))
    z[1] = np.cumsum(z[1])  # a non-stationary series as well
    data = Data(data=z, dim_order="ps")
    x = data.to_numpy(squeeze=True)
    spi = DynamicTimeWarping(global_constraint="itakura")
    A = spi.multivariate(data)
    for i in range(4):
        for j in range(i + 1, 4):
            ref = tslearn.metrics.dtw(x[i], x[j], global_constraint="itakura")
            assert spi.bivariate(data, i=i, j=j) == ref
            assert A[i, j] == A[j, i] == ref


def test_sakoe_chiba_rows_are_tslearns_mask():
    """`_sakoe_chiba_rows` is tslearn's mask, square or not, radius 1 or 3."""
    import tslearn.metrics
    from pyspi.statistics.distance import _sakoe_chiba_rows

    sizes = [(n, m) for n in range(1, 40) for m in range(1, 40)]
    sizes += [(1000, 1000), (1001, 1000)]
    for n, m in sizes:
        for radius in (1, 3):
            ref = np.asarray(tslearn.metrics.sakoe_chiba_mask(n, m, radius),
                             dtype=bool)
            lo, hi = _sakoe_chiba_rows(n, m, radius)
            cols = np.arange(m)
            assert np.array_equal(
                ref, (cols >= lo[:, None]) & (cols < hi[:, None])), (n, m, radius)


@pytest.mark.parametrize("constraint", ["sakoe_chiba", "itakura"])
@pytest.mark.parametrize("T", [3, 4, 10, 101, 257])
def test_constrained_soft_dtw_is_bitwise_tslearns(constraint, T):
    """`softdtw_constraint-*` equals `tslearn.metrics.soft_dtw` exactly.

    Noise, a persistent AR(1) and a quantised series with many ties.
    """
    import tslearn.metrics
    from pyspi.statistics.distance import SoftDynamicTimeWarping

    rng = np.random.default_rng(T)
    z = rng.standard_normal((4, T))
    for t in range(1, T):
        z[1, t] = 0.95 * z[1, t - 1] + z[1, t]
    z[2] = np.round(z[2])
    data = Data(data=z, dim_order="ps")
    x = data.to_numpy(squeeze=True)
    spi = SoftDynamicTimeWarping(global_constraint=constraint)
    for i in range(4):
        for j in range(i + 1, 4):
            ref = tslearn.metrics.soft_dtw(x[i], x[j], global_constraint=constraint)
            assert spi.bivariate(data, i=i, j=j) == ref


def test_constrained_soft_dtw_with_replications_is_tslearns(tmp_path):
    """With several replications each series is multivariate: tslearn's value.

    Through a Calculator, both constraints give exactly
    `tslearn.metrics.soft_dtw` on the (T, R) series, with no SPI error.
    """
    import tslearn.metrics
    from pyspi.calculator import Calculator

    config = tmp_path / "softdtw.yaml"
    config.write_text(
        ".statistics.distance:\n"
        "  SoftDynamicTimeWarping:\n"
        "    labels: [distance]\n"
        "    configs:\n"
        "      - global_constraint: sakoe_chiba\n"
        "      - global_constraint: itakura\n"
    )
    rng = np.random.default_rng(3)
    data = Data(data=rng.standard_normal((3, 50, 2)), dim_order="psr")
    calc = Calculator(dataset=data, config=str(config))
    calc.compute(n_jobs=1)

    assert not calc.errors
    x = data.to_numpy(squeeze=True)
    for constraint in ("sakoe_chiba", "itakura"):
        A = calc.table[f"softdtw_constraint-{constraint.replace('_', '-')}"].to_numpy()
        for i in range(3):
            for j in range(i + 1, 3):
                ref = tslearn.metrics.soft_dtw(x[i], x[j], global_constraint=constraint)
                assert A[i, j] == A[j, i] == ref


def _lcss_cell_by_cell(x, y, band, eps=1.0):
    """Textbook constrained LCSS: the band limits matches, not the recursion."""
    A = np.zeros((len(x) + 1, len(y) + 1))
    for i in range(1, len(x) + 1):
        for j in range(1, len(y) + 1):
            if band[i - 1, j - 1] and abs(x[i - 1] - y[j - 1]) <= eps:
                A[i, j] = A[i - 1, j - 1] + 1
            else:
                A[i, j] = max(A[i - 1, j], A[i, j - 1])
    return A[-1, -1] / min(len(x), len(y))


@pytest.mark.parametrize("constraint", ["sakoe_chiba", "itakura"])
def test_constrained_lcss_applies_its_band_and_only_its_band(constraint):
    """Checked against the textbook recursion, not tslearn's band handling.

    tslearn before 0.10 ignores the band; 0.10 holds masked cells at zero,
    which makes Itakura LCSS 0 whenever the last samples differ by more than
    eps. Here the band limits matches, not the recursion.
    """
    import tslearn.metrics
    from pyspi.statistics.distance import LongestCommonSubsequence

    rng = np.random.default_rng(0)
    T = 100
    mask_fn = {"sakoe_chiba": tslearn.metrics.sakoe_chiba_mask,
               "itakura": tslearn.metrics.itakura_mask}[constraint]
    band = np.asarray(mask_fn(T, T), dtype=bool)
    plain = LongestCommonSubsequence()
    banded = LongestCommonSubsequence(global_constraint=constraint)
    n_below = 0
    for _ in range(10):
        z = rng.standard_normal((2, T))
        z[1, -1] = z[0, -1] + 3.0  # last samples never match
        data = Data(data=z, dim_order="ps")
        value = banded.bivariate(data, i=0, j=1)
        x, y = data.to_numpy(squeeze=True)
        assert abs(x[-1] - y[-1]) > 1.0
        assert value == _lcss_cell_by_cell(x, y, band)
        assert 0 < value <= plain.bivariate(data, i=0, j=1)
        n_below += value < plain.bivariate(data, i=0, j=1)
    assert n_below > 0


@pytest.mark.parametrize("constraint", ["sakoe_chiba", "itakura"])
def test_banded_lcss_equals_the_full_table_on_edge_cases(constraint):
    """Computing only the band gives the full table's count exactly.

    Ties (rounded data, differences of exactly eps), identical series,
    lengths down to 2 and unequal lengths, against `_lcss_cell_by_cell`.
    """
    import tslearn.metrics
    from pyspi.statistics.distance import _banded_lcss

    mask_fn = {"sakoe_chiba": tslearn.metrics.sakoe_chiba_mask,
               "itakura": tslearn.metrics.itakura_mask}[constraint]
    rng = np.random.default_rng(1)
    sizes = [(T, T) for T in (2, 3, 10, 41)] + [(17, 11), (11, 17), (30, 20)]
    for n, m in sizes:
        band = np.asarray(mask_fn(n, m), dtype=bool)
        a, b = rng.standard_normal(n), rng.standard_normal(m)
        cases = [(a, b), (np.round(a), np.round(b)),
                 (np.zeros(n), np.ones(m)), (a, np.resize(a, m))]
        for x, y in cases:
            assert _banded_lcss(x, y, constraint) == _lcss_cell_by_cell(x, y, band)


@pytest.mark.parametrize("kwargs,exc", [
    ({"i": 0}, ValueError),          # j omitted
    ({"j": 1}, ValueError),          # i omitted
    ({"i": 0, "j": 9}, IndexError),  # out of range
    ({"i": 0, "j": 1.5}, TypeError),
])
def test_bivariate_rejects_incomplete_or_invalid_indices(kwargs, exc):
    """`z[None]` is `np.newaxis`, not an error.

    Indexing the process array with None would turn the pair into the whole
    (1, M, T) block. The signature is `(data, data2, i, j)`, so
    `bivariate(data, 0, 3)` binds 0 to `data2` and 3 to `i` and leaves `j`
    unset. Incomplete, out-of-range and non-integer indices are all rejected.
    """
    from pyspi.data import Data
    from pyspi.statistics.basic import CrossCorrelation

    rng = np.random.default_rng(0)
    data = Data(data=rng.standard_normal((4, 100)), dim_order="ps")
    with pytest.raises(exc):
        CrossCorrelation(sigonly=False).bivariate(data, **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"estimator": "kernel", "kernel_width": 0},
    {"estimator": "kernel", "kernel_width": -1},
    {"estimator": "kraskov", "prop_k": 0},
    {"estimator": "kraskov", "dyn_corr_excl": -3},
])
def test_infotheory_parameters_are_validated_at_construction(kwargs):
    """A non-positive box-kernel half-width counts only the point itself.

    Every log ratio is then log(N) and the "estimate" is a constant; k < 1 has
    no kth neighbour at all. Both are rejected at construction rather than
    surfacing downstream as a degenerate number.
    """
    import pyspi.statistics.infotheory as it

    with pytest.raises(ValueError, match=">"):
        it.MutualInfo(**kwargs)


# ---------------------------------------------------------------------------
# KSG conditioning and independent continuous reference
# ---------------------------------------------------------------------------

def _brute_force_ksg_mi(x, y, k, w=0):
    """O(N^2) transcription of KSG estimator 1, written from the paper.

    Independent of pyspi's cKDTree machinery: full pairwise L-infinity
    distances, the k-th smallest excluding self, strict marginal counts, and
    psi(k) - <psi(n_x+1) + psi(n_y+1)> + <psi(m_i+1)>, where m_i is the number
    of points i may take as a neighbour (N - 1 at w=0, so the last term is
    psi(N); a Theiler window shrinks the pool). Slow, so it is only used on
    small continuous fixtures -- but it shares no code with the implementation
    it checks.
    """
    from scipy.special import digamma

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    dx = np.abs(x[:, None] - x[None, :])
    dy = np.abs(y[:, None] - y[None, :])
    dz = np.maximum(dx, dy)
    allowed = np.abs(np.arange(n)[:, None] - np.arange(n)) > w
    dz[~allowed] = np.inf
    eps = np.sort(dz, axis=1)[:, k - 1]
    n_x = ((dx < eps[:, None]) & allowed).sum(axis=1)
    n_y = ((dy < eps[:, None]) & allowed).sum(axis=1)
    return float(digamma(k) - np.mean(digamma(n_x + 1) + digamma(n_y + 1))
                 + np.mean(digamma(allowed.sum(axis=1) + 1)))


def test_ksg_matches_an_independent_brute_force_reference():
    """Tie-free continuous data, where both implementations are unambiguous.

    This pins the neighbour counting and digamma assembly independently of the
    implementation's cKDTree path.
    """
    from pyspi.statistics.infotheory import _knn_condition, _ksg_mi_pair

    rng = np.random.default_rng(7)
    n = 300
    z = rng.standard_normal(n)
    x, y = z, 0.7 * z + np.sqrt(1 - 0.49) * rng.standard_normal(n)

    for k in (1, 4, 10):
        conditioned = _knn_condition(np.column_stack([x, y]))
        expected = _brute_force_ksg_mi(conditioned[:, 0], conditioned[:, 1], k)
        assert _ksg_mi_pair(x, y, k, 0) == pytest.approx(expected, abs=1e-12), k


@pytest.mark.parametrize("w", [0, 2])
def test_ksg_strict_radius_matches_exact_pairwise_counting_near_boundary(w):
    """A relative epsilon shrink must not remove genuine interior points."""
    from pyspi.statistics.infotheory import _knn_condition, _ksg_mi_pair

    rng = np.random.default_rng(0)
    x = rng.standard_normal(8)
    y = x + 1e-10 * rng.standard_normal(8)
    conditioned = _knn_condition(np.column_stack([x, y]))
    expected = _brute_force_ksg_mi(
        conditioned[:, 0], conditioned[:, 1], 1, w
    )
    assert _ksg_mi_pair(x, y, 1, w) == pytest.approx(expected, abs=1e-12)
    if w == 0:
        assert expected == pytest.approx(1.5928571428571427, abs=1e-15)


@pytest.mark.parametrize("seed", [0, 42, 53])
def test_knn_condition_is_affine_and_process_permutation_covariant(seed):
    """Exercise valid conditioning before any KSG formula."""
    from pyspi.statistics.infotheory import _knn_condition

    rng = np.random.default_rng(seed)
    X = rng.standard_normal((100, 3))

    base = _knn_condition(X)
    order = [2, 1, 0]
    assert np.array_equal(_knn_condition(X[:, order]), base[:, order])

    scales = np.array([-3.0, 7.0, -0.25])
    offsets = np.array([2.0, -5.0, 9.0])
    moved = _knn_condition(X * scales + offsets)
    assert np.allclose(moved, base * np.sign(scales), atol=5e-15, rtol=0)


def test_knn_condition_accepts_duplicates_but_rejects_constant_and_nonfinite():
    from pyspi.statistics.infotheory import _knn_condition

    x = np.r_[np.zeros(4), np.ones(22)]
    assert np.all(np.isfinite(_knn_condition(x)))
    for bad in (np.ones(10), np.r_[np.arange(9.0), np.nan], np.r_[np.arange(9.0), np.inf]):
        with pytest.raises(ValueError):
            _knn_condition(bad)


def test_tie_free_input_is_bit_identical_with_and_without_tie_break():
    """Fully-unique data must not be touched at all by the jitter step."""
    from pyspi.statistics.infotheory import _ksg_mi_pair, _tie_break

    rng = np.random.default_rng(4)
    x, y = rng.standard_normal(300), rng.standard_normal(300)
    assert _tie_break(x, 0) is not None and np.array_equal(_tie_break(x, 0), x)
    assert np.array_equal(_tie_break(y, 1), y)
    # Repeat calls are identical (no hidden state).
    assert _ksg_mi_pair(x, y, 4, 0) == _ksg_mi_pair(x.copy(), y.copy(), 4, 0)


@pytest.mark.parametrize("seed", [0, 53])
@pytest.mark.parametrize("kind", ["one_duplicate", "binary", "four_level"])
def test_all_ksg_paths_handle_tied_data_deterministically(seed, kind):
    """MI, TLMI, AIS, TE and DI jitter ties the same way and stay finite."""
    import pyspi.statistics.infotheory as it
    from pyspi.data import Data

    rng = np.random.default_rng(seed)
    if kind == "one_duplicate":
        x = rng.standard_normal(160)
        y = rng.standard_normal(160)
        x[10] = x[9]
        y[10] = y[9]
    else:
        levels = 2 if kind == "binary" else 4
        x = rng.integers(0, levels, 160).astype(float)
        y = rng.integers(0, levels, 160).astype(float)
    data = Data(data=np.vstack([x, y, rng.standard_normal(160)]),
                dim_order="ps", zscore=False)

    for spi in (
        it.MutualInfo(estimator="kraskov"),
        it.TimeLaggedMutualInfo(estimator="kraskov"),
        it.TransferEntropy(estimator="kraskov"),
        it.DirectedInfo(estimator="kraskov", n=2),
    ):
        v = spi.bivariate(data, i=0, j=1)
        assert np.isfinite(v)
        assert spi.bivariate(data, i=0, j=1) == v
        # Independent data: nothing should look like a large dependence.
        assert abs(v) < 0.5, (spi.identifier, v)
    assert np.isfinite(it._ksg_ais(it._tie_break(x, 2), 2, 1, 4))


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_ksg_conditional_mi_is_invariant_to_per_coordinate_rescaling(scale):
    """The normalisation has to reach the conditioning set too, not just A and B."""
    from pyspi.statistics.infotheory import _ksg_cmi

    rng = np.random.default_rng(5)
    A = rng.standard_normal((500, 1))
    C = rng.standard_normal((500, 2))
    B = 0.6 * A + 0.4 * C[:, :1] + 0.5 * rng.standard_normal((500, 1))

    base = _ksg_cmi(A, B, C, 4, 0)
    assert _ksg_cmi(A * scale, B, C / scale, 4, 0) == pytest.approx(base, abs=1e-12)


def test_ksg_results_survive_the_parallel_boundary(tmp_path):
    """Serial and parallel must agree bit-for-bit on valid continuous data."""
    from pyspi.calculator import Calculator
    from pyspi.data import Data

    config = tmp_path / "ksg.yaml"
    config.write_text(
        ".statistics.infotheory:\n"
        "  MutualInfo:\n"
        "    labels: [infotheory]\n"
        "    configs:\n"
        "      - estimator: kraskov\n"
        "        prop_k: 4\n"
        "  TransferEntropy:\n"
        "    labels: [infotheory]\n"
        "    configs:\n"
        "      - estimator: kraskov\n"
        "        prop_k: 4\n"
        "  DirectedInfo:\n"
        "    labels: [infotheory]\n"
        "    configs:\n"
        "      - estimator: kraskov\n"
        "        prop_k: 4\n"
    )

    rng = np.random.default_rng(0)
    x = rng.standard_normal(200)
    dataset = np.vstack([
        x,
        0.6 * np.roll(x, 1) + rng.standard_normal(200),
        rng.standard_normal(200),
    ])

    tables = []
    for kwargs in ({"n_jobs": 1}, {"n_jobs": 2, "mp_context": "spawn"}):
        calc = Calculator(dataset=Data(data=dataset, dim_order="ps"),
                          config=str(config))
        calc.compute(**kwargs)
        tables.append({k: calc.table[k].to_numpy() for k in calc.spis})
    for key in tables[0]:
        assert np.array_equal(tables[0][key], tables[1][key], equal_nan=True), key


# ---------------------------------------------------------------------------
# Transfer-entropy auto-embedding: the support matrix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("estimator", ["kernel", "symbolic"])
@pytest.mark.parametrize("kwargs", [
    {"auto_embed_method": "MAX_CORR_AIS"},
    {"k_search_max": 5},
    {"tau_search_max": 3},
])
def test_auto_embedding_is_refused_by_the_estimators_that_cannot_do_it(
        estimator, kwargs):
    """No AIS criterion exists for the box-kernel or ordinal estimators.

    They reject `auto_embed_method` and the search bounds, since accepting
    them would imply an embedding had been selected when a fixed one ran.
    """
    import pyspi.statistics.infotheory as it

    with pytest.raises(ValueError, match="not implemented for estimator"):
        it.TransferEntropy(estimator=estimator, k_history=2, **kwargs)


@pytest.mark.parametrize("fixed", ["k_history", "k_tau", "l_history", "l_tau"])
def test_full_max_corr_ais_refuses_a_fixed_embedding(fixed):
    """It selects all four, so accepting a fixed one would mean ignoring it."""
    import pyspi.statistics.infotheory as it

    with pytest.raises(ValueError, match="conflicts with auto_embed_method"):
        it.TransferEntropy(estimator="gaussian",
                           auto_embed_method="MAX_CORR_AIS", **{fixed: 2})


@pytest.mark.parametrize("fixed,allowed", [
    ("k_history", False), ("k_tau", False), ("l_history", True), ("l_tau", True),
])
def test_dest_only_refuses_a_fixed_destination_and_accepts_a_fixed_source(
        fixed, allowed):
    import pyspi.statistics.infotheory as it

    build = lambda: it.TransferEntropy(
        estimator="gaussian", auto_embed_method="MAX_CORR_AIS_DEST_ONLY",
        **{fixed: 2})
    if allowed:
        assert f"_{'l' if fixed == 'l_history' else 'lt'}-2" in build().identifier
    else:
        with pytest.raises(ValueError, match="conflicts with auto_embed_method"):
            build()


@pytest.mark.parametrize("bound", ["k_search_max", "tau_search_max"])
def test_search_bounds_are_refused_without_an_auto_method(bound):
    """Search bounds only apply to an embedding search, so without an auto
    method they would have no effect; they are rejected instead."""
    import pyspi.statistics.infotheory as it

    with pytest.raises(ValueError, match="requires auto_embed_method"):
        it.TransferEntropy(estimator="gaussian", **{bound: 5})


def test_auto_embedding_identifiers_name_the_method_and_resolved_bounds():
    """The identifier names the auto-embedding method and its search bounds.

    ``MAX_CORR_AIS`` selects for both destination and source, and
    ``MAX_CORR_AIS_DEST_ONLY`` for the destination only. Defaults are resolved
    before the identifier is built, so an omitted bound still appears with the
    value actually used.
    """
    import pyspi.statistics.infotheory as it

    assert it.TransferEntropy(
        estimator="kraskov", auto_embed_method="MAX_CORR_AIS",
        k_search_max=10, tau_search_max=4
    ).identifier == "te_kraskov_NN-4_MAX-CORR-AIS_k-max-10_tau-max-4"
    # Omitted bounds resolve to 10 and 4 and are still named.
    assert it.TransferEntropy(
        estimator="kraskov", auto_embed_method="MAX_CORR_AIS"
    ).identifier == "te_kraskov_NN-4_MAX-CORR-AIS_k-max-10_tau-max-4"
    assert it.TransferEntropy(
        estimator="gaussian", auto_embed_method="MAX_CORR_AIS_DEST_ONLY",
        k_search_max=6, tau_search_max=2, l_history=3
    ).identifier == "gc_gaussian_MAX-CORR-AIS-DEST-ONLY_k-max-6_tau-max-2_l-3_lt-1"


@pytest.mark.parametrize("bad", [
    {"k_history": 2.0}, {"k_history": True}, {"k_tau": np.float64(1)},
    {"k_search_max": 1.5, "auto_embed_method": "MAX_CORR_AIS"},
])
def test_embedding_parameters_must_be_integral_and_not_boolean(bad):
    """`bool` subclasses `int`, so `k_history=True` would pass as 1, and
    `int(2.7)` silently truncates a parameter the caller meant otherwise."""
    import pyspi.statistics.infotheory as it

    with pytest.raises(TypeError, match="must be an integer"):
        it.TransferEntropy(estimator="gaussian", **bad)


def test_auto_embedding_selection_is_cached_per_process():
    """One search per (process, estimator, bounds, Theiler window), not per pair."""
    import pyspi.statistics.infotheory as it
    from pyspi.data import Data

    rng = np.random.default_rng(0)
    data = Data(data=rng.standard_normal((4, 400)), dim_order="ps", zscore=False)
    spi = it.TransferEntropy(estimator="gaussian",
                             auto_embed_method="MAX_CORR_AIS",
                             k_search_max=4, tau_search_max=2)

    calls = []
    real = it._select_embedding
    it._select_embedding = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    try:
        spi.multivariate(data)
    finally:
        it._select_embedding = real

    # 4 processes, 12 ordered pairs, 24 selections without caching.
    assert len(calls) == 4, calls
    assert len(data.ais_embedding) == 4


# ---------------------------------------------------------------------------
# CrossCorrelation: `sigonly` is a threshold, not a test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("statistic", ["max", "mean"])
def test_sigonly_returns_zero_when_no_lag_clears_the_threshold(statistic, squared):
    """An empty thresholded set is an association of zero, not of the window.

    Falling back to the unfiltered window would report the largest of ~T/2
    null sample correlations, the opposite of what a threshold is for.

    T is small on purpose. The cut is applied pointwise at every lag in a
    window of about T/2, so at a nominal 5% per lag the null keeps some lag
    almost surely for any moderate T. That is also why `sigonly` is not an
    inferential test.
    """
    from pyspi.data import Data
    from pyspi.statistics.basic import CrossCorrelation

    rng = np.random.default_rng(0)
    Z = rng.standard_normal((2, 12))
    data = Data(data=Z, dim_order="ps")
    assert np.abs(np.corrcoef(Z)[0, 1]) < 1.96 / np.sqrt(12), "fixture drifted"

    spi = CrossCorrelation(squared=squared, statistic=statistic, sigonly=True)
    assert spi.bivariate(data, i=0, j=1) == 0.0
    # ... and the unfiltered variant is emphatically not zero.
    unfiltered = CrossCorrelation(squared=squared, statistic=statistic,
                                  sigonly=False)
    assert abs(unfiltered.bivariate(Data(data=Z, dim_order="ps"), i=0, j=1)) > 0.05


@pytest.mark.parametrize("sign", [+1, -1])
def test_cross_correlation_reports_the_sign_of_the_association(sign):
    """What each reduction actually reports.

    `max` is the largest *retained positive* correlation, not the strongest
    association: on an anticorrelated pair whose true r(0) is -1, `xcorr_max`
    returns a small positive number, because the maximum of a signed profile is
    a maximum. `mean` carries the sign. The squared variants carry the strength
    without it. The test records these semantics so they are not mistaken for
    a defect.

    Asserted on the returned SPI values rather than on the cached lag profile,
    since the reduction and the thresholding are what is under test.
    """
    from pyspi.data import Data
    from pyspi.statistics.basic import CrossCorrelation

    rng = np.random.default_rng(1)
    a = rng.standard_normal(600)
    b = sign * a + 0.05 * rng.standard_normal(600)
    data = lambda: Data(data=np.vstack([a, b]), dim_order="ps")

    mean = CrossCorrelation(statistic="mean", sigonly=True).bivariate(
        data(), i=0, j=1)
    sq_max = CrossCorrelation(squared=True, statistic="max",
                              sigonly=True).bivariate(data(), i=0, j=1)
    assert np.sign(mean) == sign
    assert sq_max == pytest.approx(1.0, abs=0.01)
    if sign > 0:
        assert CrossCorrelation(statistic="max", sigonly=True).bivariate(
            data(), i=0, j=1) == pytest.approx(1.0, abs=0.01)


def test_sigonly_threshold_is_the_documented_pointwise_cut():
    """1.96/sqrt(T) on |r(l)|, applied lag by lag -- nothing more.

    Checked by reconstructing the surviving set from the cached profile and
    reducing it independently, so the test pins the rule rather than restating
    the implementation's own filter.
    """
    from pyspi.data import Data
    from pyspi.statistics.basic import CrossCorrelation

    rng = np.random.default_rng(4)
    T = 500
    a = rng.standard_normal(T)
    b = 0.4 * np.r_[0.0, a[:-1]] + rng.standard_normal(T)

    data = Data(data=np.vstack([a, b]), dim_order="ps")
    got = CrossCorrelation(statistic="mean", sigonly=True).bivariate(
        data, i=0, j=1)
    profile = data.xcorr[(0, 1)]
    kept = profile[np.abs(profile) > 1.96 / np.sqrt(T)]
    assert kept.size
    assert got == pytest.approx(float(np.mean(kept)), rel=1e-12)


# ---------------------------------------------------------------------------
# Pairwise and cross-pairwise distances
# ---------------------------------------------------------------------------

def _xpdist_by_hand(x, y, tau, statistic):
    """The definition written out: pair with an offset, stutter the ends."""
    T = len(x)

    def cost(s):
        if s == 0:
            diff = x - y
        elif s > 0:
            diff = np.concatenate([x[:s] - y[0], x[s:] - y[:T - s], x[T - 1] - y[T - s:]])
        else:
            a = -s
            diff = np.concatenate([y[:a] - x[0], y[a:] - x[:T - a], y[T - 1] - x[T - a:]])
        return float(np.sqrt(np.sum(diff ** 2) / T))

    per_lag = [cost(0)] + [min(cost(t), cost(-t)) for t in range(1, tau + 1)]
    return min(per_lag) if statistic == "min" else float(np.mean(per_lag))


@pytest.mark.parametrize("statistic", ["min", "mean"])
def test_cross_pairwise_distance_matches_the_written_out_definition(statistic):
    from pyspi.data import Data
    from pyspi.statistics.distance import CrossPairwiseDistance

    rng = np.random.default_rng(0)
    Z = rng.standard_normal((2, 120))
    data = Data(data=Z, dim_order="ps", zscore=False)
    got = CrossPairwiseDistance(tau=3, statistic=statistic).bivariate(
        data, i=0, j=1)
    assert got == pytest.approx(_xpdist_by_hand(Z[0], Z[1], 3, statistic),
                                rel=1e-12)


def test_cross_pairwise_distance_at_tau_zero_is_pairwise_euclidean_rmse():
    """The tau=0 path is the identity alignment, so the two must coincide."""
    from pyspi.data import Data
    from pyspi.statistics.distance import (CrossPairwiseDistance,
                                           PairwiseDistance)

    rng = np.random.default_rng(1)
    Z = rng.standard_normal((4, 150))
    data = lambda: Data(data=Z, dim_order="ps", zscore=False)
    off = ~np.eye(4, dtype=bool)
    a = CrossPairwiseDistance(tau=0).multivariate(data())
    b = PairwiseDistance(metric="euclidean", normalise=True).multivariate(data())
    assert np.allclose(a[off], b[off], rtol=1e-12)


def test_cross_pairwise_distance_is_symmetric_and_agrees_across_entry_points():
    from pyspi.data import Data
    from pyspi.statistics.distance import CrossPairwiseDistance

    rng = np.random.default_rng(2)
    Z = rng.standard_normal((4, 150))
    data = lambda: Data(data=Z, dim_order="ps", zscore=False)
    spi = CrossPairwiseDistance(tau=4, statistic="mean")
    table = spi.multivariate(data())
    assert np.allclose(table, table.T, equal_nan=True)
    assert spi.bivariate(data(), i=1, j=3) == pytest.approx(table[1, 3], rel=1e-12)
    # Permuting the processes permutes the matrix and nothing else.
    permuted = spi.multivariate(Data(data=Z[::-1], dim_order="ps", zscore=False))
    assert np.allclose(table, permuted[::-1, ::-1], equal_nan=True)


@pytest.mark.parametrize("seed", range(5))
def test_cross_pairwise_distance_upper_bounds_normalised_dtw(seed):
    """The stuttered alignment is a valid DTW path, and DTW minimises over them.

    So `dtw_rmse <= xpdist` holds by construction, not by coincidence -- which
    is the whole reason for stuttering the boundary rather than truncating.
    """
    from pyspi.data import Data
    from pyspi.statistics.distance import (CrossPairwiseDistance,
                                           DynamicTimeWarping)

    rng = np.random.default_rng(seed)
    Z = np.cumsum(rng.standard_normal((3, 120)), axis=1)
    data = lambda: Data(data=Z, dim_order="ps", zscore=False)
    off = ~np.eye(3, dtype=bool)
    xpdist = CrossPairwiseDistance(tau=5, statistic="min").multivariate(data())
    dtw = DynamicTimeWarping(normalise=True).multivariate(data())
    assert np.all(dtw[off] <= xpdist[off] + 1e-9)


@pytest.mark.parametrize("bad", [1.7, True, -1, float("nan"), float("inf")])
def test_cross_pairwise_distance_rejects_non_integral_tau(bad):
    """A cast such as `int(tau)` would turn 1.7 into 1 and True into 1, so tau
    must be a genuine non-negative integer."""
    from pyspi.statistics.distance import CrossPairwiseDistance

    with pytest.raises((TypeError, ValueError)):
        CrossPairwiseDistance(tau=bad)


def test_rmse_suffix_is_the_normalisation_label_not_a_metric_claim():
    """`_rmse` is the house label for `/sqrt(T)`, not a claim about the metric.

    `xpdist` and `dtw` use it for the same normalisation; a metric-specific
    suffix would add a third convention for a quantity no bundled config
    computes.
    """
    from pyspi.statistics.distance import PairwiseDistance

    for metric in ("euclidean", "cityblock", "cosine", "canberra", "braycurtis"):
        assert PairwiseDistance(metric=metric,
                                normalise=True).identifier.endswith("_rmse")


# ---------------------------------------------------------------------------
# Strict validation of the public numeric surface
# ---------------------------------------------------------------------------

def _integral_constructors():
    """(label, ctor, minimum) for every public parameter contracted as integral."""
    import pyspi.statistics.infotheory as it
    from pyspi.statistics.basic import LaggedCorrelation
    from pyspi.statistics.causal import ConvergentCrossMapping
    from pyspi.statistics.distance import (CrossPairwiseDistance,
                                           DynamicTimeWarping)

    return [
        ("prop_k", lambda v: it.MutualInfo(estimator="kraskov", prop_k=v), 1),
        ("dyn_corr_excl",
         lambda v: it.MutualInfo(estimator="kraskov", dyn_corr_excl=v), 0),
        ("n (CausalEntropy)", lambda v: it.CausalEntropy(n=v), 1),
        ("n (DirectedInfo)", lambda v: it.DirectedInfo(n=v), 1),
        ("k_history", lambda v: it.TransferEntropy(estimator="gaussian",
                                                   k_history=v), 1),
        ("k_search_max",
         lambda v: it.TransferEntropy(estimator="gaussian",
                                      auto_embed_method="MAX_CORR_AIS",
                                      k_search_max=v), 1),
        ("LaggedCorrelation.tau", lambda v: LaggedCorrelation(tau=v), 0),
        ("sakoe_chiba_radius",
         lambda v: DynamicTimeWarping(global_constraint="sakoe_chiba",
                                      sakoe_chiba_radius=v), 1),
        ("CrossPairwiseDistance.tau", lambda v: CrossPairwiseDistance(tau=v), 0),
        ("embedding_dimension",
         lambda v: ConvergentCrossMapping(embedding_dimension=v), 1),
    ]


@pytest.mark.parametrize("bad", [2.7, 1.0, True, False, "3", float("nan"),
                                 float("inf"), -float("inf")])
def test_lagged_correlation_max_tau_rejects_coercion(bad):
    from pyspi.calculator import _expand_lagged_correlation_configs

    with pytest.raises((TypeError, ValueError), match="max_tau"):
        _expand_lagged_correlation_configs([{"max_tau": bad}])


def test_valid_integer_max_tau_and_ccm_dimension_are_canonicalised():
    from pyspi.calculator import _expand_lagged_correlation_configs
    from pyspi.statistics.causal import ConvergentCrossMapping

    assert _expand_lagged_correlation_configs([{"max_tau": np.int64(2)}]) == [
        {"tau": 1}, {"tau": 2}
    ]
    spi = ConvergentCrossMapping(embedding_dimension=np.int64(2))
    assert spi._E == 2 and type(spi._E) is int
    assert spi.identifier == "ccm_E-2_mean"


@pytest.mark.parametrize("bad", [2.7, 1.0, True, False, "3", float("nan"),
                                 float("inf"), -float("inf"), None.__class__])
def test_integral_parameters_reject_non_integral_values(bad):
    """`int(2.7)` is 2 and `int(True)` is 1, so a permissive cast turns a
    plainly wrong argument into a plausible one."""
    for label, ctor, _ in _integral_constructors():
        with pytest.raises((TypeError, ValueError)):
            ctor(bad)


@pytest.mark.parametrize("value", [0, -1, -5])
def test_integral_parameters_reject_values_below_their_minimum(value):
    for label, ctor, minimum in _integral_constructors():
        if value >= minimum:
            assert ctor(value) is not None, label     # legitimately accepted
            continue
        with pytest.raises(ValueError, match=">="):
            ctor(value)


@pytest.mark.parametrize("bad", [True, False, "0.5", float("nan"),
                                 float("inf"), 0, -0.5])
def test_continuous_parameters_reject_non_finite_and_non_positive(bad):
    """`kernel_width` and `sakoe_chiba_ratio` are genuinely continuous, so a
    fractional value is legitimate -- but bool, NaN, infinity and <= 0 are not.
    """
    import pyspi.statistics.infotheory as it
    from pyspi.statistics.distance import DynamicTimeWarping

    for ctor in (lambda v: it.MutualInfo(estimator="kernel", kernel_width=v),
                 lambda v: DynamicTimeWarping(global_constraint="sakoe_chiba",
                                              sakoe_chiba_ratio=v)):
        with pytest.raises((TypeError, ValueError)):
            ctor(bad)


def test_continuous_parameters_accept_a_fractional_value():
    """The converse: a fractional value is accepted."""
    import pyspi.statistics.infotheory as it
    from pyspi.statistics.distance import DynamicTimeWarping

    assert "W-0.25" in it.MutualInfo(estimator="kernel",
                                     kernel_width=0.25).identifier
    assert "ratio-0.1" in DynamicTimeWarping(
        global_constraint="sakoe_chiba", sakoe_chiba_ratio=0.1).identifier


def test_dyn_corr_excl_accepts_only_none_integers_and_exact_auto():
    import pyspi.statistics.infotheory as it

    assert it.MutualInfo(estimator="kraskov",
                         dyn_corr_excl="AUTO").identifier.endswith("_DCE-AUTO")
    assert it.MutualInfo(estimator="kraskov",
                         dyn_corr_excl=7).identifier.endswith("_DCE-7")
    # 0 is "no window", which is what None already means, so it stays unnamed.
    assert it.MutualInfo(estimator="kraskov",
                         dyn_corr_excl=0).identifier == "mi_kraskov_NN-4"
    for bad in ("auto", "Auto", "AUTO ", "10"):
        with pytest.raises(ValueError, match="AUTO"):
            it.MutualInfo(estimator="kraskov", dyn_corr_excl=bad)


def test_validated_value_is_the_one_used_in_identifier_and_cache_key():
    """A numpy integer must canonicalise, not leak its type into the name."""
    import pyspi.statistics.infotheory as it

    spi = it.MutualInfo(estimator="kraskov", prop_k=np.int64(6),
                        dyn_corr_excl=np.int32(3))
    assert spi.identifier == "mi_kraskov_NN-6_DCE-3"
    assert spi._getkey() == ("kraskov", 6, 3)
    assert all(type(v) is int for v in spi._getkey()[1:])


@pytest.mark.parametrize("seed", [0, 53])
@pytest.mark.parametrize("w", [0, 3])
def test_ksg_mi_and_cmi_preserve_complete_time_reversal(seed, w):
    """Reversal preserves values and every |i-j| Theiler exclusion."""
    from pyspi.statistics.infotheory import (
        TimeLaggedMutualInfo, _ksg_ais, _ksg_cmi, _ksg_mi_pair,
    )

    rng = np.random.default_rng(seed)
    A = rng.standard_normal((160, 2))
    B = 0.5 * A[:, :1] + rng.standard_normal((160, 1))
    C = rng.standard_normal((160, 2))
    rev = np.arange(A.shape[0] - 1, -1, -1)
    assert _ksg_mi_pair(A[:, 0], B[:, 0], 4, w) == pytest.approx(
        _ksg_mi_pair(A[rev, 0], B[rev, 0], 4, w), abs=1e-12)
    assert _ksg_cmi(A, B, C, 4, w) == pytest.approx(
        _ksg_cmi(A[rev], B[rev], C[rev], 4, w), abs=1e-12)
    assert _ksg_mi_pair(B[:, 0], A[:, 0], 4, w) == pytest.approx(
        _ksg_mi_pair(A[:, 0], B[:, 0], 4, w), abs=1e-12)
    assert _ksg_cmi(B, A, C, 4, w) == pytest.approx(
        _ksg_cmi(A, B, C, 4, w), abs=1e-12)

    Z = np.vstack([A[:, 0], B[:, 0], C[:, 0]])
    tlmi = TimeLaggedMutualInfo(estimator="kraskov", dyn_corr_excl=w)
    base = np.asarray(tlmi.multivariate(Data(data=Z, dim_order="ps",
                                             zscore=False)), float)
    reversed_ = np.asarray(tlmi.multivariate(Data(data=Z[:, ::-1],
                                                  dim_order="ps",
                                                  zscore=False)), float)
    assert np.allclose(base, reversed_.T, equal_nan=True, atol=1e-12, rtol=0)
    assert _ksg_ais(A[:, 0], 1, 1, 4, w) == pytest.approx(
        _ksg_ais(A[::-1, 0], 1, 1, 4, w), abs=1e-12)


@pytest.mark.parametrize("seed", [0, 53])
def test_ksg_mi_and_cmi_preserve_joint_sample_permutations_at_w_zero(seed):
    """At w=0 observation labels have no role in the KSG geometry."""
    from pyspi.statistics.infotheory import _ksg_cmi, _ksg_mi_pair

    rng = np.random.default_rng(seed)
    A = rng.standard_normal((160, 2))
    B = 0.5 * A[:, :1] + rng.standard_normal((160, 1))
    C = rng.standard_normal((160, 2))
    order = rng.permutation(A.shape[0])
    assert _ksg_mi_pair(A[:, 0], B[:, 0], 4, 0) == pytest.approx(
        _ksg_mi_pair(A[order, 0], B[order, 0], 4, 0), abs=1e-12)
    assert _ksg_cmi(A, B, C, 4, 0) == pytest.approx(
        _ksg_cmi(A[order], B[order], C[order], 4, 0), abs=1e-12)


@pytest.mark.parametrize("seed", [0, 53])
def test_ksg_paths_are_affine_and_process_permutation_covariant(seed):
    """The shared conditioning contract reaches MI, TLMI, AIS, TE and DI.

    Valid continuous coordinates are tested under positive/negative affine
    marginal transformations and process relabelling.
    """
    from pyspi.statistics.infotheory import (
        DirectedInfo, MutualInfo, TimeLaggedMutualInfo, TransferEntropy,
        _ksg_ais,
    )

    rng = np.random.default_rng(seed)
    n = 128
    x = rng.standard_normal(n)
    y = 0.5 * np.roll(x, 1) + rng.standard_normal(n)
    other = rng.standard_normal(n)
    Z = np.vstack([x, y, other])
    scales = np.array([-3.0, 7.0, 0.25])[:, None]
    offsets = np.array([2.0, -5.0, 9.0])[:, None]
    order = [2, 0, 1]

    spis = (
        MutualInfo(estimator="kraskov"),
        TimeLaggedMutualInfo(estimator="kraskov"),
        TransferEntropy(estimator="kraskov", k_history=2, l_history=2),
        DirectedInfo(estimator="kraskov", n=2),
    )
    base_data = Data(data=Z, dim_order="ps", zscore=False)
    moved_data = Data(data=scales * Z + offsets, dim_order="ps", zscore=False)
    permuted_data = Data(data=Z[order], dim_order="ps", zscore=False)
    for spi in spis:
        base = np.asarray(spi.multivariate(base_data), float)
        moved = np.asarray(spi.multivariate(moved_data), float)
        permuted = np.asarray(spi.multivariate(permuted_data), float)
        assert np.allclose(base, moved, equal_nan=True, atol=1e-12,
                           rtol=0), spi.identifier
        assert np.allclose(base[np.ix_(order, order)], permuted,
                           equal_nan=True, atol=1e-12, rtol=0), spi.identifier

    assert _ksg_ais(y, 2, 1, 4) == pytest.approx(
        _ksg_ais(-3.0 * y + 2.0, 2, 1, 4), abs=1e-12)


# --------------------------------------------------------------------------
# A band-limited SPI must use its band; no SPI may read the global RNG
# --------------------------------------------------------------------------

def _psi_bands(series, **kwargs):
    from pyspi.statistics.spectral import PhaseSlopeIndex

    data = Data(data=series, dim_order="ps", zscore=True)
    return [np.asarray(PhaseSlopeIndex(fs=1, fmin=lo, fmax=hi, **kwargs).multivariate(data),
                       float)
            for lo, hi in ((0, 0.5), (0, 0.25), (0.25, 0.5))]


def test_multitaper_phase_slope_index_uses_its_frequency_band():
    """Coupling confined below 0.1 cycles/sample must not show up above 0.25.

    The band is applied only in ``_get_statistic``, so this checks that the
    band variants actually take that path rather than the backend's full-band
    method.

    Process 0 drives process 1 at a lag of thirty samples through a low-pass
    filter, so their coherence -- and with it any phase slope -- lives in the
    low band. Process 2 is independent and sets the noise level.
    """
    from scipy import signal

    rng = np.random.default_rng(7)
    T, lag = 2000, 30
    x, e = rng.standard_normal((2, T + lag))
    low = signal.filtfilt(*signal.butter(4, 0.2), x)
    series = np.stack([x[lag:], low[:-lag] / low.std() + 0.5 * e[lag:],
                       rng.standard_normal(T)])
    full, low_band, high_band = _psi_bands(series)

    assert not np.allclose(low_band, high_band, equal_nan=True)
    assert not np.allclose(full, low_band, equal_nan=True)
    noise = max(abs(low_band[0, 2]), abs(high_band[0, 2]), abs(high_band[1, 2]))
    assert low_band[0, 1] > 5 * noise             # the driver leads, in its band
    assert abs(high_band[0, 1]) < 3 * noise       # and is absent outside it
    for S in (full, low_band, high_band):         # antisymmetric throughout
        off = ~np.eye(3, dtype=bool)
        assert np.allclose(S[off], -S.T[off], atol=1e-9)


def _lagged_pair(lag, seed, T=2000):
    """Process 0 leads process 1 by ``lag`` samples, with independent noise."""
    rng = np.random.default_rng(seed)
    x, e = rng.standard_normal(T + lag), rng.standard_normal(T)
    return np.stack([x[lag:], 0.9 * x[:T] + 0.4 * e])


@pytest.mark.parametrize("lag, resolution", [
    (1, None), (2, None), (5, None), (10, None), (20, None), (30, None),
    (40, None), (45, None), (60, 0.004), (100, 0.004)])
def test_multitaper_phase_slope_index_sign_follows_the_lag(lag, resolution):
    """Positive from leader to follower in every band, for lags below fs / (2 d).

    ``d`` is the spacing of the groups of frequencies. At T = 2000 the
    default gives ``d`` = 0.0091 (full band) and 0.0093 (half bands), so the
    sign is right up to 54 samples; ``resolution=0.004`` gives ``d`` = 0.004
    and lags up to 125 samples.

    The backend's sum over all frequency pairs changes sign for lags beyond
    about 50 samples, which is why the index sums neighbouring groups only.
    """
    kwargs = {} if resolution is None else dict(resolution=resolution)
    for seed in range(3):
        series = _lagged_pair(lag, seed)
        for S in _psi_bands(series, **kwargs):
            assert S[0, 1] > 0 > S[1, 0]
            assert S[0, 1] == pytest.approx(-S[1, 0], rel=1e-9)
        for S in _psi_bands(series[::-1], **kwargs):
            assert S[1, 0] > 0 > S[0, 1]


@pytest.mark.parametrize("lag", [65, 80])
def test_multitaper_phase_slope_index_reverses_between_the_limit_and_twice_it(lag):
    """Beyond fs / (2 d), 54 samples at T = 2000, the leader reads as the follower.

    The phase step between neighbouring groups, ``2 pi lag d``, passes pi,
    so every term of the sum changes sign: for lags between the limit and
    twice it the index is negative in every band and realisation although
    process 0 leads.
    """
    for seed in range(3):
        for S in _psi_bands(_lagged_pair(lag, seed)):
            assert S[0, 1] < 0 < S[1, 0]


def test_multitaper_phase_slope_index_follows_the_phase_step_between_groups():
    """A pure delay tilts the phase spectrum by 2 pi lag per unit frequency.

    Neighbouring groups, ``d`` = 0.0091 apart at T = 2000, then differ in
    phase by ``2 pi lag d``, and each term of the sum is proportional to its
    sine: doubling a small lag doubles the index, which peaks near
    ``1 / (4 d)`` (27 samples) and is about zero at ``1 / (2 d)``
    (55 samples), where the phase step reaches pi.
    """
    def full_band(lag):
        return np.mean([_psi_bands(_lagged_pair(lag, seed))[0][0, 1] for seed in range(6)])

    one, two, four, peak, wrapped = (full_band(lag) for lag in (1, 2, 4, 27, 55))
    for ratio in (two / one, four / two):
        assert ratio == pytest.approx(2.0, rel=0.12)
    assert peak > 3 * four
    assert abs(wrapped) < 0.1 * peak


def test_multitaper_phase_slope_index_is_the_neighbouring_group_sum(monkeypatch):
    """Nolte's definition, written out pair by pair from the backend's spectra.

    At T = 600 the target width is ``w = 0.4 / sqrt(600)`` = 0.0163, so
    ``x = 0.5 / w`` = 30.6 for the band [0, 0.5] and 15.3 for each half band.
    The band is cut at fixed frequencies into ``floor(x)`` and
    ``floor(x) + 1`` equal groups; the grid frequencies less 0 Hz and fs/2
    (the rule every phase measure follows) join the group they fall in, each
    group's coherency is that of its mean cross- and auto-spectra, and the
    two sums over neighbouring groups are weighted by the fractional part of
    ``x``.

    Also: the backend's all-pairs sum, whose temporaries grow with the square
    of the number of frequencies, is never called.
    """
    import spectral_connectivity as sc
    import spectral_connectivity.connectivity as backend

    from pyspi.statistics.spectral import PhaseSlopeIndex

    def refuse(*args, **kwargs):
        raise AssertionError("the all-frequency-pairs sum was called")

    monkeypatch.setattr(backend, "_inner_combination", refuse)
    rng = np.random.default_rng(4)
    series = rng.standard_normal((3, 600))
    series[1, 3:] += 0.8 * series[0, :-3]
    multitaper = sc.Multitaper(series.T[:, None, :], sampling_frequency=1)
    conn = sc.Connectivity.from_multitaper(multitaper)
    coherency, power, freq = conn.coherency()[0], conn.power()[0], conn.frequencies

    def nolte_sum(fmin, fmax, n_groups):
        width = (fmax - fmin) / n_groups
        groups = [[] for _ in range(n_groups)]
        for k, f in enumerate(freq):
            if fmin <= f <= fmax and f != 0 and f != 0.5:
                groups[min(n_groups - 1, int((f - fmin) / width + 1e-9))].append(k)
        total = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                grouped = []
                for g in groups:
                    cross = np.mean([coherency[k, i, j] * np.sqrt(power[k, i] * power[k, j])
                                     for k in g])
                    grouped.append(cross / np.sqrt(np.mean(power[g, i]) * np.mean(power[g, j])))
                total[i, j] = sum((a.conjugate() * b).imag
                                  for a, b in zip(grouped, grouped[1:]))
        return total

    for fmin, fmax in ((0, 0.5), (0, 0.25), (0.25, 0.5)):
        x = (fmax - fmin) * np.sqrt(600) / 0.4
        K = int(x)
        expected = (1 - (x - K)) * nolte_sum(fmin, fmax, K) + (x - K) * nolte_sum(fmin, fmax, K + 1)
        got = np.asarray(PhaseSlopeIndex(fs=1, fmin=fmin, fmax=fmax).multivariate(
            Data(data=series, dim_order="ps", zscore=False)), float)
        off = ~np.eye(3, dtype=bool)
        assert np.allclose(got[off], expected[off], rtol=1e-9, atol=1e-12)
        assert got[0, 1] > 0


def test_multitaper_phase_slope_index_refuses_a_band_with_one_frequency():
    from pyspi.statistics.spectral import PhaseSlopeIndex

    data = Data(data=np.random.default_rng(0).standard_normal((2, 6)),
                dim_order="ps", zscore=False)
    with pytest.raises(ValueError, match="at least 48 observations; the series has 6"):
        PhaseSlopeIndex(fs=1, fmin=0.25, fmax=0.5).multivariate(data)


def test_no_p90_spi_depends_on_the_global_rng():
    """A statistic is a function of the data, not of what ran before it.

    The sgddtw barycenters and the MinCovDet / EllipticEnvelope fits each own a
    fixed-seed generator rather than drawing from the global NumPy stream, so
    their values do not depend on the caller's seed, on SPI order, or on serial
    versus parallel execution. (The graphical-lasso solver still *advances* the
    global stream -- scikit-learn draws a seed it never uses under cyclic
    coordinate descent -- which is harmless only while nothing reads it.)
    Every SPI is compared bit for bit except those of ``REPEAT_TOLERANCES``.
    """
    import os
    import random
    import warnings

    from pyspi.calculator import Calculator

    fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "data", "fixtures", "cml_M5_T100.npy")

    def table(seed):
        calc = Calculator(dataset=Data(data=fixture, dim_order="sp"),
                          config="benchmarked_p90", verbose=False)
        np.random.seed(seed)
        random.seed(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc.compute(progress=False)
        return calc.table

    first, second = table(1), table(2)
    changed = table_differences(second, first, REPEAT_TOLERANCES)
    assert not changed, "\n".join(changed)


def test_table_differences_reports_what_falls_outside_its_tolerance():
    import pandas as pd

    columns = pd.MultiIndex.from_product([["exact", "loose"], ["a", "b"]])
    ref = pd.DataFrame([[1.0, 2.0, 0.5, np.nan]], columns=columns)

    def changed(exact, loose, nan_cell=np.nan):
        table = pd.DataFrame([[1.0, exact, loose, nan_cell]], columns=columns)
        return table_differences(table, ref, {"loose": (1e-6, 1e-3)})

    assert changed(2.0, 0.5) == []
    assert changed(2.0, 0.5 * (1 + 1e-4)) == []
    assert [line.split(":")[0] for line in changed(2.0, 0.51)] == ["loose"]
    assert [line.split(":")[0] for line in changed(2.0, 0.5, 0.0)] == ["loose"]
    assert [line.split(":")[0] for line in changed(2.0 + 1e-12, 0.5)] == ["exact"]


# --------------------------------------------------------------------------
# Distance correlation evaluates the retained half only
# --------------------------------------------------------------------------

def _dcorr_inputs():
    rng = np.random.default_rng(733)
    t = 64
    ar = rng.standard_normal((4, t))
    for k in range(1, t):
        ar[:, k] += 0.8 * ar[:, k - 1]
    tied = np.round(rng.standard_normal((4, t)))
    constant = rng.standard_normal((4, t))
    constant[1] = 2.5
    return {
        "iid": rng.standard_normal((5, t)),
        "autocorrelated": ar,
        "tied": tied,
        "constant process": constant,
        "large offset": 1e8 + rng.standard_normal((3, t)),
        "T=4": rng.standard_normal((3, 4)),
        "T=3": rng.standard_normal((3, 3)),
        "two processes": rng.standard_normal((2, t)),
    }


@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("case", list(_dcorr_inputs()))
def test_distance_correlation_equals_the_both_orders_pair_loop(case, biased):
    """Same matrix, bit for bit, as evaluating both orders and keeping one.

    Constant and three-sample inputs are included: the outcome (NaN, or a
    raised error) must match as well.
    """
    import warnings

    from pyspi.base import Directed
    from pyspi.statistics.distance import DistanceCorrelation

    def both_orders(spi, data):
        # What `Undirected.multivariate` did before it evaluated i < j only.
        A = Directed.multivariate(spi, data)
        lower = np.tril_indices(data.n_processes, -1)
        A[lower] = A.T[lower]
        return A

    series = _dcorr_inputs()[case]
    spi = DistanceCorrelation(biased=biased)

    def run(method):
        data = unchecked_data(series)
        before = data.to_numpy().copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                out = ("ok", np.asarray(method(spi, data), float))
            except Exception as e:
                out = ("raised", type(e).__name__, str(e))
        assert np.array_equal(data.to_numpy(), before, equal_nan=True)
        return out

    retained, reference = (run(DistanceCorrelation.multivariate),
                           run(both_orders))
    assert retained[0] == reference[0]
    if retained[0] == "raised":
        assert retained == reference
    else:
        assert np.array_equal(retained[1], reference[1], equal_nan=True)
        assert np.array_equal(retained[1], retained[1].T, equal_nan=True)
        assert np.isnan(np.diag(retained[1])).all()


def _hyppo_pair_value(spi, z, i, j):
    """The value from hyppo's public statistic, as pyspi computed it before
    it cached each series' centred distances."""
    from hyppo.independence import Dcorr
    from pyspi.statistics import distance as D

    if isinstance(spi, D.CrossDistanceCorrelation):
        return D._lagged_sum(Dcorr(compute_distance=None), z[j], z[i],
                             spi._max_lag)
    if isinstance(spi, D.HilbertSchmidtIndependenceCriterion):
        return Dcorr(bias=spi._biased, compute_distance=None).statistic(
            D._median_gaussian_distance(z[i]), D._median_gaussian_distance(z[j]))
    # Exact distances (from the differences), which pyspi uses; hyppo's own
    # default is scikit-learn's expansion.
    def exact(v):
        v = np.asarray(v, dtype=float).reshape(len(v), -1)
        return np.sqrt(((v[:, None, :] - v[None, :, :]) ** 2).sum(axis=-1))
    return Dcorr(bias=spi._biased, compute_distance=None).statistic(
        exact(z[i]), exact(z[j]))


@pytest.mark.parametrize("budget", [None, 1])
@pytest.mark.parametrize("make", [
    lambda D: D.DistanceCorrelation(), lambda D: D.DistanceCorrelation(biased=True),
    lambda D: D.HilbertSchmidtIndependenceCriterion(),
    lambda D: D.HilbertSchmidtIndependenceCriterion(biased=True),
    lambda D: D.CrossDistanceCorrelation(max_lag=1),
    lambda D: D.CrossDistanceCorrelation(max_lag=10)])
def test_distance_correlation_family_is_bitwise_hyppos(make, budget, monkeypatch):
    """`multivariate` and `bivariate` equal hyppo's statistic exactly.

    The cached path calls hyppo's private centring and sum, so this also
    fails if a hyppo release changes them. ``budget=1`` holds one series
    per block, which exercises the eviction path.
    """
    from pyspi.statistics import distance as D

    if budget is not None:
        monkeypatch.setattr(D, "_DCORR_CACHE_BYTES", budget)
    rng = np.random.default_rng(11)
    series = rng.standard_normal((5, 60))
    series[1] = np.cumsum(series[1])
    series[2] = np.round(series[2])  # ties
    data = Data(data=series, dim_order="ps")
    z = data.to_numpy()
    spi = make(D)
    A = spi.multivariate(data)
    for i in range(5):
        for j in range(5):
            if i != j:
                ref = _hyppo_pair_value(spi, z, i, j)
                assert A[i, j] == ref, (i, j)
                assert spi.bivariate(data, i=i, j=j) == ref, (i, j)


def test_distance_correlation_centres_each_series_once(monkeypatch):
    """One centring per series, not two per pair, when the series fit in
    `_DCORR_CACHE_BYTES`."""
    from pyspi.statistics import distance as D

    calls = []
    inner = D._centred
    monkeypatch.setattr(D, "_centred",
                        lambda dist, bias: calls.append(1) or inner(dist, bias))
    D.DistanceCorrelation().multivariate(_data(m=6, t=40))
    assert len(calls) == 6


@pytest.mark.parametrize("value, expected", [(None, 2**31), ("0", 0),
                                             ("268435456", 2**28)])
def test_dcorr_cache_bytes_reads_a_whole_number_of_bytes(value, expected,
                                                         monkeypatch):
    from pyspi.statistics import distance as D

    if value is None:
        monkeypatch.delenv("PYSPI_DCORR_CACHE_BYTES", raising=False)
    else:
        monkeypatch.setenv("PYSPI_DCORR_CACHE_BYTES", value)
    assert D._dcorr_cache_bytes() == expected


@pytest.mark.parametrize("value", ["2GB", "1e9", "-1", ""])
def test_bad_dcorr_cache_bytes_names_the_variable_on_import(value):
    """The module reads the variable on import, so a bad value stops any
    config with a distance SPI from loading; the error says why."""
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYSPI_DCORR_CACHE_BYTES=value)
    run = subprocess.run(
        [sys.executable, "-c", "import pyspi.statistics.distance"],
        env=env, capture_output=True, text=True)
    assert run.returncode != 0
    last = run.stderr.strip().splitlines()[-1]
    assert last.startswith("ValueError: PYSPI_DCORR_CACHE_BYTES")
    assert "whole number of bytes" in last and repr(value) in last


@pytest.mark.parametrize("m, budget, centrings",
                         [(5, 5, 5), (7, 7, 7), (6, 6, 6), (6, 5, 10)])
def test_distance_correlation_centres_once_when_all_series_fit(m, budget,
                                                               centrings,
                                                               monkeypatch):
    """A budget of exactly M items holds them all, so each series is centred
    once. With odd M, blocks of half the budget would split the series
    unevenly and centre some again (8 for M = 5, 11 for M = 7). One item
    less than M = 6 falls back to blocks {0,1}, {2,3}, {4,5}, where series
    2-5 are centred again after an eviction (6 + 4)."""
    from pyspi.statistics import distance as D

    calls = []
    inner = D._centred
    monkeypatch.setattr(D, "_centred",
                        lambda dist, bias: calls.append(1) or inner(dist, bias))
    monkeypatch.setattr(D, "_DCORR_CACHE_BYTES", budget * 8 * 40 * 40)
    D.DistanceCorrelation().multivariate(_data(m=m, t=40))
    assert len(calls) == centrings


@pytest.mark.parametrize("biased", [False, True])
def test_distance_correlation_matches_the_double_centring_definition(biased):
    """Szekely's sample statistic written out from distance matrices.

    Biased: dCor, the square root of the ratio of double-centred sums.
    Unbiased: the U-centred estimate of dCor^2 (Szekely & Rizzo 2014), which
    can be negative and is not square-rooted.
    """
    from pyspi.statistics.distance import DistanceCorrelation

    rng = np.random.default_rng(5)
    n = 50
    x = rng.standard_normal(n)
    series = np.stack([x, x ** 2 + 0.3 * rng.standard_normal(n),
                       rng.standard_normal(n)])

    def centred(v):
        d = np.abs(v[:, None] - v[None, :])
        if biased:
            return d - d.mean(0) - d.mean(1)[:, None] + d.mean()
        u = (d - d.sum(0) / (n - 2) - d.sum(1)[:, None] / (n - 2)
             + d.sum() / ((n - 1) * (n - 2)))
        np.fill_diagonal(u, 0)
        return u

    def dcorr(a, b):
        A, B = centred(a), centred(b)
        ratio = (A * B).sum() / np.sqrt((A * A).sum() * (B * B).sum())
        return np.sqrt(ratio) if biased else ratio

    S = DistanceCorrelation(biased=biased).multivariate(
        Data(data=series, dim_order="ps", zscore=False))
    for i in range(3):
        for j in range(3):
            if i != j:
                assert S[i, j] == pytest.approx(dcorr(series[i], series[j]), abs=1e-12)
    # Nonlinear dependence with zero correlation. The biased statistic sits
    # near 0.2 for independent series of this length, so the margin is modest.
    assert S[0, 1] > 2 * abs(S[0, 2])
