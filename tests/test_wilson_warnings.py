"""Every SPI read off a Wilson factorisation warns when the factorisation did not converge.

The directed spectral SPIs (``dcoh``, ``pdcoh``, ...) share one factorisation
per ordered pair, and the nonparametric spectral GC SPIs one per dataset, all
cached on the ``Data``. Each SPI that reads a factorisation which reached
Wilson's iteration cap must warn for itself, whichever SPI computed it, and
the Calculator attributes the warning to that SPI however it is run.
"""

import functools
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

import pyspi
from pyspi.calculator import Calculator
from pyspi.data import Data
from pyspi.statistics import spectral

FIXTURES = Path(__file__).parent / "data" / "fixtures"
CAP = "Wilson's spectral factorisation did not converge"


def _unconverged_data():
    """Seven Kuramoto oscillators, whose factorisations are capped by ``_force_iteration_cap``."""
    return Data(data=str(FIXTURES / "kuramoto_M7_T100.npy"), dim_order="sp")


def _converged_data():
    return Data(np.random.default_rng(0).standard_normal((4, 200)), dim_order="ps")


def _force_iteration_cap(monkeypatch, pairs=None):
    """
    Stop Wilson's iteration after one step, so a factorisation reaches the cap.

    Every SPI read off Wilson's factor factorises on a grid of at least
    ``8 T`` frequencies, where it converges for the Kuramoto fixture; the cap
    is forced so that its warning can still be tested. With ``pairs``, only
    those ordered pairs of the directed spectral SPIs reach it. It applies to
    this process and to workers forked from it, not to spawned ones.
    """
    capped = functools.partial(spectral.minimum_phase_decomposition, max_iterations=1)
    if pairs is None:
        monkeypatch.setattr(spectral, "minimum_phase_decomposition", capped)
        return
    decompose = spectral.minimum_phase_decomposition

    def factor(conn):
        spectral.minimum_phase_decomposition = capped if conn.pair in pairs else decompose
        try:
            return spectral._minimum_phase_factor(conn._expectation_cross_spectral_matrix())
        finally:
            spectral.minimum_phase_decomposition = decompose

    factor = functools.cached_property(factor)
    factor.__set_name__(spectral._FactoredConnectivity, "_minimum_phase_factor")
    monkeypatch.setattr(spectral._FactoredConnectivity, "_minimum_phase_factor", factor)


# The forced cap reaches worker processes only when they are forked, which
# pyspi does on Linux (`_parallel.default_mp_context`).
_PARALLEL = pytest.param(2, marks=pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="workers are forked on Linux only"))


def _wilson_config(tmp_path, spi="DirectedCoherence"):
    """The ``DirectedCoherence`` or nonparametric ``SpectralGrangerCausality`` entries of ``full``."""
    full = yaml.safe_load(
        (Path(pyspi.__file__).parent / "configs" / "full.yaml").read_text())
    classes = full[".statistics.spectral"]
    sgc = dict(classes["SpectralGrangerCausality"])
    sgc["configs"] = [c for c in sgc["configs"] if c.get("method") == "nonparametric"]
    config = tmp_path / "wilson.yaml"
    entries = {"DirectedCoherence": classes["DirectedCoherence"],
               "SpectralGrangerCausality": sgc}
    config.write_text(yaml.safe_dump({".statistics.spectral": {spi: entries[spi]}}))
    return config


def _relayed(caught):
    """``{identifier: [message, ...]}`` for the non-convergence warnings a Calculator relayed."""
    found = {}
    for w in caught:
        message = str(w.message)
        if CAP in message:
            spi = message.split('SPI "')[1].split('"')[0]
            found.setdefault(spi, []).append(message)
    return found


def _direct(caught):
    """The non-convergence warnings caught from calling an SPI directly."""
    return [str(w.message) for w in caught if CAP in str(w.message)]


def _check_every_spi_warns(calc, expected, n_jobs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calc.compute(n_jobs=n_jobs, progress=False,
                     mp_context="fork" if n_jobs > 1 else None)

    found = _relayed(caught)
    assert set(found) == expected
    # One warning per SPI, which the Calculator relays under its identifier.
    for spi, messages in found.items():
        assert len(messages) == 1, messages
        assert messages[0].startswith(
            f'SPI "{spi}": RuntimeWarning: Wilson\'s spectral factorisation')
    # The values are kept: non-convergence is reported, not an error.
    assert not calc.errors


@pytest.mark.parametrize("n_jobs", [1, _PARALLEL])
def test_every_directed_coherence_spi_of_full_warns_when_the_factorisation_does_not_converge(
        tmp_path, monkeypatch, n_jobs):
    _force_iteration_cap(monkeypatch)
    calc = Calculator(dataset=_unconverged_data(), config=str(_wilson_config(tmp_path)))
    expected = set(calc.spis)
    assert len(expected) == 6
    assert {s.split("_")[0] for s in expected} == {"dcoh"}
    _check_every_spi_warns(calc, expected, n_jobs)


@pytest.mark.parametrize("n_jobs", [1, _PARALLEL])
def test_every_spectral_gc_spi_of_full_warns_when_the_factorisation_does_not_converge(
        tmp_path, monkeypatch, n_jobs):
    _force_iteration_cap(monkeypatch)
    calc = Calculator(dataset=_unconverged_data(),
                      config=str(_wilson_config(tmp_path, "SpectralGrangerCausality")))
    expected = set(calc.spis)
    assert len(expected) == 6
    assert {s.split("_")[0] for s in expected} == {"sgc"}
    assert all("nonparametric_" in s for s in expected)
    _check_every_spi_warns(calc, expected, n_jobs)


def test_the_warning_names_the_ordered_pairs_that_did_not_converge(monkeypatch):
    _force_iteration_cap(monkeypatch, pairs={(0, 6), (4, 6), (6, 0), (6, 4)})
    data = _unconverged_data()
    spis = [spectral.DirectedCoherence(), spectral.DirectedCoherence(statistic="max"),
            spectral.PartialDirectedCoherence(), spectral.DirectedTransferFunction()]
    for spi in spis:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spi.multivariate(data)
        found = _direct(caught)
        assert len(found) == 1, (spi.identifier, found)
        assert found[0].startswith(
            "Wilson's spectral factorisation did not converge for 4 of 42 ordered "
            "pairs: (0, 6), (4, 6), (6, 0), (6, 4).")


def test_spectral_gc_counts_the_pairs_that_did_not_converge(monkeypatch):
    _force_iteration_cap(monkeypatch)
    data = _unconverged_data()
    for statistic in ("mean", "max"):
        spi = spectral.SpectralGrangerCausality(statistic=statistic)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spi.multivariate(data)
        found = _direct(caught)
        assert len(found) == 1, (spi.identifier, found)
        assert "did not converge for 21 of 21 pairs." in found[0]


def test_a_single_pair_warns_from_bivariate(monkeypatch):
    _force_iteration_cap(monkeypatch, pairs={(6, 0)})
    data = _unconverged_data()
    spi = spectral.DirectedCoherence()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spi.bivariate(data, i=6, j=0)
        spi.bivariate(data, i=1, j=0)
    found = _direct(caught)
    assert len(found) == 1
    assert "for 1 of 1 ordered pairs: (6, 0)." in found[0]


@pytest.mark.parametrize("spi", ["DirectedCoherence", "SpectralGrangerCausality"])
def test_a_converged_factorisation_gives_no_warning(tmp_path, spi):
    calc = Calculator(dataset=_converged_data(), config=str(_wilson_config(tmp_path, spi)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calc.compute(progress=False)
    assert not _relayed(caught)
    assert not [w for w in caught if "spectral_connectivity" in str(w.message)]
