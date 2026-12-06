"""
The directed spectral SPIs factorise each pair on a grid of at least ``8 T`` frequencies.

Wilson's factor reproduces the cross-spectral matrix only up to an error that
falls with the frequency grid, and ``dcoh`` (with ``pdcoh``, ``dtf``, ...) is
read off that factor. On a grid of ``T`` points its band statistic was off by
up to 0.02 (``mean``) and 0.16 (``max``) on the ``var1`` and ``cml``
fixtures, against a grid of ``128 T``; on the ``8 T`` grid it is within 3e-3.
"""

from pathlib import Path

import numpy as np
import pytest

from pyspi.data import Data
from pyspi.statistics import spectral

FIXTURES = Path(__file__).parent / "data" / "fixtures"
TOLERANCE = 5e-3


def _dcoh(monkeypatch, dataset, statistic, grid=None):
    if grid is not None:
        monkeypatch.setattr(spectral, "_wilson_fft_samples", grid)
    data = Data(np.load(FIXTURES / f"{dataset}.npy"), dim_order="sp")
    return np.array(spectral.DirectedCoherence(statistic=statistic).multivariate(data), float)


@pytest.mark.parametrize("dataset", ["var1_M3_T100", "cml_M5_T100"])
@pytest.mark.parametrize("statistic", ["mean", "max"])
def test_directed_coherence_is_near_its_value_on_a_much_finer_grid(
        monkeypatch, dataset, statistic):
    got = _dcoh(monkeypatch, dataset, statistic)
    fine = _dcoh(monkeypatch, dataset, statistic, grid=lambda n_time_samples: 128 * n_time_samples)
    np.testing.assert_allclose(got, fine, rtol=0, atol=TOLERANCE)


def test_the_coarse_grid_would_fail_the_same_check(monkeypatch):
    """The tolerance is tight enough to see the defect it guards against."""
    fine = _dcoh(monkeypatch, "var1_M3_T100", "mean", grid=lambda n_time_samples: 128 * n_time_samples)
    coarse = _dcoh(monkeypatch, "var1_M3_T100", "mean", grid=lambda n_time_samples: n_time_samples)
    assert np.nanmax(abs(coarse - fine)) > TOLERANCE


def test_every_pair_holds_the_same_frequency_array():
    """The grid is ``8 T`` points long, and one copy of it is shared by every pair."""
    data = Data(np.load(FIXTURES / "cml_M5_T100.npy"), dim_order="sp")
    spectral.DirectedCoherence().multivariate(data)
    conns = list(data._spectral_bv_conn.values())
    assert len(conns) == 20
    assert len({id(conn._frequencies) for conn in conns}) == 1
    assert conns[0]._frequencies.size == spectral._wilson_fft_samples(100) == 1024
