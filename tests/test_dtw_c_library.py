"""DynamicTimeWarping when dtaidistance is installed without its C library.

dtaidistance then computes the distance in pure Python. The values must be the
ones its C library gives, with one clear warning and no error logged by
dtaidistance itself.
"""
import logging
import warnings

import numpy as np
import pytest

from pyspi.data import Data
from pyspi.statistics import distance
from pyspi.statistics.distance import DynamicTimeWarping

dtw_module = pytest.importorskip("dtaidistance.dtw")


def _matrix(kwargs):
    data = Data(np.random.default_rng(0).standard_normal((4, 60)))
    return DynamicTimeWarping(**kwargs).multivariate(data)


@pytest.mark.parametrize("kwargs", [
    {},
    {"global_constraint": "sakoe_chiba"},
    {"global_constraint": "sakoe_chiba", "sakoe_chiba_radius": 3},
])
def test_values_without_the_c_library_match_and_warn_once(kwargs, monkeypatch, caplog):
    reference = _matrix(kwargs)

    monkeypatch.setattr(dtw_module, "dtw_cc", None)
    monkeypatch.setattr(distance, "_warned_dtaidistance_python", False)
    with caplog.at_level(logging.WARNING, logger="be.kuleuven.dtai.distance"), \
            warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first, second = _matrix(kwargs), _matrix(kwargs)

    np.testing.assert_allclose(first, reference, rtol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(second, first)
    messages = [str(w.message) for w in caught
                if "C library could not be loaded" in str(w.message)]
    assert len(messages) == 1, [str(w.message) for w in caught]
    assert "brew install libomp" in messages[0]
    logged = [r.getMessage() for r in caplog.records
              if r.name.startswith("be.kuleuven.dtai")
              and r.levelno >= logging.WARNING]
    assert not logged, logged
