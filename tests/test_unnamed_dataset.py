"""Messages about a dataset that was given no name.

The non-finite-values error and the progress bar name the dataset when it has
a name, and otherwise say "the dataset" rather than "None".
"""
import numpy as np
import pytest

from pyspi.calculator import Calculator
from pyspi.data import Data
from pyspi.statistics.basic import SpearmanR


def _series(n=100):
    return np.random.default_rng(0).standard_normal((2, n))


def _with_nan(x):
    x = x.copy()
    x[3] = np.nan
    return x


@pytest.mark.parametrize("make", [
    lambda: Data(_series()).add_process(_with_nan(_series()[0])),
    lambda: SpearmanR().bivariate(_series()[0], _with_nan(_series()[1])),
    lambda: Data(np.vstack([_series()[0], _with_nan(_series()[1])])),
], ids=["add_process", "bivariate", "Data"])
def test_non_finite_error_for_an_unnamed_dataset(make):
    with pytest.raises(ValueError) as exc:
        make()
    message = str(exc.value)
    assert message.startswith("The dataset contains non-finite values")
    assert "None" not in message


def test_non_finite_error_names_a_named_dataset():
    with pytest.raises(ValueError, match=r"^Dataset meg contains non-finite"):
        Data(np.vstack([_series()[0], _with_nan(_series()[1])]), name="meg")


@pytest.mark.parametrize("name, label", [
    (None, "Processing [cov_EmpiricalCovariance]"),
    ("meg", "Processing [meg: cov_EmpiricalCovariance]"),
])
def test_progress_bar_label(name, label, capsys):
    calc = Calculator(dataset=_series(), name=name, config="fabfour",
                      verbose=False)
    calc.compute(progress=True)
    err = capsys.readouterr().err
    assert label in err
    assert "None" not in err
