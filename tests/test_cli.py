import numpy as np
import pytest

from pyspi import __main__ as cli


@pytest.fixture
def data_file(tmp_path):
    path = tmp_path / "ts.npy"
    np.save(path, np.random.default_rng(0).standard_normal((3, 60)))
    return path


def _boom(*a, **k):
    raise AssertionError("computation started before arguments were validated")


def test_bad_output_suffix_fails_before_computing(monkeypatch, data_file, capsys):
    monkeypatch.setattr(cli, "Calculator", _boom)
    with pytest.raises(SystemExit) as exc:
        cli.main(["compute", "--data", str(data_file), "--output", "out.parquet"])
    assert exc.value.code == 2
    assert "unsupported output suffix" in capsys.readouterr().err


def test_missing_output_directory_fails_before_computing(monkeypatch, data_file, tmp_path, capsys):
    monkeypatch.setattr(cli, "Calculator", _boom)
    with pytest.raises(SystemExit) as exc:
        cli.main(["compute", "--data", str(data_file),
                  "--output", str(tmp_path / "missing" / "out.npz")])
    assert exc.value.code == 2
    assert "does not exist" in capsys.readouterr().err


def test_zero_n_jobs_fails_before_computing(monkeypatch, data_file, capsys):
    monkeypatch.setattr(cli, "Calculator", _boom)
    with pytest.raises(SystemExit) as exc:
        cli.main(["compute", "--data", str(data_file), "--n-jobs", "0"])
    assert exc.value.code == 2
    assert "n_jobs" in capsys.readouterr().err


def test_cli_honours_pyspi_n_jobs(monkeypatch, data_file):
    seen = {}
    real = cli.Calculator.compute

    def spy(self, n_jobs=None, **kw):
        seen["n_jobs"] = n_jobs
        return real(self, n_jobs=1, **kw)

    monkeypatch.setattr(cli.Calculator, "compute", spy)
    monkeypatch.setenv("PYSPI_N_JOBS", "3")
    assert cli.main(["compute", "--data", str(data_file), "--config", "fabfour",
                     "--quiet"]) == 0
    assert seen["n_jobs"] is None  # left to the library, which reads PYSPI_N_JOBS


def test_dim_order_sp_reads_one_column_per_process(tmp_path):
    import pyspi

    X = np.random.default_rng(0).standard_normal((3, 60))
    np.save(tmp_path / "ps.npy", X)
    np.save(tmp_path / "sp.npy", X.T)
    cli.main(["compute", "--data", str(tmp_path / "ps.npy"), "--config", "fabfour",
              "--output", str(tmp_path / "ps.npz"), "--quiet"])
    cli.main(["compute", "--data", str(tmp_path / "sp.npy"), "--config", "fabfour",
              "--dim-order", "sp", "--output", str(tmp_path / "sp.npz"), "--quiet"])
    assert pyspi.load_table(tmp_path / "sp.npz").equals(
        pyspi.load_table(tmp_path / "ps.npz"))


def _orientation_warnings(record):
    return [w for w in record if issubclass(w.category, UserWarning)
            and "processes of" in str(w.message)]


@pytest.mark.parametrize("flag, warns", [([], True), (["--dim-order", "ps"], False),
                                         (["--dim-order", "sp"], False)])
def test_dim_order_flag_states_the_layout(tmp_path, flag, warns):
    import warnings

    np.save(tmp_path / "wide.npy", np.random.default_rng(0).standard_normal((30, 20)))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        cli.main(["compute", "--data", str(tmp_path / "wide.npy"), "--config", "fabfour",
                  "--output", str(tmp_path / "out.npz"), "--quiet", "--allow-partial", *flag])
    found = _orientation_warnings(record)
    assert bool(found) == warns
    if warns:
        assert "dim_order='sp'" in str(found[0].message)
        assert "dim_order='ps'" in str(found[0].message)


def _config(tmp_path, order):
    path = tmp_path / "config.yaml"
    path.write_text(
        ".statistics.basic:\n"
        "  Covariance:\n"
        "    labels: [undirected]\n"
        "    configs:\n"
        "      - estimator: EmpiricalCovariance\n"
        ".statistics.spectral:\n"
        "  SpectralGrangerCausality:\n"
        "    labels: [directed]\n"
        "    configs:\n"
        "      - method: parametric\n"
        f"        order: {order}\n")
    return path


def test_a_not_appropriate_spi_is_reported_and_is_not_a_failure(data_file, tmp_path, capsys):
    """Order 20 needs 61 observations; the data has 60."""
    import warnings

    out = tmp_path / "out.npz"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        status = cli.main(["compute", "--data", str(data_file), "--config",
                           str(_config(tmp_path, 20)), "--output", str(out), "--quiet"])
    err = capsys.readouterr().err
    assert status == 0
    assert "1 of 2 SPI(s) are not appropriate for this dataset (NaN, not failed): " in err
    assert "sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-5_order-20" in err
    assert "failed:" not in err and "Exiting 1" not in err

    from pyspi import load_results
    res = load_results(out)
    assert res.errors == {}
    (reason,) = res.not_appropriate.values()
    assert "order 20 needs at least 61 observations" in reason


@pytest.mark.parametrize("quiet", [False, True])
def test_quiet_hides_the_progress_bar(data_file, tmp_path, capsys, quiet):
    flags = ["--quiet"] if quiet else []
    assert cli.main(["compute", "--data", str(data_file), "--config", "fabfour",
                     "--output", str(tmp_path / "out.npz"), *flags]) == 0
    err = capsys.readouterr().err
    assert ("Processing [" in err) is not quiet


def _config_seen_by_calculator(monkeypatch, data_file, *flags):
    """The ``config`` that ``pyspi compute`` passes to Calculator."""
    seen = {}

    def spy(**kwargs):
        seen.update(kwargs)
        raise ValueError("stop before computing")

    monkeypatch.setattr(cli, "Calculator", spy)
    with pytest.raises(SystemExit, match="stop before computing"):
        cli.main(["compute", "--data", str(data_file), *flags])
    return seen["config"]


def test_default_config_is_fastest_90(monkeypatch, data_file):
    assert _config_seen_by_calculator(monkeypatch, data_file) == "fastest_90"


def test_config_benchmarked_name_says_it_is_now_called(monkeypatch, data_file, capsys):
    config = _config_seen_by_calculator(monkeypatch, data_file, "--config", "benchmarked_p80")
    assert config == "fastest_80"
    assert ("--config benchmarked_p80 is deprecated and is now called fastest_80"
            in capsys.readouterr().err)


def test_config_fast_says_it_loads_fastest_90(monkeypatch, data_file, capsys):
    seen = {}

    def spy(**kwargs):
        seen.update(kwargs)
        raise ValueError("stop before computing")

    monkeypatch.setattr(cli, "Calculator", spy)
    with pytest.raises(SystemExit, match="stop before computing"):
        cli.main(["compute", "--data", str(data_file), "--config", "fast"])
    assert seen["config"] == "fastest_90"
    assert "--config fast is deprecated and now loads fastest_90" in capsys.readouterr().err
