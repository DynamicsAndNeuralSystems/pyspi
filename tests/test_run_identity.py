"""A checkpoint must identify the run that produced it.

Checkpoints are bound to ``Calculator.run_digest`` via a ``run.json``
manifest, so a run of the same width but different data, preprocessing or
config cannot inherit another run's numbers.

Also covered: identifier collisions. Distinct parameterisations must render to
distinct identifiers, and a duplicate, or two identifiers equal ignoring
case, is rejected at insertion.
"""
import numpy as np
import pytest

from pyspi.calculator import Calculator, bundled_configs
from pyspi.data import Data

CONFIG = "fabfour"


def _data(seed, m=3, t=80, name=None):
    rng = np.random.default_rng(seed)
    return Data(data=rng.standard_normal((m, t)), dim_order="ps",
                zscore=False, name=name)


def _run(dataset, cp_dir, config=CONFIG, **kw):
    calc = Calculator(dataset=dataset, config=config, verbose=False)
    calc.compute(checkpoint_dir=cp_dir, progress=False, **kw)
    return calc


def _assert_foreign_directory_refused(dataset, cp_dir, config=CONFIG):
    """A checkpoint directory owned by another run must be refused, not reused.

    Deleting its contents to make room would be destructive, and if interrupted
    partway would relabel whatever survived as the new run.
    """
    with pytest.raises(ValueError, match="different run"):
        _run(dataset, cp_dir, config=config)


def _first_spi_values(calc):
    key = sorted(calc.spis)[0]
    return key, np.asarray(calc.table[key].to_numpy(dtype=float))


# --------------------------------------------------------------------------
# Checkpoint identity
# --------------------------------------------------------------------------

def test_checkpoint_rejects_a_different_dataset(tmp_path):
    """A different dataset of the same width must not reuse checkpoints."""
    _run(_data(seed=1), tmp_path)
    _assert_foreign_directory_refused(_data(seed=2), tmp_path)


def test_checkpoint_rejects_a_different_config(tmp_path):
    dataset = _data(seed=3)
    _run(dataset, tmp_path, config="fabfour")
    _assert_foreign_directory_refused(dataset, tmp_path, config="benchmarked_p90")


def test_checkpoint_rejects_permuted_processes(tmp_path):
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((3, 80))

    _run(Data(data=arr, dim_order="ps", zscore=False, procnames=["a", "b", "c"]),
         tmp_path)

    perm = [2, 0, 1]
    _assert_foreign_directory_refused(
        Data(data=arr[perm], dim_order="ps", zscore=False,
             procnames=["c", "a", "b"]),
        tmp_path,
    )


def test_failed_checkpoints_are_retried_by_default(tmp_path):
    """An SPI that failed previously must be recomputed, not resumed as NaN."""
    dataset = _data(seed=4)
    calc = Calculator(dataset=dataset, config=CONFIG, verbose=False)
    key = sorted(calc.spis)[0]

    # Simulate a prior run of *this* calculator in which `key` failed, manifest
    # included -- otherwise the directory reads as foreign and is refused.
    tmp_path.mkdir(parents=True, exist_ok=True)
    from pyspi import _parallel
    _parallel.write_manifest(tmp_path, calc.run_digest, calc.run_spec)
    np.save(tmp_path / f"{key}.npy", np.full((3, 3), np.nan))
    (tmp_path / f"{key}.error").write_text("RuntimeError: simulated prior failure")

    calc.compute(checkpoint_dir=tmp_path, progress=False)
    got = np.asarray(calc.table[key].to_numpy(dtype=float))

    assert np.isfinite(got[~np.eye(3, dtype=bool)]).any(), (
        f"'{key}' was resumed from a failed checkpoint instead of being retried."
    )


# --------------------------------------------------------------------------
# Identifier collisions
# --------------------------------------------------------------------------

def test_duplicate_identifiers_are_rejected_at_insertion():
    """Two SPIs with the same identifier must raise, not silently overwrite."""
    from pyspi.calculator import load_spis_from_yaml
    import tempfile, textwrap, os

    yaml_text = textwrap.dedent("""
        .statistics.basic:
          Covariance:
            labels: [undirected]
            configs:
              - estimator: EmpiricalCovariance
              - estimator: EmpiricalCovariance
        """)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(yaml_text)
        path = fh.name
    try:
        with pytest.raises(ValueError, match="[Dd]uplicate"):
            load_spis_from_yaml(path)
    finally:
        os.unlink(path)


CASE_PROBE_MODULE = '''
from pyspi.base import Undirected, Unsigned


class CaseProbe(Undirected, Unsigned):
    name = "Case probe"
    identifier = "probe"
    labels = ["undirected", "unsigned"]

    def __init__(self, tag="a"):
        self.identifier = f"probe_{tag}"
'''


def test_identifiers_equal_ignoring_case_are_rejected_at_insertion(tmp_path, monkeypatch):
    """Two identifiers that differ only in case would share checkpoint files
    on a case-insensitive file system, so a config must not produce them."""
    from pyspi.calculator import load_spis_from_yaml

    (tmp_path / "case_probe_spis.py").write_text(CASE_PROBE_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    path = tmp_path / "case.yaml"
    path.write_text(
        "case_probe_spis:\n"
        "  CaseProbe:\n"
        "    configs:\n"
        "      - tag: Ab\n"
        "      - tag: aB\n"
    )
    with pytest.raises(ValueError, match="differ only in letter case") as err:
        load_spis_from_yaml(path, quiet=True)
    assert "'probe_Ab'" in str(err.value) and "'probe_aB'" in str(err.value)
    assert "case-insensitive file system" in str(err.value)

    path.write_text(path.read_text().replace("aB", "cd"))
    assert set(load_spis_from_yaml(path, quiet=True)) == {"probe_Ab", "probe_cd"}


@pytest.mark.parametrize("config", sorted(bundled_configs()))
def test_bundled_identifiers_are_unique_ignoring_case(config):
    """Every bundled config can checkpoint on a case-insensitive file system."""
    from pyspi.calculator import load_spis_from_yaml, resolve_config

    identifiers = list(load_spis_from_yaml(resolve_config(config), quiet=True))
    folded = [k.casefold() for k in identifiers]
    clashes = sorted(k for k, f in zip(identifiers, folded) if folded.count(f) > 1)
    assert not clashes, f"{config}: identifiers equal ignoring case: {clashes}"


def test_identifier_does_not_collide_under_float_rounding():
    """Parameterisations that differ numerically must differ in identifier."""
    from pyspi.statistics.spectral import CoherenceMagnitude

    a = CoherenceMagnitude(fmin=0.123456, fmax=0.5)
    b = CoherenceMagnitude(fmin=0.123499, fmax=0.5)

    assert a.identifier != b.identifier, (
        f"Distinct fmin values collide after .3g rounding: {a.identifier!r}."
    )


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------

def test_npz_round_trips_without_pickle(tmp_path):
    """Saved tables must load with allow_pickle=False and match exactly."""
    from pyspi.calculator import load_table

    calc = Calculator(dataset=_data(seed=11), config=CONFIG, verbose=False)
    calc.compute(progress=False)
    out = calc.save(tmp_path / "t.npz")

    # The load path must not need pickle; assert it directly as well as via
    # load_table, so a future regression to dtype=object is caught here.
    with np.load(out, allow_pickle=False) as f:
        assert set(f.files) >= {"values", "spis", "processes", "schema"}
        assert f["spis"].dtype.kind == "U", "SPI names stored as pickled objects"
        assert f["processes"].dtype.kind == "U"

    reloaded = load_table(out)
    for key in calc.spis:
        np.testing.assert_allclose(
            reloaded[key].to_numpy(dtype=float),
            calc.table[key].to_numpy(dtype=float),
            equal_nan=True,
        )


def test_npz_records_its_provenance(tmp_path):
    from pyspi.calculator import load_table  # noqa: F401  (import parity)

    calc = Calculator(dataset=_data(seed=12), config=CONFIG, verbose=False)
    calc.compute(progress=False)
    out = calc.save(tmp_path / "t.npz")

    import json
    with np.load(out, allow_pickle=False) as f:
        spec = json.loads(str(f["run_spec"]))
        assert spec["config"] == CONFIG
        assert spec["n_processes"] == 3
        assert str(f["run_digest"]) == calc.run_digest


def test_malformed_npz_is_rejected(tmp_path):
    from pyspi.calculator import load_table

    bad = tmp_path / "bad.npz"
    np.savez_compressed(bad, values=np.zeros((2, 3, 3)),
                        spis=np.array(["a"], dtype="U"),
                        processes=np.array(["p0", "p1", "p2"], dtype="U"))
    with pytest.raises(ValueError, match="malformed"):
        load_table(bad)


def test_non_pyspi_npz_is_rejected(tmp_path):
    from pyspi.calculator import load_table

    bad = tmp_path / "other.npz"
    np.savez_compressed(bad, something_else=np.zeros(3))
    with pytest.raises(ValueError, match="not a pyspi results table"):
        load_table(bad)


def test_invalid_checkpoint_is_retried_not_kept(tmp_path):
    """A non-finite checkpoint must be recomputed, not resumed.

    Validation runs before the retry decision, so an inf-filled matrix is
    recomputed rather than marked failed and kept.
    """
    from pyspi import _parallel

    dataset = _data(seed=21)
    calc = Calculator(dataset=dataset, config=CONFIG, verbose=False)
    key = sorted(calc.spis)[0]

    tmp_path.mkdir(parents=True, exist_ok=True)
    _parallel.write_manifest(tmp_path, calc.run_digest, calc.run_spec)
    np.save(tmp_path / f"{key}.npy", np.full((3, 3), np.inf))

    calc.compute(checkpoint_dir=tmp_path, progress=False)
    got = np.asarray(calc.table[key].to_numpy(dtype=float))
    assert np.isfinite(got[~np.eye(3, dtype=bool)]).any(), (
        f"'{key}' kept an infinite checkpoint instead of recomputing it."
    )


def test_checkpoint_rejects_a_different_computation_version(tmp_path):
    """Checkpoints must not outlive the algorithm that produced them."""
    from pyspi import _parallel

    dataset = _data(seed=22)
    calc = Calculator(dataset=dataset, config=CONFIG, verbose=False)
    tmp_path.mkdir(parents=True, exist_ok=True)
    _parallel.write_manifest(tmp_path, calc.run_digest, calc.run_spec)

    manifest = tmp_path / _parallel.MANIFEST_NAME
    import json
    payload = json.loads(manifest.read_text())
    payload["computation"] = "0.0.0-ancient"
    manifest.write_text(json.dumps(payload))
    np.save(tmp_path / f"{sorted(calc.spis)[0]}.npy", np.zeros((3, 3)))

    with pytest.raises(ValueError, match="different run"):
        calc.compute(checkpoint_dir=tmp_path, progress=False)


def test_run_spec_records_versions(tmp_path):
    """A saved table states which computation, pyspi and dependencies made it.

    So results can be checked for mixed `COMPUTATION_VERSION`s from the
    saved files alone.
    """
    import json
    from pyspi import _parallel

    calc = Calculator(dataset=_data(seed=13), config=CONFIG, verbose=False)
    spec = calc.run_spec
    assert spec["computation_version"] == _parallel.COMPUTATION_VERSION
    assert spec["pyspi_version"]
    assert {"numpy", "scipy"} <= set(spec["dependency_versions"])
    assert spec["dependency_versions"]["numpy"] == np.__version__

    calc.compute(progress=False)
    out = calc.save(tmp_path / "t.npz")
    with np.load(out, allow_pickle=False) as f:
        saved = json.loads(str(f["run_spec"]))
    assert saved["computation_version"] == _parallel.COMPUTATION_VERSION
    assert saved["dependency_versions"] == spec["dependency_versions"]


def test_run_digest_ignores_package_versions(monkeypatch):
    """The digest identifies the computation, not the installed packages.

    `COMPUTATION_VERSION` is what keys the algorithm; it is hashed separately.
    A resume compares package versions against the manifest instead
    (`test_checkpoint_rejects_different_package_versions`).
    """
    from pyspi import calculator

    calc = Calculator(dataset=_data(seed=14), config=CONFIG, verbose=False)
    before = calc.run_digest
    monkeypatch.setattr(calculator, "_installed_versions",
                        lambda: ("0.0.0", {"numpy": "0.0"}))
    assert calc.run_spec["pyspi_version"] == "0.0.0"
    assert calc.run_digest == before


@pytest.mark.parametrize("field, old, named", [
    ("dependency_versions", {"scipy": "1.11.0"}, "scipy 1.11.0 -> "),
    ("pyspi_version", "3.0.0rc0", "pyspi 3.0.0rc0 -> "),
])
def test_checkpoint_rejects_different_package_versions(tmp_path, field, old, named):
    """A resume must not mix results computed under two dependency stacks.

    `run_digest` leaves package versions out, so the manifest's recorded
    versions are compared on resume. The refusal names what changed and leaves
    the checkpoint and its manifest as they were.
    """
    import json
    from pyspi import _parallel

    dataset = _data(seed=23)
    _run(dataset, tmp_path)
    manifest = tmp_path / _parallel.MANIFEST_NAME
    payload = json.loads(manifest.read_text())
    if field == "dependency_versions":
        payload["spec"][field].update(old)
    else:
        payload["spec"][field] = old
    manifest.write_text(json.dumps(payload))
    before = manifest.read_bytes()

    import re
    with pytest.raises(ValueError) as refused:
        _run(dataset, tmp_path)
    message = str(refused.value)
    assert "different run" not in message, "the same run, under other packages"
    assert re.search(rf"checkpoint -> installed now: .*{re.escape(named)}", message)
    assert f"install the versions recorded in {manifest}" in message
    assert manifest.read_bytes() == before, "the refused run rewrote the manifest"
