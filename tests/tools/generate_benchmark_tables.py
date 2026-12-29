"""Regenerate the baseline SPI tables used by ``tests/test_baseline_drift.py``.

For each frozen test fixture in ``tests/data/fixtures/`` this runs the full
Calculator once and stores the resulting MxM matrix per SPI in a compressed
``.npz`` file under ``tests/data/baselines/``. With ``--spis`` and ``--name``
it writes only the matching SPIs to ``<dataset>.<name>.npz``, the separate
archive for an added family that the drift test merges with the main one.

Why a single pass rather than repeated trials
---------------------------------------------
A mean over trials with varied seeds would be a baseline that *no* individual
run reproduces, which defeats the purpose of the drift test: we want an exact
oracle so genuine sub-percent changes in deterministic SPIs are visible. The
benchmark datasets are frozen fixtures and the overwhelming majority of SPIs
are deterministic given the data, so a single seeded pass is both honest and
strictly more useful. ``--seed`` (default 42) seeds the global RNG as the
test does, so any SPI that did read it would land in the same place.

Usage
-----
    python tests/tools/generate_benchmark_tables.py                # all three
    python tests/tools/generate_benchmark_tables.py -d cml_M5_T100
    python tests/tools/generate_benchmark_tables.py --out /tmp/baselines
    python tests/tools/generate_benchmark_tables.py --spis 'xi_*' --name xi
"""
import argparse
import fnmatch
import json
import os
import platform
import time
from importlib import metadata

import numpy as np

from pyspi.calculator import Calculator
from pyspi.data import Data

# Datasets that the drift suite tracks. These are test fixtures, not shipped
# data: they live under tests/data/fixtures/ and are built by
# tests/tools/generate_fixtures.py. Their names encode (M processes, T obs).
DATASETS = ("var1_M3_T100", "cml_M5_T100", "kuramoto_M7_T100")

# <repo>/tests/tools/this_file.py -> <repo>/tests/data/{baselines,fixtures}
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(os.path.dirname(_HERE), "data", "baselines")
FIXTURE_DIR = os.path.join(os.path.dirname(_HERE), "data", "fixtures")


def load_fixture(dataset_name):
    """Load a frozen test fixture; stored (observations, processes) -> 'sp'."""
    return Data(data=os.path.join(FIXTURE_DIR, f"{dataset_name}.npy"),
                dim_order="sp", name=dataset_name)

# Reserved npz keys for provenance; the loader ignores anything dunder-wrapped.
META_PREFIX = "__"

# SPIs that legitimately cannot be estimated on a given fixture, with the
# statistical reason. Everything else must produce a finite value, and a run
# with any other failure is not frozen. Imported by tests/test_baseline_drift.py
# so the test suite and the generator cannot drift apart on what is expected.
KNOWN_UNESTIMABLE = {}


# Event synchronisation needs at least two events in each series. At the 0.95
# quantile on var1_M3_T100 the exceedances fall in runs that collapse to fewer
# than two events per process, so every pair is undefined for both statistics.
for _stat in ("strength", "asym"):
    KNOWN_UNESTIMABLE.setdefault("var1_M3_T100", {})[f"es_{_stat}_q-0-95"] = (
        "fewer than two collapsed exceedance events per process at the 0.95 "
        "quantile with T=100")

# The PAC modulation index needs all 18 phase bins occupied; the 50 samples kept
# at T=100 leave a bin empty for every source of cml_M5_T100.
KNOWN_UNESTIMABLE.setdefault("cml_M5_T100", {})["pac_mi_excess_p-0-01-0-05_a-0-15-0-4"] = (
    "the 50 samples kept at T=100 leave a phase bin of the 0.01-0.05 band "
    "empty for every source")

# The seven noise-free Kuramoto oscillators are smooth enough that the selected
# 10-lag embeddings predict each target's next sample to about 1e-7 of its
# variance. The ridge then supplies 18-41% of every pair's residual variance,
# above the 10% limit, so every pair of the auto-embedded Gaussian transfer
# entropy is not appropriate.
KNOWN_UNESTIMABLE.setdefault("kuramoto_M7_T100", {})[
    "gc_gaussian_MAX-CORR-AIS_k-max-10_tau-max-2"] = (
    "the ridge supplies more than a tenth of the residual variance of every "
    "pair: the noise-free oscillators are linearly predictable from their "
    "10-lag pasts")

# Windows of 50 samples need a series of at least 2 * 50 + 1 = 101 samples, one
# more than every fixture has. The fmi SPIs with windows of 25 samples do have
# baselines, and test_feature_mutual_info.py checks the values of ffmi.
for _dataset in DATASETS:
    for _spi in ("fmi_acf1", "fmi_sd", "ffmi_acf1", "ffmi_sd"):
        KNOWN_UNESTIMABLE.setdefault(_dataset, {})[f"{_spi}_w-50_gaussian"] = (
            "windows of 50 samples need at least 101 samples, and T=100")


def build_tables(dataset_name, config="full", seed=42):
    """Compute every SPI on ``dataset_name`` and return ``{spi_key: MxM array}``."""
    np.random.seed(seed)
    calc = Calculator(dataset=load_fixture(dataset_name), config=config)
    calc.compute()
    expected = KNOWN_UNESTIMABLE.get(dataset_name, {})
    without_values = {**calc.errors, **calc.not_appropriate}
    unexpected = {k: v for k, v in without_values.items() if k not in expected}
    if unexpected:
        # Refusing rather than freezing. A baseline written from a run with
        # failed SPIs records the failure as the expected answer, and the drift
        # suite then agrees with it forever.
        raise RuntimeError(
            f"[{dataset_name}] {len(unexpected)} SPI(s) raised; refusing to "
            f"freeze a baseline over them:\n  "
            + "\n  ".join(f"{k}: {v}" for k, v in sorted(unexpected.items()))
        )
    tables = {spi: calc.table[spi].to_numpy() for spi in calc.spis}
    off_diagonal = ~np.eye(calc.dataset.n_processes, dtype=bool)
    empty = sorted(k for k, v in tables.items()
                   if k not in expected
                   and not np.isfinite(np.asarray(v, dtype=float)[off_diagonal]).any())
    if empty:
        raise RuntimeError(
            f"[{dataset_name}] {len(empty)} SPI(s) produced no finite value; "
            f"an empty column cannot serve as an oracle:\n  " + "\n  ".join(empty)
        )
    return tables


PROVENANCE_PACKAGES = ("numpy", "scipy", "scikit-learn", "statsmodels", "pyEDM",
                       "spectral-connectivity")


def provenance():
    """Environment the baselines were frozen in, as a JSON-serialisable dict.

    Stored in each archive so a drift failure can be attributed to a dependency
    or platform change rather than to the code.
    """
    from pyspi import _parallel

    versions = {}
    for pkg in PROVENANCE_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": versions,
        "computation_version": _parallel.COMPUTATION_VERSION,
    }


def write_npz(tables, path, dataset_name, config, seed):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = dict(tables)
    payload[META_PREFIX + "dataset" + META_PREFIX] = np.array(dataset_name)
    payload[META_PREFIX + "config" + META_PREFIX] = np.array(config)
    payload[META_PREFIX + "seed" + META_PREFIX] = np.array(seed)
    payload[META_PREFIX + "provenance" + META_PREFIX] = np.array(
        json.dumps(provenance(), sort_keys=True))
    np.savez_compressed(path, **payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-d", "--dataset", choices=DATASETS + ("all",), default="all",
        help="Bundled dataset to regenerate (default: all).",
    )
    parser.add_argument(
        "-o", "--out", default=DEFAULT_OUT,
        help=f"Output directory (default: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "-c", "--config", default="full",
        help="Calculator config name or path (default: full).",
    )
    parser.add_argument(
        "-s", "--seed", type=int, default=42,
        help="Global numpy seed set once before compute (default: 42).",
    )
    parser.add_argument(
        "--spis", default=None,
        help="Comma-separated glob patterns; keep only matching SPIs.",
    )
    parser.add_argument(
        "--name", default=None,
        help="Write <dataset>.<name>.npz instead of <dataset>.npz (needs --spis).",
    )
    args = parser.parse_args()
    if bool(args.spis) != bool(args.name):
        parser.error("--spis and --name go together")
    patterns = args.spis.split(",") if args.spis else None

    names = DATASETS if args.dataset == "all" else (args.dataset,)
    for name in names:
        t0 = time.time()
        tables = build_tables(name, config=args.config, seed=args.seed)
        if patterns:
            tables = {k: v for k, v in tables.items()
                      if any(fnmatch.fnmatchcase(k, p) for p in patterns)}
            if not tables:
                raise SystemExit(f"[{name}] no SPI matches {args.spis}")
        stem = f"{name}.{args.name}" if args.name else name
        path = os.path.join(args.out, f"{stem}.npz")
        write_npz(tables, path, name, args.config, args.seed)
        size_kb = os.path.getsize(path) / 1024
        print(f"[{name}] {len(tables)} SPIs -> {path} "
              f"({size_kb:.0f} KB, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
