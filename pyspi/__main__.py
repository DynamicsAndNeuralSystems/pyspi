"""Thin CLI for pyspi: compute all SPIs on a saved dataset.

    python -m pyspi compute \
        --data ts.npy \
        --config fastest_90 \
        --output table.npz \
        --n-jobs 4 \
        --checkpoint-dir results/

The data file holds one row per process; pass ``--dim-order sp`` for one
column per process. If ``--config`` is omitted, the bundled ``fastest_90``
config is used (pass ``--config full`` for every SPI). If ``--output`` is omitted, the result table is written next to the
data file as ``<data-stem>.spi.npz``. The format follows the extension:
``.npz`` (round-trips via ``pyspi.load_table``) or ``.csv`` (human-readable,
one-way).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import _parallel
from ._compat import DEFAULT_CONFIG, RENAMED_CONFIGS
from .calculator import Calculator, bundled_configs

_OUTPUT_SUFFIXES = (".npz", ".csv")


def _load_array(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix == ".csv":
        return np.genfromtxt(path, delimiter=",")
    if path.suffix == ".txt":
        return np.genfromtxt(path)
    raise ValueError(f"Unsupported data extension: {path.suffix} (use .npy, .csv, or .txt)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="pyspi", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    cp = sub.add_parser("compute", help="Compute SPIs on a saved dataset.")
    cp.add_argument("--data", type=Path, required=True,
                    help="Path to time series array (.npy/.csv/.txt). Shape (processes, "
                         "observations), or (observations, processes) with --dim-order sp.")
    cp.add_argument("--dim-order", choices=["ps", "sp"], default=None,
                    help="Layout of the data: ps = one row per process, sp = one "
                         "column per process. If omitted, ps is read and a warning "
                         "is given when that makes more processes than observations.")
    cp.add_argument("--config", default=DEFAULT_CONFIG,
                    help="Bundled config name or path to your own YAML (default: "
                         f"{DEFAULT_CONFIG}; full for every SPI). "
                         "Bundled: " + ", ".join(bundled_configs()) + ".")
    cp.add_argument("--output", type=Path, default=None,
                    help="Where to write results; format follows the extension "
                         "(.npz, .csv). Default: <data>.spi.npz.")
    cp.add_argument("--n-jobs", type=int, default=None,
                    help="Worker process count. 1 = serial, -1 = all available cores. "
                         "Default: the PYSPI_N_JOBS environment variable, else 1.")
    cp.add_argument("--checkpoint-dir", type=Path, default=None,
                    help="Directory for per-SPI .npy checkpoints. Enables resume.")
    cp.add_argument("--no-resume", action="store_true",
                    help="Ignore existing checkpoints; recompute every SPI.")
    cp.add_argument("--mp-context", choices=["spawn", "fork", "forkserver"], default=None,
                    help="Multiprocessing start method. Default: fork on Linux "
                         "(measured ~2x faster end to end), spawn elsewhere "
                         "-- fork is unsafe on macOS and absent on Windows.")
    cp.add_argument("--no-zscore", action="store_true",
                    help="Skip z-scoring each time series before computing.")
    cp.add_argument("--quiet", action="store_true",
                    help="Suppress INFO logging and the progress bar; show "
                         "warnings/errors only.")
    cp.add_argument("--allow-partial", action="store_true",
                    help="Exit 0 even if some SPIs failed. The default is to "
                         "exit 1 whenever calc.errors is non-empty: a results "
                         "table with failed columns is one an automated "
                         "pipeline must not ingest silently, and a NaN column "
                         "is indistinguishable from a legitimately undefined "
                         "statistic once the process has exited. The failed "
                         "identifiers are printed on stderr and stored in the "
                         "NPZ either way. An SPI that is not appropriate for "
                         "the dataset (calc.not_appropriate) has not failed: "
                         "it is reported on stderr and does not change the "
                         "exit code. A run in which *nothing* succeeded "
                         "exits 1 regardless of this flag.")

    args = parser.parse_args(argv)

    # Fail on bad arguments before any computation, not after it.
    out = args.output or args.data.with_suffix(".spi.npz")
    if out.suffix not in _OUTPUT_SUFFIXES:
        parser.error(f"unsupported output suffix {out.suffix!r}; use .npz or .csv.")
    if not out.parent.is_dir():
        parser.error(f"output directory {str(out.parent)!r} does not exist.")
    try:
        _parallel.resolve_n_jobs(args.n_jobs)
    except (TypeError, ValueError) as err:
        parser.error(str(err))

    arr = _load_array(args.data)
    if arr.ndim != 2:
        raise SystemExit(f"Data must be 2D (processes x observations, or observations x "
                         f"processes with --dim-order sp); got shape {arr.shape}")

    if args.config in RENAMED_CONFIGS:
        # Python hides a DeprecationWarning from the `pyspi` console script.
        new = RENAMED_CONFIGS[args.config]
        what = "now loads" if args.config == "fast" else "is now called"
        print(f"warning: --config {args.config} is deprecated and {what} {new}; "
              "it will be removed in pyspi 4.0", file=sys.stderr)
        args.config = new

    try:
        calc = Calculator(
            dataset=arr,
            config=args.config,
            dim_order=args.dim_order,
            zscore=not args.no_zscore,
            verbose=not args.quiet,
        )
    except ValueError as err:
        # Invalid data or config: print the reason and exit 1, without a traceback.
        raise SystemExit(f"error: {err}") from err
    calc.compute(
        n_jobs=args.n_jobs,
        checkpoint_dir=args.checkpoint_dir,
        resume=not args.no_resume,
        mp_context=args.mp_context,
        progress=not args.quiet,
    )

    calc.save(out)
    print(f"Wrote results table -> {out}")

    # Report failures on the way out, unconditionally: `--quiet` suppresses the
    # computation summary, so this is the only failure report it leaves.
    n_failed = len(calc.errors)
    if n_failed:
        print(f"{n_failed} of {calc.n_spis} SPI(s) failed: "
              f"{', '.join(sorted(calc.errors))}", file=sys.stderr)
    # Not a failure, but the user should know which columns are NaN; the
    # reasons are in the output file (`load_results(...).not_appropriate`).
    if calc.not_appropriate:
        print(f"{len(calc.not_appropriate)} of {calc.n_spis} SPI(s) are not "
              f"appropriate for this dataset (NaN, not failed): "
              f"{', '.join(sorted(calc.not_appropriate))}", file=sys.stderr)

    values = np.stack([calc.table[k].to_numpy(dtype=float) for k in calc.spis])
    off_diagonal = ~np.eye(calc.dataset.n_processes, dtype=bool)
    n_empty = int(sum(not np.isfinite(v[off_diagonal]).any() for v in values))
    if n_empty:
        print(f"{n_empty} of {calc.n_spis} SPI(s) produced no finite value.",
              file=sys.stderr)

    if n_empty == calc.n_spis:
        print("Every SPI is empty; the results table carries no information.",
              file=sys.stderr)
        return 1
    if n_failed and not args.allow_partial:
        print("Exiting 1 because SPIs failed; pass --allow-partial to accept "
              "a partial table.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
