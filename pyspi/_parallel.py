"""Parallel SPI execution backend for Calculator.compute().

Design:
- Dataset bytes are placed in a single multiprocessing.shared_memory block.
  Workers attach read-only; no per-worker pickling of the array.
- SPIs are bucketed by their ``_cache_namespace`` class attribute. Each bucket
  becomes one task assigned to a single worker, so a cache populated lazily on
  the Data object (e.g. data.spectral_bv, data.covariance) is reused across
  every variant in that bucket. SPIs without a tag run as single-SPI tasks.
- Per-SPI failures yield a NaN matrix; the rest of the run continues. Every
  result carries a ``uint8`` quality matrix (``pyspi.quality.Quality``) saying
  what each cell is: good, error, NaN, +/-Inf or complex.
- If ``checkpoint_dir`` is set, each finished SPI is atomically written to
  ``<dir>/<identifier>.npy``, with its quality codes in
  ``<identifier>.quality``, its pair failures (if any) in
  ``<identifier>.pairs.json`` and, if it failed or is not appropriate for
  the data, its message in ``<identifier>.error``. A subsequent run with ``resume=True`` will load these
  and skip the SPIs.
- Progress is per-SPI, not per-bucket: workers post a lightweight event to a
  shared queue after each SPI so the tqdm bar advances one tick per SPI and
  a stuck SPI is visible (the bar stalls). Results themselves still travel
  back via the futures, which also surfaces a hard worker crash.
"""

from __future__ import annotations

import multiprocessing as mp
import multiprocessing.shared_memory as shm
import concurrent.futures as cf
from concurrent.futures.process import BrokenProcessPool
import os
import queue as _queue
import sys
import time
import warnings
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np

from ._logging import get_logger
from .quality import Quality, quality_from_values

logger = get_logger("pyspi.parallel")


def default_mp_context() -> str:
    """
    Best start method for the current platform.

    fork on Linux: workers inherit the parent's already-imported modules and
    instantiated SPIs via copy-on-write, so worker startup is near-instant.

    spawn elsewhere: fork is unsafe on macOS (Accelerate/CoreFoundation after
    init) and absent on Windows; spawn re-imports per worker but is correct.
    """
    return "fork" if sys.platform.startswith("linux") else "spawn"


def _worker_start_error(mp_context) -> RuntimeError:
    """The error for worker processes that could not start under ``mp_context``."""
    return RuntimeError(
        f"pyspi could not start the worker processes of "
        f"Calculator.compute(n_jobs > 1) with the {mp_context!r} start method. "
        f"Each worker re-imports the program's main module, so a script must "
        f"call compute inside an `if __name__ == \"__main__\":` block, and a "
        f"program read from standard input (`python -`) cannot be re-imported "
        f"at all. Add the guard and run the script from a file, or use n_jobs=1."
    )


def refuse_start_while_bootstrapping(mp_context) -> None:
    """
    Raise if this process is still importing its parent's main module.

    A script without the ``__main__`` guard, re-imported by a spawned worker,
    reaches ``compute`` again here; raising pyspi's message is clearer than
    multiprocessing's own bootstrapping error.
    """
    if getattr(mp.current_process(), "_inheriting", False):
        raise _worker_start_error(mp_context)


# Worker-local state populated by _worker_init. Module globals are safe here
# because each worker process has its own independent copy.
_WORKER_STATE: dict = {}


def _attach_data(shm_name, shape, dtype_str, procnames, name, zscore=False):
    """
    Build a Data object that views an existing shared-memory block.

    The shared array is the parent's already-normalised/detrended ``_dataset._data``,
    so we bypass Data.__init__ to avoid re-applying those transforms.
    ``zscore`` is the parent dataset's flag, carried over.
    """
    from pyspi.data import Data

    shared = shm.SharedMemory(name=shm_name)
    arr = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=shared.buf)
    data = Data._from_prepared_array(arr, procnames=procnames, name=name,
                                     zscore=zscore)
    return data, shared


_BLAS_ENV_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
)


def _pin_blas_env() -> None:
    """
    Force BLAS/threading env vars to 1 in the parent, before workers spawn.

    threadpool_limits (see _pin_worker_thread_pools) pins OpenBLAS/MKL/OpenMP
    at runtime; these env vars additionally cover numba and — for spawn
    workers, which import numpy before _worker_init runs — make BLAS start
    single-threaded from process start. Caveat: macOS Accelerate only partly
    honours these (its vDSP/FFT path threads independently of any documented
    env var), so on macOS n_jobs>1 can still oversubscribe FFT-heavy SPIs;
    Linux (OpenBLAS/MKL) is fully covered.
    """
    for var in _BLAS_ENV_VARS:
        os.environ[var] = "1"


def available_cores() -> int:
    """
    Cores this process may actually use.

    ``sched_getaffinity`` honours cgroup/cpuset pinning, so under PBS or Slurm
    this returns the cores the scheduler actually granted -- not the machine's
    physical core count. That distinction is the whole point of the check in
    :func:`guard_oversubscription`.
    """
    process_cpu_count = getattr(os, "process_cpu_count", None)  # Python 3.13+
    if process_cpu_count is not None:
        return process_cpu_count() or 1
    try:
        return len(os.sched_getaffinity(0))  # Linux
    except AttributeError:
        return os.cpu_count() or 1


def resolve_n_jobs(n_jobs) -> int:
    """
    Turn a user ``n_jobs`` into a worker count >= 1, joblib-style.

    Positive values pass through; ``-1`` means every core this process may use
    (see :func:`available_cores`), ``-2`` all but one, and so on, floored at 1.
    ``0`` and non-integers raise: a silent serial fallback would hide typos.
    ``None`` reads ``PYSPI_N_JOBS`` (default 1).
    """
    if n_jobs is None:
        raw = os.environ.get("PYSPI_N_JOBS", "1")
        try:
            n_jobs = int(raw)
        except ValueError:
            raise ValueError(
                f"PYSPI_N_JOBS must be an integer, got {raw!r}."
            ) from None
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)):
        raise TypeError(f"n_jobs must be an integer, got {n_jobs!r} "
                        f"({type(n_jobs).__name__}).")
    if n_jobs == 0:
        raise ValueError("n_jobs must not be 0 (use 1 for serial, -1 for all cores).")
    if n_jobs < 0:
        return max(1, available_cores() + 1 + int(n_jobs))
    return int(n_jobs)


def _requested_threads() -> int:
    """Largest thread count any BLAS/OpenMP backend has been told to use."""
    counts = [1]
    for var in _BLAS_ENV_VARS:
        try:
            counts.append(int(os.environ.get(var, "1") or 1))
        except ValueError:
            pass
    return max(counts)


def guard_oversubscription(n_jobs: int) -> None:
    """
    Warn -- or intervene -- when threads x processes exceeds the cores we hold.

    The dangerous case is dataset-level parallelism on a cluster: many
    single-core pyspi processes, each inheriting a site-wide
    ``OMP_NUM_THREADS=8``, so a 48-core node runs 384 threads and thrashes.
    pyspi never sets the variable itself, so an inherited value survives by
    design -- a user who sets it deliberately should keep it.

    When the scheduler granted exactly one core, more than one thread is never
    right, so that case is pinned outright. Anything else only warns, since
    pyspi cannot see how many sibling processes the scheduler started.
    """
    threads = _requested_threads()
    cores = available_cores()
    requested = n_jobs * threads

    # pyEDM (ConvergentCrossMapping) uses processes, not threads; its pools
    # are switched off in statistics/causal.py.

    if requested <= cores:
        return

    if cores == 1 and threads > 1:
        _pin_blas_env()
        try:
            from threadpoolctl import threadpool_limits
            global _THREADPOOL_LIMITER
            _THREADPOOL_LIMITER = threadpool_limits(limits=1)
        except ImportError:
            pass
        logger.warning(
            "Only 1 core is available to this process but the BLAS thread count "
            "is %d; pinned it to 1. This is the usual symptom of a scheduler "
            "array job inheriting a site-wide OMP_NUM_THREADS -- set "
            "OMP_NUM_THREADS=1 in your job script to silence this.",
            threads,
        )
        return

    logger.warning(
        "Oversubscription: n_jobs=%d x %d BLAS thread(s) = %d workers for %d "
        "available core(s). If you are running one dataset per process, set "
        "OMP_NUM_THREADS=1; if you meant to parallelise within this dataset, "
        "lower n_jobs.",
        n_jobs, threads, requested, cores,
    )


_THREADPOOL_LIMITER = None  # module-global so the limiter is never GC'd


def _pin_worker_thread_pools():
    """
    Pin every nested thread/process pool to 1 so process workers don't oversubscribe.

    n_jobs workers each running a library that itself spawns cpu_count() threads
    = quadratic blow-up. The pools pinned: BLAS + OpenMP (numpy/scipy/sklearn),
    through threadpool_limits on all user APIs.

    pyEDM (drives ConvergentCrossMapping) is process-based, not thread-based, so
    it can't be pinned here — it is instead switched off unconditionally at the
    call site in statistics/causal.py, for correctness rather than scheduling.
    """
    global _THREADPOOL_LIMITER
    try:
        from threadpoolctl import threadpool_limits
        _THREADPOOL_LIMITER = threadpool_limits(limits=1)  # blas + openmp
    except ImportError:
        pass


def _worker_init(shm_name, shape, dtype_str, procnames, ds_name, configfile, progress_q,
                 config_bytes=None, zscore=False):
    """
    ProcessPoolExecutor initializer. Runs once per worker.

    Re-instantiates SPIs from the configfile (some SPI classes use closures in
    ``__init__`` that aren't picklable, so we can't ship instances across the
    process boundary).
    """
    data, shared = _attach_data(shm_name, shape, dtype_str, procnames, ds_name,
                                zscore=zscore)

    from pyspi.calculator import load_spis_from_yaml
    # Load from the parent's snapshot, not the path: the file on disk may have
    # changed since the parent instantiated its SPIs, which would bind results
    # to parameters that did not produce them.
    if config_bytes is not None:
        import tempfile, os as _os
        fd, tmp = tempfile.mkstemp(suffix=".yaml")
        try:
            with _os.fdopen(fd, "wb") as fh:
                fh.write(config_bytes)
            spis = load_spis_from_yaml(tmp)
        finally:
            _os.unlink(tmp)
    else:
        spis = load_spis_from_yaml(configfile)

    # Pin nested thread pools AFTER the SPI modules import: a library that
    # sizes its pool at import time has to be pinned once it exists.
    _pin_worker_thread_pools()

    _WORKER_STATE["data"] = data
    _WORKER_STATE["shm"] = shared
    _WORKER_STATE["spis"] = spis
    _WORKER_STATE["progress_q"] = progress_q


def _run_task(spi_keys, checkpoint_dir):
    """
    Compute a bucket of SPIs sequentially in this worker.

    Posts ``(key, None)`` to the progress queue before each SPI and
    ``(key, has_message)`` after it, and returns the list of
    ``(key, SPIResult)`` pairs. The start events tell `run_parallel` which
    SPIs were running when a worker died.
    """
    data = _WORKER_STATE["data"]
    spis = _WORKER_STATE["spis"]
    progress_q = _WORKER_STATE["progress_q"]
    M = data.n_processes
    out = []
    for key in spi_keys:
        if progress_q is not None:
            progress_q.put((key, None))
        res = execute_spi(spis[key], data, key, M)
        write_checkpoint(checkpoint_dir, key, res.values, res.err,
                         res.quality, res.pair_errors)
        # Warnings travel back to the parent rather than being emitted (and
        # lost) here in the worker process.
        out.append((key, res))
        if progress_q is not None:
            progress_q.put((key, res.err is not None))
    return out


class SPIResult(NamedTuple):
    """
    One SPI's result, as both execution paths and resume produce it.

    ``values`` is the ``(M, M)`` float64 matrix with NaN in every cell whose
    ``quality`` code is not ``Quality.GOOD``. ``err`` is the SPI-level error
    (``None`` on success). ``pair_errors`` lists ``(i, j, message)`` for the
    cells whose pair raised inside ``fill_pairwise``: labelled
    ``Quality.ERROR``, or ``Quality.NAN`` for a message starting
    ``"NotAppropriate: "``. ``warns`` are formatted warning strings, returned rather
    than emitted so the parallel path can re-emit them in the parent.
    """
    values: np.ndarray
    quality: np.ndarray
    err: Optional[str]
    pair_errors: list
    warns: list
    elapsed: float


# The prefix of the message of an SPI or pair that is not appropriate for the
# data (it raised `pyspi.base.NotAppropriate`, or returned no value): none of
# its cells is ERROR, and the message is the reason.
NOT_APPROPRIATE = "NotAppropriate: "
# An SPI that raised nothing and has no finite off-diagonal value. Returning
# NaN is an SPI's way of saying the data cannot support the estimate, so
# without a failed pair it is not appropriate, with this as its reason; with
# one, something went wrong and it is an error. Either way the cells keep the
# quality codes of what was returned (NaN, Inf, ...).
RETURNED_NO_VALUE = (f"{NOT_APPROPRIATE}the SPI returned no finite value and "
                     f"gave no reason")
NO_FINITE_VALUES = "ValueError: SPI returned no finite off-diagonal values"
# SPI-level error messages that describe the *values* rather than a
# computation that raised; any other error means the computation failed, so
# its cells are labelled ERROR.
_VALUE_ERRORS = (NO_FINITE_VALUES,)

# Worker pools that may break in one run before recovery stops.
_MAX_BROKEN_POOLS = 3


def describes_values(msg) -> bool:
    """Whether an SPI-level message describes undefined values, not a failure."""
    return msg in _VALUE_ERRORS or str(msg).startswith(NOT_APPROPRIATE)


def failed_quality(M: int) -> np.ndarray:
    """Quality codes of an SPI whose computation failed: ERROR off the diagonal."""
    q = np.full((M, M), Quality.ERROR, dtype=np.uint8)
    np.fill_diagonal(q, Quality.NAN)
    return q


def derive_quality(values, err) -> np.ndarray:
    """
    Quality codes for a stored result saved without them (a file or checkpoint).

    Codes follow the stored values (NaN, +/-Inf, finite), and the diagonal is
    NaN. If the SPI carries an error other than one that describes its
    values (``_VALUE_ERRORS`` or a ``NotAppropriate`` reason), its
    computation failed, and every off-diagonal cell that is not a finite
    value is ERROR. Results without codes recorded an Inf anywhere as a
    failure of the whole SPI, so for them this is exact.
    Which NaN cells were failed pairs inside ``fill_pairwise`` cannot be
    recovered: those read as NaN.
    """
    values = np.asarray(values)
    _, q = quality_from_values(values)
    if q.ndim == 2 and q.shape[0] == q.shape[1]:
        np.fill_diagonal(q, Quality.NAN)
        if err is not None and not describes_values(err):
            off = ~np.eye(q.shape[0], dtype=bool)
            q[off & (q != Quality.GOOD)] = Quality.ERROR
    return q


def execute_spi(spi, data, key, M) -> SPIResult:
    """
    Compute one SPI, label every cell with a quality code, and capture failures.

    The single execution primitive shared by the serial and parallel paths, so
    both agree on what counts as a failure and on which warnings are captured.

    Each cell's code (``pyspi.quality.Quality``) is set as follows:

    - The SPI raised, or returned the wrong shape: every off-diagonal cell is
      ERROR, and ``err`` holds the message. If it raised
      ``pyspi.base.NotAppropriate`` (the input cannot support the estimate),
      every cell is NAN instead, and ``err`` is ``"NotAppropriate: <reason>"``.
    - Otherwise the raw output is classified *before* it is cast to float, so a
      cell is GOOD, NAN, INF, NEG_INF or COMPLEX (a non-zero imaginary part).
      Only GOOD cells keep their value; the others are stored as NaN. An Inf
      does not fail the whole SPI: the finite cells are kept and a warning
      names the count.
    - A cell whose pair raised inside ``fill_pairwise``, and which the SPI left
      NaN, is ERROR, with its message in ``pair_errors``; if the pair raised
      ``NotAppropriate`` it stays NAN, and its reason, starting
      ``"NotAppropriate: "``, is in ``pair_errors`` all the same.
    - The diagonal is NAN: a self-pair is not appropriate by construction.

    If no off-diagonal cell is GOOD, the cells keep their codes (NAN, INF,
    ...) and ``err`` is set: to ``NO_FINITE_VALUES`` if a pair failed, and
    otherwise to ``RETURNED_NO_VALUE``, which records the SPI as not
    appropriate.
    """
    from .base import NotAppropriate, collect_pair_failures

    t0 = time.perf_counter()
    err = None
    warns: list[str] = []
    pair_errors: list = []
    try:
        with warnings.catch_warnings(record=True) as caught, \
                collect_pair_failures() as failures:
            warnings.simplefilter("always")
            raw = spi.multivariate(data)
        warns = [f"{w.category.__name__}: {w.message}" for w in caught]

        raw = np.asarray(raw)
        if raw.shape != (M, M):
            raise ValueError(f"SPI returned shape {raw.shape}, expected ({M},{M})")
        S, Q = quality_from_values(raw)

        # Only cells the SPI left NaN: an SPI may post-process its matrix and
        # overwrite a failed cell with a value.
        cells = {}
        for i, j, msg in failures:
            if i != j and 0 <= i < M and 0 <= j < M and Q[i, j] == Quality.NAN:
                cells[(i, j)] = msg
        for (i, j), msg in sorted(cells.items()):
            if not msg.startswith(NOT_APPROPRIATE):
                Q[i, j] = Quality.ERROR
            pair_errors.append((i, j, msg))

        np.fill_diagonal(S, np.nan)
        np.fill_diagonal(Q, Quality.NAN)

        off = ~np.eye(M, dtype=bool)
        if off.any():
            if not (Q[off] == Quality.GOOD).any():
                err = (NO_FINITE_VALUES if (Q[off] == Quality.ERROR).any()
                       else RETURNED_NO_VALUE)
            else:
                special = {label: int(np.count_nonzero(Q[off] == code))
                           for label, code in (("Inf", Quality.INF),
                                               ("-Inf", Quality.NEG_INF),
                                               ("complex", Quality.COMPLEX))}
                special = {k: n for k, n in special.items() if n}
                if special:
                    counts = ", ".join(f"{n} {k}" for k, n in special.items())
                    warns.append(f"UserWarning: {counts} value(s) stored as NaN; "
                                 f"see Calculator.quality")
    except NotAppropriate as e:
        S = np.full((M, M), np.nan)
        Q = np.full((M, M), Quality.NAN, dtype=np.uint8)
        pair_errors = []
        err = f"{NOT_APPROPRIATE}{e}"
    except Exception as e:
        S = np.full((M, M), np.nan)
        Q = failed_quality(M)
        pair_errors = []
        err = f"{type(e).__name__}: {e}"

    return SPIResult(S, Q, err, pair_errors, warns, time.perf_counter() - t0)


def write_checkpoint(checkpoint_dir, key, S, err, quality=None, pair_errors=None):
    """
    Persist one SPI result plus its sidecars.

    ``<key>.npy`` is the commit point: a key counts as done only once it
    exists. So any previous ``<key>.npy`` is removed first, the sidecars (error,
    quality codes, pair failures) are then written or removed, and the values
    file is replaced last. An interruption at any step leaves no values file,
    and the key is recomputed rather than resumed with one run's values and
    another run's sidecars. Each file is replaced atomically.
    """
    if checkpoint_dir is None:
        return
    d = Path(checkpoint_dir)
    (d / f"{key}.npy").unlink(missing_ok=True)
    err_path = d / f"{key}.error"
    if err is not None:
        err_path.write_text(err, encoding="utf-8")
    elif err_path.exists():
        err_path.unlink()
    pairs_path = d / f"{key}.pairs.json"
    if pair_errors:
        tmp = pairs_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps([list(p) for p in pair_errors]), encoding="utf-8")
        os.replace(tmp, pairs_path)
    elif pairs_path.exists():
        pairs_path.unlink()
    q_path = d / f"{key}.quality"
    if quality is not None:
        _atomic_npy_write(q_path, np.asarray(quality, dtype=np.uint8))
    elif q_path.exists():
        q_path.unlink()
    _atomic_npy_write(d / f"{key}.npy", S)


def _atomic_npy_write(path: Path, arr: np.ndarray) -> None:
    """
    Atomic write: numpy.save then os.replace. POSIX rename is atomic.

    Note: ``np.save(path, arr)`` auto-appends ``.npy`` if absent — that
    rewrites our ``.npy.tmp`` to ``.npy.tmp.npy`` and breaks the rename.
    Passing a file handle bypasses that behaviour.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def cache_bucket(spi):
    """
    ``(namespace, *_cache_subkey)`` -- the key that actually shares a cache.

    The one definition of "these SPIs share work", used by the scheduler here
    and by ``calculator.warn_partial_cache_buckets``. ``None`` for an SPI that
    caches nothing.

    The namespace alone is too coarse: ``_cache_subkey`` splits it into
    independent caches. ``Barycenter`` caches per mode, so ``bary_dtw`` and
    ``bary_softdtw`` share nothing, and the multitaper spectral SPIs cache per
    class and sampling frequency.
    """
    ns = getattr(type(spi), "_cache_namespace", None)
    if ns is None:
        return None
    return (ns, *tuple(getattr(spi, "_cache_subkey", ())))


# Relative cost per SPI of each cache namespace, with the cache shared, for a
# moderate dataset. Used only to decide which task starts first, so a stale
# entry costs some run time and cannot change a value. Unlisted is cheap.
_NAMESPACE_COST = {"ccm": 292.7, "barycenter": 11.1, "spectral_bv": 0.2,
                   "spectral_mv": 0.3, "coint": 0.3, "covariance": 0.3}


def build_tasks(spi_keys, spis) -> list[list[str]]:
    """
    Bucket SPI keys by the cache they actually share.

    SPIs in one bucket form a multi-SPI task, so the cached intermediate is
    built once on the worker's Data and reused; SPIs that cache nothing become
    single-SPI tasks.

    Bucketing on ``cache_bucket`` rather than ``_cache_namespace`` matters
    because the longest task bounds the run time: the namespace alone would
    put every ``spectral_mv`` SPI, across many independent caches, in one task.

    Tasks are ordered by estimated cost (members times the namespace's cost
    per SPI) rather than member count, so a small ``ccm`` bucket starts before
    a large ``covariance`` one. The order affects scheduling only, never a
    value.
    """
    cacheless: list[list[str]] = []
    grouped: dict[tuple, list[str]] = defaultdict(list)
    for key in spi_keys:
        bucket = cache_bucket(spis[key])
        if bucket is None:
            cacheless.append([key])
        else:
            grouped[bucket].append(key)

    def cost(item):
        bucket, keys = item
        return len(keys) * _NAMESPACE_COST.get(bucket[0], 0.1)

    grouped_tasks = [keys for _, keys in
                     sorted(grouped.items(), key=cost, reverse=True)]
    return grouped_tasks + cacheless


MANIFEST_NAME = "run.json"
SCHEMA_VERSION = 1
# Changed whenever a change alters computed values, so a checkpoint cannot
# outlive the algorithm that produced it and `Calculator.run_digest` separates
# results that differ only by implementation. It is the release number at a
# release, and `<release>.r<revision>` for each later change that alters
# values, each logged here in one line; only equality is ever tested.
# 3.0.1.r1: sgc_nonparametric_* factorised on a grid of at least 8 T frequencies
#   (also covers #247's refusals in the Gaussian conditional entropies).
# 3.0.1.r2: Wilson's iteration for a pair solves its 2 x 2 steps in closed form
#   (dcoh_* and sgc_nonparametric_* change by rounding only).
# 3.0.1.r3: the directed spectral SPIs (dcoh_*, ...) factorised on the same 8 T grid.
COMPUTATION_VERSION = "3.0.1.r3"


def read_manifest(checkpoint_dir: Path):
    """Return the manifest dict for a checkpoint directory, or None."""
    path = Path(checkpoint_dir) / MANIFEST_NAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def write_manifest(checkpoint_dir: Path, digest: str, spec: dict) -> None:
    """Record which run owns this checkpoint directory."""
    path = Path(checkpoint_dir) / MANIFEST_NAME
    payload = {"schema": SCHEMA_VERSION, "computation": COMPUTATION_VERSION,
               "digest": digest, "spec": spec}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str),
                   encoding="utf-8")
    os.replace(tmp, path)


def _version_changes(old_spec: dict, spec: dict):
    """``"name old -> new"`` for pyspi and each dependency whose version differs."""
    old_deps = old_spec.get("dependency_versions") or {}
    new_deps = spec.get("dependency_versions") or {}
    pairs = [("pyspi", old_spec.get("pyspi_version"), spec.get("pyspi_version"))]
    pairs += [(name, old_deps.get(name), new_deps.get(name))
              for name in sorted(set(old_deps) | set(new_deps))]
    return [f"{name} {old} -> {new}" for name, old, new in pairs if old != new]


def checkpoint_owner_matches(checkpoint_dir: Path, digest: str):
    """
    Return (matches, reason). A directory with no manifest is unowned.

    A directory that holds results but no manifest is a mismatch: nothing
    records which run wrote them.
    """
    manifest = read_manifest(checkpoint_dir)
    if manifest is None:
        # Nothing written yet is fine; a populated directory without a manifest
        # is not.
        existing = any(Path(checkpoint_dir).glob("*.npy"))
        if not existing:
            return True, None
        return False, "checkpoint directory has results but no run manifest"
    if manifest.get("schema") != SCHEMA_VERSION:
        return False, (
            f"manifest schema {manifest.get('schema')!r} != {SCHEMA_VERSION}"
        )
    if manifest.get("computation") != COMPUTATION_VERSION:
        return False, (f"checkpoint computed by pyspi {manifest.get('computation')!r}, "
                       f"not {COMPUTATION_VERSION!r}")
    if manifest.get("digest") != digest:
        return False, "checkpoint was written by a different run"
    return True, None


def checkpoint_version_changes(checkpoint_dir: Path, spec: dict):
    """
    Package versions that differ between a checkpoint and the run resuming it.

    Returns ``"name old -> new"`` for pyspi and each dependency whose version
    in the directory's manifest differs from ``spec`` (the resuming run's
    ``run_spec``), and an empty list for a directory with no manifest. A
    dependency upgrade can change values without a change to
    ``COMPUTATION_VERSION``, so a table resumed across one would mix the two.
    """
    manifest = read_manifest(checkpoint_dir)
    if manifest is None:
        return []
    return _version_changes(manifest.get("spec") or {}, spec)


def _read_checkpoint_quality(checkpoint_dir: Path, key, arr, err, M):
    """
    The stored quality codes for ``key``, or codes derived from its values.

    A quality sidecar is used only if it has the right shape and agrees with
    the values (GOOD exactly where the value is finite); one that disagrees is
    stale. Derived codes label the stored pair failures ERROR, which the
    values alone cannot show.
    """
    path = checkpoint_dir / f"{key}.quality"
    if path.exists():
        try:
            q = np.load(path)
            if (q.shape == (M, M) and q.dtype == np.uint8
                    and np.array_equal(q == Quality.GOOD, np.isfinite(arr))):
                return q
        except Exception:
            pass
    q = derive_quality(arr, err)
    for i, j, msg in _stored_pairs(checkpoint_dir, key, M):
        if not msg.startswith(NOT_APPROPRIATE) and q[i, j] != Quality.GOOD:
            q[i, j] = Quality.ERROR
    return q


def _stored_pairs(checkpoint_dir: Path, key, M):
    """The ``(i, j, message)`` pair failures and refusals stored for ``key``."""
    path = checkpoint_dir / f"{key}.pairs.json"
    if not path.exists():
        return []
    try:
        pairs = [(int(i), int(j), str(msg))
                 for i, j, msg in json.loads(path.read_text(encoding="utf-8"))]
    except Exception:
        return []
    return [(i, j, m) for i, j, m in pairs if 0 <= i < M and 0 <= j < M]


def _read_checkpoint_pairs(checkpoint_dir: Path, key, quality):
    """
    Pair failures for ``key``, kept only for cells whose code still fits them.

    A failure is kept for a cell labelled ERROR, and a ``NotAppropriate``
    reason for a cell labelled NAN.
    """
    return [(i, j, m)
            for i, j, m in _stored_pairs(checkpoint_dir, key, quality.shape[0])
            if quality[i, j] == (Quality.NAN if m.startswith(NOT_APPROPRIATE)
                                 else Quality.ERROR)]


def load_checkpoints(checkpoint_dir: Path, spi_keys, M: int, retry_failed: bool = True):
    """
    Return (done_results, remaining_keys).

    done_results: dict[key] -> SPIResult (no warnings, zero elapsed time).
    A key is considered done if ``<key>.npy`` exists and has shape (M, M).
    Its quality codes come from ``<key>.quality`` (``.npy`` format), or, for a
    checkpoint without one, from the values and the error sidecar (see
    :func:`derive_quality`).

    A checkpoint with no finite value and no ``.error`` sidecar was not
    finished, and is recomputed.
    A checkpoint carrying an ``.error`` sidecar records an SPI with no value.
    If its message starts ``"NotAppropriate: "`` and the checkpoint holds no
    finite value, the SPI is not appropriate for the dataset: that is not a
    failure, and it is resumed. Any other is a *failed* SPI. By default those
    are retried rather than resumed: a failure is usually caused by something
    transient or since-fixed, and silently inheriting a NaN column from a
    previous run is the outcome resume is least likely to be wanted for.
    Pass ``retry_failed=False`` to resume them as-is.
    """
    done: dict = {}
    remaining: list = []
    for key in spi_keys:
        npy = checkpoint_dir / f"{key}.npy"
        if not npy.exists():
            remaining.append(key)
            continue
        try:
            arr = np.load(npy)
        except Exception:
            remaining.append(key)
            continue
        if arr.shape != (M, M):
            remaining.append(key)
            continue
        err_path = checkpoint_dir / f"{key}.error"
        err = err_path.read_text(encoding="utf-8") if err_path.exists() else None
        off = ~np.eye(M, dtype=bool)
        no_value = bool(off.any()) and not np.isfinite(arr[off]).any()
        if no_value and err is None:
            # `execute_spi` always says why an SPI has no value, so this
            # checkpoint was not finished.
            remaining.append(key)
            continue
        q = _read_checkpoint_quality(checkpoint_dir, key, arr, err, M)
        pairs = _read_checkpoint_pairs(checkpoint_dir, key, q)
        if err == NO_FINITE_VALUES and not (q[off] == Quality.ERROR).any():
            # No pair failed, so the SPI is not appropriate, as in `execute_spi`.
            err = RETURNED_NO_VALUE
        not_appropriate = (err is not None and err.startswith(NOT_APPROPRIATE)
                           and no_value)
        if err is not None and retry_failed and not not_appropriate:
            remaining.append(key)
            continue
        # Values are NaN wherever the code is not GOOD; a checkpoint without
        # codes can hold an Inf, which the codes now label instead.
        arr = np.where(q == Quality.GOOD, arr, np.nan)
        done[key] = SPIResult(arr, q, err, pairs, [], 0.0)
    return done, remaining


def run_parallel(
    spis: dict,
    dataset,
    spi_keys: list[str],
    n_jobs: int,
    mp_context: str,
    checkpoint_dir: Optional[Path],
    progress: bool,
    configfile: str,
    config_bytes: bytes | None = None,
) -> dict:
    """Execute ``spi_keys`` across ``n_jobs`` workers; return dict[key] -> SPIResult."""
    from tqdm import tqdm

    # Pin BLAS env before any worker spawns — workers inherit single-threaded
    # BLAS from process start (the only lever for macOS Accelerate).
    parent_env = {var: os.environ.get(var) for var in _BLAS_ENV_VARS}
    _pin_blas_env()

    arr = np.ascontiguousarray(dataset._data)
    M = arr.shape[0]
    tasks = build_tasks(spi_keys, spis)
    cp_str = str(checkpoint_dir) if checkpoint_dir is not None else None

    # Create resources inside the try so a failure constructing either one
    # (e.g. mp.Manager() raising) still runs the cleanup in finally.
    shared = None
    manager = None
    ctx = mp.get_context(mp_context)
    try:
        shared = shm.SharedMemory(create=True, size=arr.nbytes)
        # The manager is the first process started with this start method, so a main
        # module the workers cannot re-import fails here, before any worker starts.
        try:
            manager = ctx.Manager()
        except (EOFError, ConnectionError) as err:
            if ctx.get_start_method() == "fork":
                raise
            raise _worker_start_error(ctx.get_start_method()) from err
        progress_q = manager.Queue()
        shared_view = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shared.buf)
        shared_view[:] = arr

        results: dict = {}
        pbar = tqdm(total=len(spi_keys), desc="SPIs", disable=not progress)
        initargs = (
            shared.name, arr.shape, str(arr.dtype),
            list(dataset.procnames), getattr(dataset, "_name", None),
            configfile, progress_q, config_bytes, bool(dataset.zscore),
        )

        def run_pool(todo, workers):
            """Run ``todo`` in a fresh pool, adding to ``results``; return
            ``(error, started, finished)``, ``error`` None unless a worker died."""
            started, finished, error = set(), set(), None

            def drain():
                while True:
                    try:
                        key, failed = progress_q.get_nowait()
                    except _queue.Empty:
                        return
                    if failed is None:
                        started.add(key)
                    else:
                        finished.add(key)
                        pbar.update(1)
                        pbar.set_postfix_str(key[:32])

            with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                        initializer=_worker_init,
                                        initargs=initargs) as ex:
                pending = {ex.submit(_run_task, task, cp_str): task
                           for task in todo}
                while pending:
                    drain()
                    # Harvest finished futures (source of truth for results).
                    done = {f for f in pending if f.done()}
                    for fut in done:
                        try:
                            for key, res in fut.result():
                                results[key] = res
                        except BrokenProcessPool as exc:
                            # A worker died (segfault/OOM): the pool is
                            # broken and every pending future fails.
                            error = error or exc
                        except Exception as exc:
                            # The task raised in a live worker (e.g. a
                            # checkpoint write failed): the pool is intact,
                            # and running the task again would fail again.
                            for key in pending[fut]:
                                results.setdefault(key, failed(
                                    f"worker failed: "
                                    f"{type(exc).__name__}: {exc}"))
                    for fut in done:
                        del pending[fut]
                    if pending:
                        time.sleep(0.05)
            drain()
            return error, started, finished

        def failed(message):
            return SPIResult(np.full((M, M), np.nan), failed_quality(M),
                             message, [], [], 0.0)

        # A dead worker breaks the whole pool, failing every task not yet
        # returned, so the SPIs it took with it are recovered: those that
        # finished come from their checkpoints or are recomputed, the rest
        # run again in a fresh pool, and each SPI that was running when the
        # pool broke runs alone, so only one that kills its worker by
        # itself is reported as "worker died". That includes the up to
        # n_jobs - 1 SPIs that were running on healthy workers: each is
        # recomputed from scratch in a pool of its own (a worker start and a
        # config parse each), which costs time after a crash, not values.
        # Recovery stops at the `_MAX_BROKEN_POOLS`-th broken pool: workers
        # that keep dying point to a cause no rerun escapes (e.g. too little
        # memory for this dataset), and every SPI still lost is reported.
        todo = [list(task) for task in tasks]
        suspects: list = []
        broken = 0
        while todo:
            error, started, finished = run_pool(todo, min(n_jobs, len(todo)))
            if error is None:
                break
            broken += 1
            lost = [key for task in todo for key in task if key not in results]
            if checkpoint_dir is not None:
                done, _ = load_checkpoints(
                    checkpoint_dir, [k for k in lost if k in finished], M,
                    retry_failed=False)
                results.update(done)
            running = [k for k in lost if k in started and k not in finished]
            if not running:
                # Nothing was running (a worker failed to start): no SPI to
                # isolate, so every lost SPI is reported.
                for key in lost:
                    results.setdefault(key, failed(f"worker died: {error}"))
                break
            if broken >= _MAX_BROKEN_POOLS:
                for key in lost:
                    results.setdefault(key, failed(
                        f"worker died: {error} (recovery stopped after "
                        f"{broken} broken worker pools)"))
                break
            suspects += running
            todo = [[k for k in task if k not in results and k not in suspects]
                    for task in todo]
            todo = [task for task in todo if task]
        for key in suspects:
            error, _, _ = run_pool([[key]], 1)
            if error is not None:
                results[key] = failed(f"worker died: {error}")
        pbar.n = len(results)
        pbar.refresh()
        pbar.close()
        return results
    finally:
        # The pins are for the workers. Left behind, NUMBA_NUM_THREADS=1 would
        # contradict a numba runtime that has already launched its threads in
        # this process, and numba refuses to compile anything further once it
        # sees that.
        for var, value in parent_env.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value
        if manager is not None:
            manager.shutdown()
        if shared is not None:
            shared.close()
            try:
                shared.unlink()
            except FileNotFoundError:
                pass
