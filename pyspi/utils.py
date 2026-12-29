"""Helpers for parameter checking, identifiers and result summaries."""
import os
import re
import warnings

import numpy as np
import pandas as pd
from scipy.stats import zscore
import yaml


def require_int(name, value, minimum=1):
    """
    Check that an SPI parameter is an integer of at least ``minimum``.

    Used for every parameter that counts samples (histories, delays,
    neighbour counts, lag windows). Unlike ``int(value)``, it refuses a
    ``bool``, a float such as 2.7 (rather than truncating it), and NaN or Inf
    with a message about the parameter.

    Parameters
    ----------
    name : str
        Name of the parameter, for the error message.
    value : int
        The value to check: a Python or numpy integer, not a ``bool``.
    minimum : int, optional
        Smallest allowed value. Default: 1.

    Returns
    -------
    int
        ``value`` as a Python ``int``. A ``TypeError`` is raised for a
        non-integer and a ``ValueError`` for a value below ``minimum``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be an integer >= {minimum}, got {value!r} "
            f"({type(value).__name__})."
        )
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
    return int(value)


def require_positive_float(name, value):
    """
    Check that an SPI parameter is a strictly positive, finite real number.

    The companion of :func:`require_int` for continuous parameters such as
    kernel bandwidths. It refuses a ``bool``, a string, NaN and Inf.

    Parameters
    ----------
    name : str
        Name of the parameter, for the error message.
    value : float
        The value to check.

    Returns
    -------
    float
        ``value`` as a ``float``. A ``TypeError`` is raised for a value that
        is not a real number and a ``ValueError`` for one that is not finite
        and positive.
    """
    if isinstance(value, bool) or isinstance(value, (str, bytes)):
        raise TypeError(
            f"{name} must be a positive real number, got {value!r} "
            f"({type(value).__name__})."
        )
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise TypeError(
            f"{name} must be a positive real number, got {value!r} "
            f"({type(value).__name__})."
        ) from None
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}.")
    return value


# Relative tolerance at the Nyquist edge, as in `spectral._closed_band`, so a
# band edge equal to ``fs / 2`` up to floating-point round-off is accepted.
_NYQUIST_RTOL = 1e-9


def require_band(fs, fmin, fmax, strict=False):
    """
    Check a frequency band ``[fmin, fmax]`` given in the units of ``fs``.

    The rule the multitaper, spectral GC and wavelet SPIs apply at
    construction: ``fs`` is a positive finite number, and
    ``0 <= fmin <= fmax <= fs / 2``, with ``fmin < fmax`` when ``strict``.
    The Nyquist edge is compared with a relative tolerance of 1e-9. At the
    default ``fs = 1`` the band is in cycles per sample.

    Parameters
    ----------
    fs : float
        Sampling frequency.
    fmin : float
        Lower edge of the band.
    fmax : float
        Upper edge of the band.
    strict : bool, optional
        Require ``fmin < fmax``, for an estimator that needs a band of
        positive width. Default: False.

    Returns
    -------
    tuple
        ``(fs, fmin, fmax)`` as given, so that identifiers keep their
        formatting. A ``TypeError`` is raised for a value that is not a real
        number and a ``ValueError`` for one outside the rule.
    """
    require_positive_float("fs", fs)
    nyquist = fs / 2
    for name, value in (("fmin", fmin), ("fmax", fmax)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)):
            raise TypeError(
                f"{name} must be a real number, got {value!r} "
                f"({type(value).__name__}).")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}.")
        if value < 0:
            raise ValueError(
                f"{name} must be in [0, fs / 2] = [0, {fmt_param(nyquist)}], "
                f"got {value!r}.")
        if value > nyquist and not np.isclose(value, nyquist,
                                              rtol=_NYQUIST_RTOL, atol=0):
            raise ValueError(
                f"{name} must be in [0, fs / 2] = [0, {fmt_param(nyquist)}], "
                f"got {value!r}; the band is in the units of fs, which "
                f"defaults to 1 (cycles per sample), so a band in Hz needs fs "
                f"set to the sampling rate.")
    if fmin > fmax or (strict and fmin == fmax):
        relation = "<" if strict else "<="
        raise ValueError(
            f"fmin must be {relation} fmax, got fmin={fmin!r} and fmax={fmax!r}.")
    return fs, fmin, fmax


def empty_band_error(owner, fmin, fmax, detail):
    """
    The ``NotAppropriate`` for a band that holds no frequency of a series' grid.

    The grid depends on the series' length, so the band cannot support an
    estimate for this input; a band that is invalid for any series is refused
    at construction instead (``require_band``).

    Parameters
    ----------
    owner : str
        Name of the SPI class.
    fmin, fmax : float
        Edges of the band.
    detail : str
        What the band holds and why, e.g. ``"no frequency of the series'
        grid (grid step 0.001)"``.

    Returns
    -------
    pyspi.base.NotAppropriate
        The error, for the caller to raise.
    """
    # Imported here: pyspi.base imports pyspi.data, which imports this module.
    from pyspi.base import NotAppropriate
    return NotAppropriate(
        f"{owner}: the band [{fmin}, {fmax}] holds {detail}; widen it.")


# A covariance matrix that an estimator inverts or factorises is treated as
# singular when the smallest eigenvalue of its unit-diagonal form is at most
# this fraction of the largest: a covariance formed from data carries rounding
# error of about 1e-16 of its largest eigenvalue, so a smaller ratio cannot be
# told from 0. It applies to the residual covariances of the VAR SPIs, the
# innovation covariance of parametric spectral GC's pairwise VAR, the zero-lag
# covariance that starts Wilson's spectral factorisation, and the residual
# covariances that Johansen's test inverts.
SINGULAR_RCOND = 1e-12


def unit_diagonal_ratio(cov):
    """
    Smallest over largest eigenvalue of ``D^-1/2 C D^-1/2``, ``D = diag(C)``.

    The conditioning of a real symmetric covariance ``C`` with the scale of
    each variable removed, so that it does not depend on the units of either
    series. For a ``2 x 2`` matrix it is ``(1 - |r|) / (1 + |r|)`` for the
    correlation ``r`` that ``C`` implies; negative when ``C`` is indefinite.
    Returns ``-inf`` when a diagonal entry is not positive and NaN when an
    entry is not finite. A complex matrix raises ``TypeError``.
    """
    cov = np.asarray(cov)
    if np.iscomplexobj(cov):
        raise TypeError("unit_diagonal_ratio takes a real covariance matrix.")
    cov = cov.astype(float)
    if not np.isfinite(cov).all():
        return np.nan
    d = np.diag(cov)
    if not (d > 0).all():
        return -np.inf
    scale = 1.0 / np.sqrt(d)
    eig = np.linalg.eigvalsh(cov * np.outer(scale, scale))
    return eig[0] / eig[-1]


def singular_covariance_error(owner, i, j, cov, consequence, of, condition=1.0):
    """
    The ``NotAppropriate`` for a pair whose covariance ``cov`` is singular, or None.

    ``cov`` is a covariance the estimator inverts or factorises, computed
    from the pair's data. Its eigenvalues are accurate to about
    ``eps * condition`` of the largest, where ``condition`` is the condition
    number of the computation that produced it (1 for a covariance formed
    directly from the data), so the pair is refused when
    ``unit_diagonal_ratio(cov) <= max(SINGULAR_RCOND, eps * condition)``.
    That includes an indefinite matrix and one with a variance that is not
    positive. Such a covariance arises when the two series are linearly
    dependent, at zero lag or through lags. A matrix that is not finite is
    not refused here.

    Parameters
    ----------
    owner : str
        Name of the SPI class, or of the method, for the message.
    i, j : int
        The processes of the pair, for the message.
    cov : array_like
        The real symmetric covariance matrix that is checked.
    consequence : str
        What cannot be computed for such a pair, completing the message, e.g.
        ``"the VAR fit has no inverse innovation covariance"``.
    of : str
        What ``cov`` is, for the message, e.g. ``"their covariance"``.
    condition : float, optional
        Condition number of the computation that produced ``cov``, at
        least 1. Default: 1.

    Returns
    -------
    pyspi.base.NotAppropriate or None
        The error, for the caller to raise, when the covariance is singular;
        otherwise None.
    """
    ratio = unit_diagonal_ratio(cov)
    if np.isnan(ratio):
        return None
    precision = np.finfo(float).eps * max(float(condition), 1.0)
    threshold = max(SINGULAR_RCOND, precision)
    if ratio > threshold:
        return None
    if np.isneginf(ratio):
        found = f"{of} has a variance that is not positive"
    else:
        found = (f"the smallest/largest eigenvalue of {of}, scaled to unit "
                 f"diagonal, is {ratio:.2g}, at most {threshold:.2g}")
        if precision > SINGULAR_RCOND:
            found += (f" (the rounding error of a matrix computed through a "
                      f"system with condition number {condition:.2g})")
    # Imported here: pyspi.base imports pyspi.data, which imports this module.
    from pyspi.base import NotAppropriate
    return NotAppropriate(
        f"{owner}: processes {i} and {j} are linearly dependent: {found}, so "
        f"{consequence}.")


def acf(x, mode='positive'):
    """
    Sample autocorrelation function of a series, computed by FFT.

    The series is demeaned and divided by its standard deviation, and the
    autocorrelation is normalised to 1 at lag 0 (the biased estimator).

    Parameters
    ----------
    x : numpy.ndarray
        The series; singleton dimensions are squeezed.
    mode : str, optional
        ``'positive'`` for lags ``0, ..., N - 1``; any other value for the
        symmetric function at lags ``-(N - 1), ..., N - 1``.
        Default: ``'positive'``.

    Returns
    -------
    numpy.ndarray
        The autocorrelation at each lag, of length ``N`` or ``2N - 1``; all
        zeros for a constant series.
    """
    if x.ndim > 1:
        x = np.squeeze(x)

    x = x - x.mean()
    s = x.std()
    if s == 0:
        n = len(x)
        return np.zeros(n) if mode == 'positive' else np.zeros(2 * n - 1)
    x = x / s

    n = len(x)
    fft_size = 2 * n
    X = np.fft.rfft(x, n=fft_size)
    acf_full = np.fft.irfft(X * np.conj(X), n=fft_size)[:n]
    acf_full = acf_full / acf_full[0]  # acf[0] = 1

    if mode == 'positive':
        return acf_full
    # full symmetric ACF
    return np.concatenate([acf_full[::-1], acf_full[1:]])

def swap_chars(s, i_1, i_2):
    """
    Swap two characters of a string.

    Parameters
    ----------
    s : str
        The string.
    i_1, i_2 : int
        Positions of the two characters.

    Returns
    -------
    str
        ``s`` with the characters at ``i_1`` and ``i_2`` exchanged.

    Examples
    --------
    >>> swap_chars('heLlotHere', 2, 6)
    'heHlotLere'
    """
    if i_1 > i_2:
        i_1, i_2 = i_2, i_1
    return ''.join([s[0:i_1], s[i_2], s[i_1+1:i_2], s[i_1], s[i_2+1:]])

def convert_mdf_to_ddf(df):
    """
    Reshape SPI-SPI correlations from one block per dataset to one column per dataset.

    Parameters
    ----------
    df : pandas.DataFrame
        The correlations with a ``(Dataset, SPI-1)`` row index and ``SPI-2``
        columns, as ``CalculatorFrame.get_correlation_df`` returns them.
        Dataset names must be unique.

    Returns
    -------
    pandas.DataFrame
        One row per ``(SPI-1, SPI-2)`` pair and one column per dataset.
    """
    # pivot_table would average two datasets that share a name.
    dup = df.index[df.index.duplicated()]
    if len(dup):
        names = sorted({str(k[0]) for k in dup})
        raise ValueError(
            f"Dataset names must be unique; duplicated: {', '.join(names)}. "
            "Give each dataset its own name (e.g. via `names=` or `calc.name`)."
        )
    ddf = pd.pivot_table(data=df.stack(future_stack=True).reset_index(),index='Dataset',columns=['SPI-1', 'SPI-2'],dropna=False).T.droplevel(0)
    return ddf

def filter_spis(keywords, output_name = None, configfile= None):
    """
    Write a config of the SPIs that carry every one of the given labels.

    Each SPI of the source config is instantiated and kept if its labels
    (after the config's own labels are merged in) include all ``keywords``.
    The reduced config is written as ``<output_name>.yaml`` in the current
    directory, and a summary is printed.

    Parameters
    ----------
    keywords : list of str
        Labels an SPI must all carry, such as ``['linear', 'undirected']``.
    output_name : str or None, optional
        Name of the output file, without ``.yaml``. Default: None, a random
        name ``config_<hex>``.
    configfile : str or None, optional
        The source config: a bundled config name or a path to a YAML file.
        Default: None, the bundled ``full`` config.

    Returns
    -------
    None
        A ``ValueError`` is raised if ``keywords`` is not a non-empty list of
        strings, includes ``'unsigned'`` (not a label) or no SPI matches,
        and a ``FileNotFoundError`` if the config is not found. Module codes
        (``'M01'`` to ``'M14'``, ``'MXX'``) match only in a config of your
        own that carries them; ``docs/paper_modules.md`` lists the modules.
    """
    # handle invalid keyword input
    if not keywords:
        raise ValueError("At least one keyword must be provided.")
    if not all(isinstance(keyword, str) for keyword in keywords):
        raise ValueError("All keywords must be strings.")
    if not isinstance(keywords, list):
        raise ValueError("Keywords must be provided as a list of strings.")
    if "unsigned" in keywords:
        raise ValueError(
            "'unsigned' is not a label. An SPI is labelled 'signed' when zero "
            "means no relationship and the sign says which of two opposite "
            "relationships holds. For the one-ended strengths of dependence, "
            "filter by 'strength' and leave out the SPIs labelled 'signed'.")

    # Default to the full bundled config; otherwise accept a bundled name or path.
    from pyspi.calculator import resolve_config, load_config_yaml
    if configfile is None:
        configfile = resolve_config("full")
        source_file_info = f"Default bundled config '{configfile}' was used as the source file."
    else:
        configfile = resolve_config(configfile)
        source_file_info = f"User-specified config file '{configfile}' was used as the source file."

    # load in user-specified yaml
    try:
        yf = load_config_yaml(configfile)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file '{configfile}' not found.")
    except Exception as e:
        # handle all other exceptions
        raise IOError(f"An error occurred while trying to read '{configfile}': {e}")

    # Filter on the labels of each instantiated SPI, not those in the YAML:
    # some traits are set per variant in __init__ (such as 'directed' for
    # cointegration's aeg method).
    import importlib
    from pyspi.calculator import (
        _merge_spi_labels,
        _split_config_params,
        _expand_lagged_correlation_configs,
    )

    filtered_subset = {}
    spis_found = 0
    keywords = set(keywords)

    for module_name in yf:
        module = importlib.import_module(module_name, "pyspi")
        module_spis = {}
        for spi_name, entry in (yf[module_name] or {}).items():
            entry = dict(entry or {})
            family_labels = entry.get("labels")
            configs = entry.get("configs")
            # Same expansion the loader applies, so max_tau reaches the
            # constructor as the tau values it stands for.
            if spi_name == "LaggedCorrelation" and configs is not None:
                configs = _expand_lagged_correlation_configs(configs)

            if configs is None:
                spi = getattr(module, spi_name)()
                _merge_spi_labels(spi, family_labels)
                if keywords <= set(spi.labels or []):
                    module_spis[spi_name] = entry
                    spis_found += 1
                continue

            kept = []
            for params in configs:
                clean, config_labels = _split_config_params(params)
                spi = getattr(module, spi_name)(**clean)
                _merge_spi_labels(spi, family_labels, config_labels)
                if keywords <= set(spi.labels or []):
                    kept.append(params)
            if kept:
                kept_entry = dict(entry)
                kept_entry["configs"] = kept
                module_spis[spi_name] = kept_entry
                spis_found += len(kept)

        if module_spis:
            filtered_subset[module_name] = module_spis

    # check that > 0 SPIs found
    if spis_found == 0:
        message = f"0 SPIs were found with the specific keywords: {keywords}."
        codes = sorted(k for k in keywords if re.fullmatch(r"M(0[1-9]|1[0-4]|XX)", k))
        if codes:
            message += (
                f" Module codes ({', '.join(codes)}) are no longer labels of the "
                "bundled configs; the SPIs of each module of the pyspi paper are "
                "listed in https://github.com/DynamicsAndNeuralSystems/pyspi/"
                "blob/main/docs/paper_modules.md")
        raise ValueError(message)

    # construct output file path
    if output_name is None:
        # use a unique name
        output_name = "config_" + os.urandom(4).hex()

    output_file = os.path.join(os.getcwd(), f"{output_name}.yaml")

    # write to YAML
    with open(output_file, "w", encoding="utf-8") as outfile:
        yaml.dump(filtered_subset, outfile, default_flow_style=False, sort_keys=False)

    # output relevant information
    print(f"""\nOperation Summary:
-----------------
- {source_file_info}
- Total SPIs Matched: {spis_found} SPI(s) were found with the specific keywords: {keywords}.
- New File Created: A YAML file named `{output_name}.yaml` has been saved in the current directory: `{output_file}'
- Next Steps: To utilise the filtered set of SPIs, please initialise a new Calculator instance with the following command:
`Calculator(config='{output_file}')`
""")

def _print_timing_summary(calc, n_slowest=5):
    """Print the total compute time and the slowest SPIs of ``calc``."""
    timings = {k: v for k, v in calc.timings.items() if v}
    if not timings:
        # Every SPI was restored from a checkpoint, so nothing was timed.
        return
    total = sum(timings.values())
    print(f"Total compute time: {total:.2f}s across {len(timings)} timed SPI(s)")
    slowest = sorted(timings.items(), key=lambda kv: kv[1], reverse=True)[:n_slowest]
    width = max(len(k) for k, _ in slowest)
    print(f"Slowest {len(slowest)}:")
    for key, secs in slowest:
        print(f"  {key:<{width}}  {secs:7.2f}s  ({secs / total * 100:5.1f}%)")
    print("-" * 60)


def inspect_calc_results(calc):
    """
    Print a summary of a computed Calculator's results.

    Each SPI is counted as successful (every off-diagonal value good), not
    appropriate (in ``calc.not_appropriate``, or no good value and no error:
    NaN is its result), partial (some good values) or failed (in
    ``calc.errors``), as :meth:`~pyspi.calculator.Calculator.summary` counts
    them. Each SPI listed under the last three shows what its other cells
    are (error, NaN, Inf, -Inf, complex), with counts. The total time and
    the slowest SPIs are printed too.

    Parameters
    ----------
    calc : Calculator
        A Calculator after :meth:`~pyspi.calculator.Calculator.compute`.

    Returns
    -------
    None
    """
    from pyspi.quality import Quality, quality_from_values, quality_summary

    total_num_spis = calc.n_spis
    num_procs = calc.dataset.n_processes
    off_diagonal = ~np.eye(num_procs, dtype=bool)
    quality = getattr(calc, 'quality', None)
    errors = getattr(calc, 'errors', {})
    not_appropriate = getattr(calc, 'not_appropriate', {})
    spi_results = {'Successful': [], 'Not appropriate': [], 'Partial': [],
                   'Failed': []}
    breakdown = {}
    all_cells = []
    for key in calc.spis.keys():
        if quality is not None:
            q = quality[key].to_numpy()[off_diagonal]
        else:
            q = quality_from_values(calc.table[key].to_numpy())[1][off_diagonal]
        all_cells.append(q)
        bad = q[q != Quality.GOOD]
        if bad.size:
            breakdown[key] = ", ".join(f"{n} {label}"
                                       for label, n in quality_summary(bad).items())
        elif not q.size:
            # One process: there is no pair, so no value to compute.
            breakdown[key] = "no off-diagonal values"
        if key in errors:
            spi_results['Failed'].append(key)
        elif key in not_appropriate or bad.size == q.size:
            spi_results['Not appropriate'].append(key)
        elif bad.size:
            spi_results['Partial'].append(key)
        else:
            spi_results['Successful'].append(key)

    n_failed = len(spi_results['Failed'])
    n_computed = total_num_spis - n_failed
    n_not_appropriate = len(spi_results['Not appropriate'])

    def share(count):
        return f"{count / total_num_spis * 100:.2f}%" if total_num_spis else "-"

    # print summary
    double_line_60 = "="*60
    single_line_60 = "-"*60
    print("\nSPI Computation Results Summary")
    print(double_line_60)
    print(f"\nTotal number of SPIs attempted: {total_num_spis}")
    print(f"Number of SPIs computed without error: {n_computed} "
          f"({share(n_computed)}), including {n_not_appropriate} not "
          f"appropriate for this dataset (NaN)")
    print(f"Number of SPIs that failed: {n_failed} ({share(n_failed)})")
    if all_cells:
        cells = quality_summary(np.concatenate(all_cells))
        print("Off-diagonal values: " + ", ".join(f"{n} {label}" for label, n in cells.items()))
    print(single_line_60)
    _print_timing_summary(calc)
    print("Category        | Count | Percentage")
    print(single_line_60)
    for category, spis in spi_results.items():
        print(f"{category:15} | {len(spis):5} | {share(len(spis)):>7}")
    print(single_line_60)

    headings = {
        'Not appropriate': "SPI(s) not appropriate for this dataset (NaN is the result)",
        'Partial': "SPI(s) with some values that are not good",
        'Failed': "SPI(s) failed (see calc.errors)",
    }
    for category, heading in headings.items():
        spis = spi_results[category]
        if not spis:
            continue
        print(f"\n[{len(spis)}] {heading}:")
        print(single_line_60)
        for i, spi in enumerate(spis):
            print(f"{i+1}. {spi} ({breakdown[spi]})")
        print(single_line_60 + "\n")


# Significant digits of a float in an SPI identifier: enough to keep any two
# parameter values a person would choose apart, few enough to drop the
# rounding error of floating-point arithmetic (about 1e-16 relative).
_IDENTIFIER_DIGITS = 12


def fmt_param(x):
    """
    Format a parameter value for an SPI identifier.

    Identifiers name table columns and checkpoint files, so two equal values
    must always format alike, and two values that differ must format apart.
    A numpy scalar is formatted as the equal Python number, so
    ``np.float64(0.25)`` gives ``0.25`` and ``np.True_`` gives ``True``. A
    float is first rounded to 12 significant digits, so that a value
    computed in Python carries no rounding error into the identifier:
    ``np.arange(0.1, 0.31, 0.1)[2]`` (0.30000000000000004) gives ``0.3``, as
    ``0.3`` written in a config does. Two floats that agree to 12
    significant digits therefore share an identifier, and a config holding
    both is refused as a duplicate when it is loaded. A float that is then
    integral is formatted as the integer, so ``1.0`` gives ``1``, as ``1``
    does; any other float with ``repr`` of the rounded value, and anything
    else with ``str``.

    Parameters
    ----------
    x : object
        The parameter value.

    Returns
    -------
    str
        The formatted value.
    """
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, np.integer):
        x = int(x)
    elif isinstance(x, np.floating):
        x = float(x)
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            return str(x)
        x = float(f"{x:.{_IDENTIFIER_DIGITS}g}")
        if x.is_integer():
            return str(int(x))
        return repr(x)
    return str(x)
