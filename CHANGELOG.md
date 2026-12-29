# Changelog

## Unreleased

### Fixed

- **Nonparametric spectral GC (`sgc_nonparametric_*`) depended on the order in which the two series of a pair were factorised**, by up to 7e-4 at `T = 120`, so it was not exactly equivariant to relabelling the processes.
  Wilson's factor reproduces the spectrum only up to an error that falls with the frequency grid, which was `T` points (2e-2 relative at `T = 120`); it is now the smallest power of two of at least `8 T` (3.5e-6 at `T = 120`).
  Values change, and not only in the last digits at `T = 100`: on the `var1` and `cml` fixtures by up to 0.02 for the `mean` statistic and up to 0.5 and 1.0 for `max`, and on the nearly synchronised `kuramoto` fixture by up to 1.0 and 6.5.
  The new values are the ones nearer a finer grid: against a grid of 16384 frequencies the error of `mean` on `var1` falls from 9e-3 to 8e-4, and of `max` from 0.55 to 0.02.
  Pairs that were NaN because the factorisation did not converge on the coarse grid are now finite.
  `fmin = 0` now leaves out positive frequencies of the nonparametric grid only above 8192 samples (it was 1e5).
  The parametric method is unchanged; the other Wilson-based SPIs moved to the same grid, below.
  The finer grid makes `sgc_nonparametric_*` about 8 times slower (1.9 s to 16 s for 20 processes × 1000 samples, paid once for all six SPIs).
  With the memory change under Changed, its peak memory for 60 processes × 1000 samples is 0.4 GB (0.5 GB on the old grid).
  `COMPUTATION_VERSION` is 3.0.1.r1, so a checkpoint written by 3.0.1 does not resume under it.
- **Directed coherence (`dcoh_*`) and the other directed spectral SPIs (`pdcoh`, `gpdcoh`, `dtf`, `ddtf`) were read off a factor computed on a grid of `T` frequencies**, so they carried the same discretisation error as spectral GC above.
  Against a grid of `128 T` the `mean` statistic was off by up to 0.02 on the `var1` and `cml` fixtures and 0.44 on the nearly synchronised `kuramoto` fixture, and `max` by up to 0.16 and 0.54.
  Each pair is now factorised on the smallest power of two of at least `8 T` frequencies, where those errors are at most 8e-4 for `mean`, and 3e-3 for `max` on `var1` and `cml`; `max` on `kuramoto` is still 0.07 off.
  The baselines of `dcoh_*` change by up to 0.03 (`mean`) and 0.18 (`max`) on `var1` and `cml`, and up to 0.72 and 0.81 on `kuramoto`.
  The bands where `dcoh` holds no frequency of the grid move with it: at `T = 100`, (0.101, 0.109) now holds frequencies and (0.0998, 0.1004) none.
  On the finer grid Wilson's iteration converges for the `kuramoto` fixture, whose `dcoh` warned for 4 of 42 ordered pairs before.
  The finer grid makes the directed spectral SPIs about 7.5 times slower (4.4 s to 34 s for the six `dcoh_*` SPIs on 40 processes × 1000 samples, which share one factorisation per ordered pair), and their peak memory grows with the grid and with the number of ordered pairs (228 MB to 682 MB there).
  `COMPUTATION_VERSION` is 3.0.1.r3.
- **Gaussian conditional entropies took values set by the ridge, not by the data, when the target is a linear function of what it is conditioned on**: a target that is an exact or nearly exact lagged copy of a source sample in the conditioning window, or a series that its own past predicts exactly.
  The residual variance is then the ridge's (1e-8 of the variance), so `xme_gaussian_*` gave about −7.4, `cce_gaussian_*` −28 to −37, `di_gaussian_*` 35 to 44, and `gc_gaussian_*` and `si_gaussian_*` about 8.7, all recorded as successful.
  Such a pair is now not appropriate when the ridge supplies more than a tenth of the residual variance.
  This applies to `xme_gaussian_*`, `ce_gaussian`, `cce_gaussian_*`, `di_gaussian_*`, `gc_gaussian_*` and `si_gaussian_*`; other pairs are unchanged.
  `mi_gaussian` and `tlmi_gaussian` are unchanged: for an exact linear copy they still return their bound of about 8.86 nats, which the ridge caps but does not set.
  Their docstrings now say what a value at that bound means.

### Changed

- **Wilson's spectral factorisation of a pair is about four times faster**, and with it `dcoh_*` (and the other directed spectral measures) and `sgc_nonparametric_*`.
  pyspi now runs spectral_connectivity's iteration itself for a pair, with the same start, steps and convergence test, but with each step's 2 × 2 linear solves written out instead of passed to LAPACK one frequency at a time.
  Values change only by rounding (by at most 1e-12 on the test fixtures), and `COMPUTATION_VERSION` is 3.0.1.r2.
- **Nonparametric spectral GC (`sgc_nonparametric_*`) no longer holds the cross-spectral matrix of all processes.**
  Each pair's 2 × 2 cross-spectral matrix is now formed from the pair's own Fourier coefficients when the pair is factorised, instead of being read from a matrix of every pair at every frequency and taper.
  The band statistic of every multitaper spectral SPI now reduces the cells in blocks instead of copying the band of all of them several times.
  Peak memory for one SPI falls from 0.55 GB to 0.24 GB for 20 processes × 1000 samples, from 3.1 GB to 0.4 GB for 60 × 1000, and from 3.3 GB to 0.6 GB for 30 × 3000.
  What still grows with the square of the number of processes is the cached result, real and on the non-negative frequencies (0.11 GB for 60 × 1000).
  Values are unchanged, bit for bit, so `COMPUTATION_VERSION` is unchanged.
- **Breaking for anyone who filters on a module code: the codes `M01` to `M14` and `MXX` are no longer SPI labels in the bundled configs.**
  The codes are the module assignments of the pyspi paper (Cliff et al. 2023).
  Of the paper's 237 SPIs, 147 are among the 244 SPIs of `full`, and no SPI added since the paper can get a code.
  In 3.0.0 and 3.0.1 a further 67 SPIs, added in 3.0, carried a code that the paper did not give them.
  The paper's assignments are now listed in [`docs/paper_modules.md`](docs/paper_modules.md), which also shows how to write a config of one module's SPIs.
  `filter_spis(["M05"])` on a bundled config raises `ValueError` and points to that page.
  A config of your own that carries the codes loads as before, and they stay ordinary labels of its SPIs.
  Every other label is unchanged, as are all identifiers and values, so `COMPUTATION_VERSION` is unchanged.

### Added

- **13 new SPIs in `full`**, which goes from 231 to 244.
  They are in no other bundled config.
  No existing identifier or value changes, so `COMPUTATION_VERSION` is unchanged.
  - **`SlidingWindowCorrelation`** (2): `swc_rms_w-50` and `swc_sd_w-50`, the root-mean-square size and the standard deviation of Pearson's correlation over sliding windows of 50 samples (Sakoğlu et al. 2010; Hutchison et al. 2013).
    They respond to relationships that exist only locally, such as coupling that comes and goes or changes sign.
    Both are undirected and unsigned; `swc_sd_w-50` is a `profile`.
    A series shorter than 100 samples is not appropriate.
  - **`MatrixProfileDistance`** (1): `mpdist_m-50`, the matrix-profile distance MPdist (Gharghabi et al. 2018, 2020), which is small when two series share enough similar subsequences of 50 samples, wherever and in whatever order these occur.
    It is undirected and `inverted` (lower means more alike).
    A series shorter than 100 samples is not appropriate.
  - **`FeatureMutualInfo`** (4): `fmi_acf1_w-50_gaussian`, `fmi_sd_w-50_gaussian`, `fmi_acf1_w-25_gaussian` and `fmi_sd_w-25_gaussian`, the mutual information from a feature of the source in a sliding window of 50 or 25 samples (its lag-1 autocorrelation or its standard deviation) to the target's next value (Nguyen, McMullin, Lizier & Fulcher 2025).
    They are directed, with row = source.
    A series shorter than 101 samples (window 50) or 51 samples (window 25) is not appropriate.
  - **`FeaturePairMutualInfo`** (2): `ffmi_acf1_w-50_gaussian` and `ffmi_sd_w-50_gaussian`, the mutual information between the same feature of both processes (the lag-1 autocorrelation or the standard deviation) in sliding windows of 50 samples.
    They respond to two processes whose statistical properties vary together, even when their values do not.
    Both are undirected.
    They extend the idea of `FeatureMutualInfo` to a feature of both processes and are not a published measure.
    A series shorter than 101 samples is not appropriate.
  - **`PowerEnvelopeCorrelation` in a frequency band** (2): `pec_fs-1_fmin-0-25_fmax-0-5` and `pec_orth_fs-1_fmin-0-25_fmax-0-5`, the correlation of the amplitude envelopes of two series in the band [0.25, 0.5] cycles per sample, plain and orthogonalised (Hipp et al. 2012; Brookes et al. 2011).
    The band is set by the new parameters `fs`, `fmin` and `fmax`.
    The default is still the broadband envelope, and the existing `pec*` identifiers and values are unchanged.
  - **`TimeLaggedMutualInfo` over a range of lags** (2): `tlmi_peak_L-10_kraskov_NN-4_DCE-AUTO`, the largest mutual information from the source to the target over lags of 1 to 10 samples, and `tlmi_lag_L-10_kraskov_NN-4`, the lag at which it is largest, a `timing` (Vastano & Swinney 1988).
    The scan is set by the new parameters `max_lag` and `statistic`, and the new `lag` sets a single lag other than 1.
    The default is still a lag of one sample, and the existing `tlmi_*` identifiers and values are unchanged.
- **Options available by name but not bundled:**
  - `TimeLaggedMutualInfo(max_lag="AUTO")`, which sets the reach of the scan for each pair from the shorter of its two correlation times: ten lags from 1 to `max(10, min(3 tau, T // 10))`.
    The rule is a heuristic of pyspi.

References:

- Brookes, M. J. et al. (2011). *PNAS* 108, 16783.
- Cliff, O. M. et al. (2023). *Nat. Comput. Sci.* 3, 883.
- Gharghabi, S. et al. (2018). *IEEE ICDM 2018*, 965.
- Gharghabi, S. et al. (2020). *Data Min. Knowl. Discov.* 34, 1104.
- Hipp, J. F. et al. (2012). *Nat. Neurosci.* 15, 884.
- Hutchison, R. M. et al. (2013). *NeuroImage* 80, 360.
- Nguyen, A., McMullin, O., Lizier, J. T. & Fulcher, B. D. (2025). *Phys. Rev. Research* 7, 043283.
- Sakoğlu, Ü. et al. (2010). *MAGMA* 23, 351.
- Vastano, J. A. & Swinney, H. L. (1988). *Phys. Rev. Lett.* 60, 1773.

## 3.0.1 (2026-11-30)

A patch release.
Values change only for `phi_star_*` and `phi_Geo_*`, and only for the pairs described under Fixed.
`COMPUTATION_VERSION` is 3.0.1, so a checkpoint written by 3.0.0 does not resume under it.

### Fixed

- **`phi_star_*` and `phi_Geo_*` gave arbitrary values for a linearly dependent pair**: a negative φ* for a near copy, and values near 18 for a delayed or affine copy, all recorded as successful.
  A pair whose covariance of past and present is singular is now not appropriate, as for `sgc_*`, `dcoh_*` and `coint_johansen_*` (#237).
- **`phi_Geo_*` stalled far from its minimum for a near copy** (values near 20 where the minimum is about 2.5e-4), without warning.
  φ_G is now found by iterated generalised least squares, which reaches the minimum for every pair and is about 8 times faster.
  Other pairs change by at most 5e-7 (#239).
- **`DynamicTimeWarping.bivariate` fell back to tslearn** with a warning that dtaidistance's C library was unavailable, because it passed read-only arrays.
  It now passes copies; values are unchanged (#238).
- **dtaidistance logged an error for every `DynamicTimeWarping` SPI when its compiled library could not be loaded**, as with dtaidistance 2.5's macOS wheels.
  It now gives one warning that says how to fix it, and computes with dtaidistance's pure-Python implementation; values are unchanged (#236).
- **Johansen cointegration SPIs emitted a `ComplexWarning` for every pair under NumPy 2.5.**
  The warning is no longer passed on; values are unchanged (#235).

### Changed

- **The summary printed after `compute()` counts SPIs that are not appropriate for the dataset as results, not failures**, as `calc.summary()` does (#232).
- **Messages about a dataset with no name say "the dataset" instead of "None"**, and `pyspi compute --quiet` also hides the progress bar (#233).

## 3.0.0 (2026-11-30)

A major overhaul.
The Java/JIDT dependency is gone, the `Calculator` API is simplified, and several long-standing correctness bugs are fixed.
**This release contains breaking changes**: see [Migrating from 2.x](#migrating-from-2x).

**Upgrading from 2.0.2 (the current PyPI release), at a glance:**

- Python **>= 3.11** (2.0.2: >= 3.8), numpy **>= 2** (2.0.2: `<2`), scikit-learn **>= 1.8**, pyEDM **>= 2.5** (2.0.2: `==1.15.2.0`), mne **>= 1.6** (2.0.2: `==0.23.0`), spectral-connectivity **>= 2.0** (2.0.2: unpinned).
  No Java, `jpype`, `cdt` or `torch`.
  See [Dependencies](#dependencies).
- The default `full` set goes from **285 SPIs (2.0.2) to 231**: 74 added, 128 removed, 22 renamed (identifier only), 135 unchanged by name.
  The exact lists are in [SPI set changes](#spi-set-changes) and [`docs/spi_changes_2.0.2_to_3.0.0.md`](docs/spi_changes_2.0.2_to_3.0.0.md).
  A change of name or value means results saved under 2.x cannot be joined to 3.0 by identifier without that table.
- The old `Calculator(subset=, configfile=, normalise=)` spellings still work, with a `DeprecationWarning`, until 4.0.
  Every `Calculator` argument after `dataset` is keyword-only, so a 2.x positional call raises `TypeError` rather than binding to other arguments.
  See [Breaking changes and deprecations](#breaking-changes-and-deprecations).
- Results tables written by 2.x (pickle) do not load; the directed spectral SPIs are transposed; many estimator values change (see [Changed](#changed) and "Further value changes").
- The license is **GPL-3.0-or-later** (2.0.2: GPL-3.0), agreed by the maintainer, Ben Fulcher.

### Removed: Java and JIDT

Every information-theoretic estimator is now pure NumPy.
`infodynamics.jar`, `jpype` and the JVM startup path are gone, so installing pyspi no longer requires a Java runtime.

The KSG, kernel, Gaussian and symbolic estimators follow JIDT 1.6.1 and are checked against it: hard-coded JIDT 1.6.1 outputs are asserted in the test suite, which needs no Java, for KSG MI and TE (with Theiler windows and auto-embedding), Gaussian MI and TE, kernel MI and TE, and symbolic TE.
They agree to 1e-12 (KSG), to the 1e-8 ridge (Gaussian), and exactly (kernel and symbolic, after the ln 2 conversion).
Values still differ from 2.0.2 where pyspi departs from JIDT's defaults on purpose: KSG breaks ties with a seeded jitter instead of JIDT's random dither, the kernel MI, TLMI and TE leave each point out of its own neighbour counts, and every estimator reports nats (see **Fixed** and **Changed**).

**Provenance and licence.**
The KSG, kernel, Gaussian and symbolic estimators follow, and were validated against, JIDT (Lizier, 2014; [github.com/jlizier/jidt](https://github.com/jlizier/jidt); GPL-3.0-or-later).
`pyspi/statistics/infotheory.py` carries that attribution and citation, and JIDT's copyright notice is retained in `pyspi/lib/LICENSE-jidt.txt` (listed in `license-files`, like the cdt notice).

### Breaking changes and deprecations

**Deprecated, not removed.** These 2.x spellings still work in 3.x with a `DeprecationWarning` and will be removed in 4.0:

- `subset="all"` becomes `config="full"`; other `subset` names are unchanged, and `config="all"` raises `ValueError` naming `config="full"`.
- `configfile=p` becomes `config=p`.
- `normalise=` becomes `zscore=`, on `Calculator`, `Data` and `CalculatorFrame`.
- The SPI class `GromovWasserstainTau` (misspelled) becomes `GromovWassersteinTau`, in Python and in YAML configs; the identifier `gwtau` and its values are unchanged.
- Passing both an old and a new form raises `TypeError`.

**Breaking, with no shim:**

- **Every `Calculator` argument after `dataset` is keyword-only.**
  2.x's positional order (`dataset, name, labels, subset, configfile, detrend, normalise`) does not match 3.0's arguments, so a positional call such as `Calculator(X, "name", None, "fast")` raises Python's `TypeError` for too many positional arguments; pass `name=`, `labels=`, `config=`, `detrend=` and `zscore=` as keywords.
  `Data` and `CalculatorFrame` keep their 2.x positional order.
- SPI constructors raise on parameters their estimator ignores. For example the symbolic and kernel TE calculators refuse `k_tau`, `l_history` and `l_tau`, so 2.x YAML files that set them now fail.
- `CorrelationFrame.get_pvalues()`, `compute_significant_values()` and `get_average_correlation(remove_insig=True)` raise `NotImplementedError` (the p-values were invalid; see Fixed).
- `Data` copies and freezes its input, and `Data.to_numpy()` is read-only.
- `utils.is_jpype_jvm_available` is removed, along with the other `utils` helpers in the migration table.
- `parse_bivariate` raises `ValueError` when `i` and `j` are ambiguous. In 2.x it constructed a `Warning` object and did nothing.
- Results tables written by pyspi < 3.0.0 (pickle) do not load; see Fixed.
- The label `unsigned` is gone: `signed` is a flag, carried by an SPI whose sign says which of two opposite relationships holds (zero meaning none), and a `strength` SPI without it is one-ended (higher meaning stronger, or lower with `inverted`).
  An `unsigned` in a config is dropped, and `filter_spis(["unsigned"])` raises `ValueError`.

**Behavior of the API itself.**

- **New since 2.0.2: parallel computation.** `Calculator.compute(n_jobs=...)` follows the joblib convention: `-1` is all cores, `-2` all but one, and `n_jobs=0` raises (`PYSPI_N_JOBS` sets the default). 2.0.2 had no `n_jobs`.
  A worker that dies (a segfault, or the OOM killer) costs only the SPI that killed it: the SPIs that finished or had not started when the pool broke are recovered (from their checkpoints when there are any, otherwise recomputed), each SPI that was running is run again alone, and only one that kills its worker by itself is reported as `worker died`.
  Recovery stops at the third broken pool in one run, and the SPIs still lost are then reported as `worker died`.
  A task that raises in a live worker (a checkpoint that cannot be written, say) is reported as `worker failed` and is not run again.
- `import pyspi` no longer replaces `sys.stdout`/`sys.stderr`. `Calculator(verbose=False)` no longer touches logging; `verbose=True` adds one handler, idempotently.
- The `OMP_NUM_THREADS` `setdefault` at import is removed. It ran after numpy had loaded, so it had no in-process effect, and it altered the environment of every importing program. Thread pinning for workers stays in `_parallel`.
- `Calculator.compute()` releases the statistic caches it built on the dataset when it finishes, so a Calculator kept after its run (in a `CalculatorFrame` or a list) no longer holds them; they grow as about M² (about 100 MiB at M=32, T=1000).
  Values are unchanged; a second `compute()` on the same Calculator rebuilds them.
- **New since 2.0.2: a command line.**
  `python -m pyspi compute` and a `pyspi` console command (2.0.2 had neither).
  The output directory, suffix and `n_jobs` are validated before computing, and `PYSPI_N_JOBS` is honoured.
  Failed SPIs and empty columns are reported on stderr, and the exit status is 1 whenever any SPI failed; `--allow-partial` exits 0 with the partial table written.
  SPIs that are not appropriate for the dataset are reported on stderr too, and do not make the exit status 1 unless no SPI has a value.

### Removed

- **Java and JIDT** (above): `infodynamics.jar`, `jpype1` and the JVM start-up path.
- **`cdt` and `torch`** (see Dependencies); `setup.py` and `requirements.txt` (packaging is `pyproject.toml` only); `pyspi/phiconf.yaml`; the 2.x config filenames (see the migration table); pickle and parquet output.
- **128 SPIs** from `full` (285 to 231, with 74 added): 30 duplicate, constant or degenerate, 63 carried by an SPI that stays bundled, 27 that track something other than coupling, and 8 other estimators.
  All but four can still be computed from a custom config.
  See [SPI set changes](#spi-set-changes).
- **Nine wavelet classes that were never in a bundled config**: `statistics.wavelet`'s `CoherenceMagnitude`, `CoherencePhase`, `ImaginaryCoherence`, `PhaseLockingValue`, `PairwisePhaseConsistency`, `PhaseLagIndex`, `weighted_PhaseLagIndex`, `DebiasedSquaredWeightedPhaseLagIndex` and `debiased_weighted_squared_PhaseLagIndex`.
  Their shared estimate used a wavelet about one sample wide and averaged the cross-spectrum over epochs only, of which pyspi passes one, so the coherency was exactly `1 + 0j` at every frequency and time whatever the data.
  The multitaper classes of the same names in `statistics.spectral` are unaffected, and the wavelet `PhaseSlopeIndex` has its own estimate.
  `WaveletCoherence` (see **Added**) is a separate, smoothed estimate.

### Fixed

**Results and their identity.**

- **Caches survived data mutation.**
  Statistics cache results on the `Data` instance, keyed by their own parameters; `set_data`, `add_process` and `remove_process` did not invalidate them, so cached statistics served the previous dataset's numbers.
  Every cache is now dropped on mutation, and `Data` copies and freezes its input.
- **Spectral caches ignored `fs`**, so two SPIs differing only in sampling rate could share a cached spectrum.
- **Equal parameters give equal SPI identifiers.**
  A numpy scalar names the same SPI as the equal Python number (`fmax=np.float64(0.25)` and `fmax=0.25` both give `_fmax-0-25`), and an integral float the same as the integer (`fs=1.0` and `fs=1` both give `_fs-1`), so a config built in Python and the same config in YAML share table columns and checkpoints.
  A float is rounded to 12 significant digits in the identifier, so a value computed in Python names the same SPI as the number written in YAML (`fmax=np.arange(0.1, 0.31, 0.1)[2]`, which is 0.30000000000000004, gives `_fmax-0-3`), and a float's identifier has a bounded length.
  Two values that agree to 12 significant digits name one SPI, so a config that holds both is refused as a duplicate when it is loaded.
  No bundled identifier changes.
- **Importing pyspi reseeded NumPy's global RNG** (`pyspi.lib.ids` called `np.random.seed(1717)` at import), overriding the caller's seed.
- **Process names** are coerced to `str` and must be unique; `Data(procnames=...)` was validated and then discarded, so custom names never reached the results table.
  `Data.add_process()` no longer creates a duplicate name.
- **`Data.add_process()` accepted non-finite values** (NaN or inf), which `Data` otherwise refuses, so a raw-array call such as `bivariate(x, y)` let them through in the second series.
  It now raises `ValueError` naming the process, as `set_data()` does.
- **A constant process** was refused with `zscore=True` under a misleading "non-finite values" error, and accepted with `zscore=False`, where many SPIs then gave it a number instead of NaN.
  `Data` now raises `ValueError` naming each constant process, including one that is exactly linear when `detrend=True`, whatever `zscore` is.
  `python -m pyspi compute` prints such input errors and exits 1, without a traceback.
- **`CalculatorFrame.compute()` accepted no arguments**; it now forwards to `Calculator.compute`.
  With `checkpoint_dir=d` each calculator checkpoints to its own subdirectory, `d/0`, `d/1`, ... by position in the frame, so a frame of several datasets checkpoints and resumes; one shared directory refused the second dataset as a different run.
  A frame's checkpoints written directly in `d` by an earlier 3.0 release candidate are not resumed.
- **`CorrelationFrame` reported invalid p-values.**
  It used each time series' length as the F-test sample size, but the observations are edges, and edges sharing a node are dependent.
  `get_pvalues()`, `compute_significant_values()` and `get_average_correlation(remove_insig=True)` now raise, directing users to a network-preserving permutation (QAP) analysis.
- **`CalculatorFrame` and `CorrelationFrame` bookkeeping.**
  `init_from_yaml` appended a dataset's name and labels before loading it, so after one failed entry every later dataset carried its predecessor's name and labels.
  `get_correlation_df(rmmin=True)` shifted the calculator's table in place; it now shifts a copy.
  `CorrelationFrame.ddf` averaged datasets that share a name, including several unnamed ones; unnamed datasets are now named by position (`dataset_0`, `dataset_1`, ...), and a name given to two datasets raises `ValueError`.
  The SPI-by-SPI correlation is computed as whole-matrix Spearman correlations (about 60x faster).
- **`get_correlation_df` took the absolute value of SPIs that are not signed**, which reversed or folded the order of a one-ended SPI with negative values (`softdtw*`, the differential entropies, `coint_aeg_tstat_*`).
  Two signed SPIs, or two that are not, are now correlated on their values, and a signed SPI against one that is not through its absolute value; the values of SPIs that are not signed are never transformed.
- **Loading and config errors that were silent or late.**
  A `.csv` dataset never loaded (`np.genfromtxt` was given `","` as its dtype); it now does.
  A config entry with an unknown key (for example `config:` for `configs:`) built the class with its default parameters, and a module or class named twice silently lost the first block; both now raise, and a bare `Class:` entry means the defaults.
- **Config files were read in the locale encoding.**
  Where that is not UTF-8 (Windows, or a Latin-1 locale), a custom config with a non-ASCII character garbled the text or failed to load.
  Config files, the configs `filter_spis` writes and the checkpoint files are read and written as UTF-8 on every platform.
- `pyspi/lib/ids/LICENSE.txt` was not shipped, despite MIT requiring it, and `LICENSE.txt` had been altered by a global find-and-replace ("technological *statistics*"); both are fixed.

**Orientation and sign.**

- **Directed spectral SPIs were transposed.**
  `SpectralGrangerCausality` (both methods), `DirectedCoherence`, `PartialDirectedCoherence`, `GeneralizedPartialDirectedCoherence`, `DirectedTransferFunction` and `DirectDirectedTransferFunction` reported `A[i, j]` as the influence *of j on i*, the opposite of every other directed SPI.
  pyspi's convention is **row = source, column = target**, and all directed SPIs now follow it.
  **Results computed with 2.x for these SPIs need transposing.**
  Undirected spectral SPIs are unaffected.
- **`ccm_*` was transposed.**
  pyEDM's `a:b` column is `a`'s shadow manifold predicting `b`, which is evidence that `b` drives `a`; it is now stored at `A[b, a]`.
- **`dcorrx_*`, `mgcx_*` and `coint_aeg_*` are transposed relative to 2.x**: the lagged distance measures follow the published definition with the source on the row, and `coint_aeg_*` regresses the column on the row (as `lmfit_*` does).
- **Cointegration `aeg` was forced to be symmetric.**
  The cache wrote each value to both `(i, j)` and `(j, i)`, so the reported value depended on process order; `aeg` is now `directed`.
- **Wavelet phase-slope index lost its direction.**
  pyspi filled the upper triangle of the backend's lower-triangular result without negating it, so `psi[i, j] == psi[j, i]`.
  The fill now happens per frequency, before the band statistic, so `mean` is antisymmetric.
  `fmin=0` also asked for an unbounded period; `fmin` is now resolved against the data-supported floor, and the cycle count is capped so the wavelet fits the signal.
- **Antisymmetric SPIs reported themselves as not signed.**
  `Calculator._rmmin` subtracts the minimum from every SPI that is not signed, which on an antisymmetric matrix destroys the lead/lag its sign carries.
  `phase`, `pli`, `wpli`, `psi` (multitaper and wavelet), `gd` and `ccm_*_diff` are now signed, and an SPI's merged label follows its `issigned()`.
  `CrossPairwiseDistance` had no `issigned`, so `_rmmin()` raised on any config containing it.
- **`IGCI` was misnamed and mislabelled.**
  It is Information-Geometric Causal *Inference*, so `InformationGeometricCausalInference` is the class name, with the old one kept as a deprecated alias; its score is exactly antisymmetric and is now signed.
  It is not in any bundled config.

**Estimators.**

- **`DirectedInfo` did not implement directed information.**
  It summed `H(Y^i)/i` minus the causal entropy, which measures the target's self-predictability: with an independent source it returned 0.007 at target autocorrelation 0 and 1.53 at 0.95.
  It now implements Massey's `sum_i [H(Y_i|Y^{i-1}) - H(Y_i|Y^{i-1},X^i)]`, which matches the closed form `0.5*ln(1+c^2)` on a Gaussian pair.
  `di_kraskov` estimates each term directly with the KSG/Frenzel-Pompe conditional-MI estimator, whose biases cancel by construction; the kernel and Kozachenko variants, composed from separately estimated entropies, are not bundled.
  `n` reaches the identifier of `DirectedInfo` and `CausalEntropy`.
- **KSG ties and scale.**
  KSG standardises each coordinate, as JIDT does, and breaks ties deterministically: in each series with a positive standard deviation, every repeated value gets Gaussian jitter of SD `1e-10 × std` from a fixed-seed generator (seeds: source 0, target 1, embedding selection 2), repeated until all values are distinct, as in pyhctsa.
  A series whose repeated values lie so far from zero that the jitter would span too few floating-point steps to act as random (an un-z-scored series with a large offset) is centred before it is jittered, so the offset does not change the estimate.
  Tie-free series are untouched and match JIDT 1.6.1 run without its dither to about 1e-15.
  Without this, tied data give confident nonzero MI on independent series, since every kth-neighbour radius is zero; every process of the bundled `forex` dataset is tied.
  The jitter is deterministic but depends on observation order; NaN, infinite and constant series raise.
  **Every `kraskov` SPI's values can change**: 2.x ran JIDT with its seeded random dither, which 3.0 does not reproduce.
- **KSG and kernel estimates the input cannot support are NaN, labelled not appropriate, with the cause recorded**: `k` too large for the effective sample, an auto-embedding search with no candidate it can score (candidates it cannot support are skipped), a kernel Theiler window that leaves no comparison points, and a kernel MI, TLMI or TE pair in which no sample has a neighbour within the kernel width (every joint box empty, as in short series).
  Negative Theiler windows raise.
- **Kozachenko entropy returned `-inf` on tied data** (a nearest neighbour at distance zero); it is now NaN, labelled not appropriate, with the cause recorded.
  So is a Kozachenko entropy of fewer than two observations, which have no nearest neighbour: `cce_kozachenko_n-5` needs T ≥ 6 and `xme_kozachenko_k<k>` needs T ≥ k + 2.
- **Gaussian estimates from too few samples returned values set by the ridge.**
  A Gaussian information-theoretic SPI whose aligned samples do not exceed the dimension of its largest covariance block (for example `xme_gaussian_k10` at T ≤ 20 or `di_gaussian_n-5` at T ≤ 15) is now NaN, labelled not appropriate, with the cause recorded.
  The Gaussian auto-embedding search skips candidates with no more aligned samples than dimensions, so auto-embedded Gaussian TE can change on short series.
- **Six measures advertised `kraskov` and ran Gaussian.**
  Joint, conditional, cross-map and causal entropy, directed information and stochastic interaction are composed from marginal entropies and have no KSG estimator; `estimator="kraskov"` is now refused for them.
- **`MutualInfo`, `TimeLaggedMutualInfo` and `TransferEntropy` returned NaN** for `estimator="kozachenko"`; they now raise `NotImplementedError` at construction (use `"kraskov"`).
- **KSG mutual information with a Theiler window was biased upward.**
  `mi_kraskov_*_DCE-*` and `tlmi_kraskov_*_DCE-*` take the `psi(N)` term over each point's window-reduced neighbour pool (JIDT keeps `psi(N)`); transfer entropy is unaffected.
- **Auto-embedding names its method.**
  `MAX_CORR_AIS` selects the destination and source embeddings independently, as JIDT 1.6.1 did, so the three bundled auto-embedding SPIs keep 2.0.2's values and are renamed to carry the method.
  `MAX_CORR_AIS_DEST_ONLY` selects the destination embedding and takes a fixed source embedding.
  The kernel and symbolic estimators, which have no active-information-storage criterion, refuse auto-embedding and its search bounds.
- **Symbolic and kernel transfer entropy accepted embedding parameters they ignore.**
  Symbolic TE applies one ordinal-pattern length to source and destination at unit delay (Staniek & Lehnertz 2008), yet `k_tau`, `l_history` and `l_tau` were accepted and written into the identifier.
  They are now refused, symbolic identifiers become `te_symbolic_k-<k>`, and `k_history=1`, whose single symbol gives an identically zero TE, is refused.
- **`dyn_corr_excl` named three Theiler windows with one identifier.**
  The suffix was a bare `_DCE`, so 5, 10 and `"AUTO"` collided; it is now `_DCE-<value>`, and the shipped SPIs are renamed `..._DCE` → `..._DCE-AUTO` (values unchanged).
- **`ccm_E-None_*` never inferred an embedding.**
  The dimension was read as `EmbedDimension(...).max()["E"]`, the largest candidate (10), so `ccm_E-None_*` equalled `ccm_E-10_*`.
  Selection is now `argmax(rho)`, ties to the smaller E, and **`ccm_E-None_*` values change**.
  The library sizes now run up to the largest library.
- **CCM runs serially inside pyEDM.**
  pyEDM 2.5 starts its pools with forkserver or spawn, which re-import the caller's `__main__`, so from a script without an `if __name__ == "__main__":` guard every `ccm_*` SPI came back as NaN.
  pyspi now calls pyEDM without its process pools (3.6x faster on a 7-process example); parallelism comes from `compute(n_jobs=...)`.
- **Spectral factorisation failures are reported.**
  Wilson's algorithm logs non-convergence through `logging` and returns the unconverged factor, so every Wilson-derived measure (`dcoh`, `dtf`, `ddtf`, `pdcoh`, `gpdcoh`, nonparametric `sgc`) reached the table silently.
  Every SPI that reads a factorisation that did not converge now warns, naming the ordered pairs (for nonparametric `sgc`, the number of pairs), and the Calculator attributes the warning to that SPI.
  The value is still returned; non-convergence is a warning, not an error.
- **Wilson's spectral factorisation starts from a square root of the zero-lag covariance.**
  spectral_connectivity (every release to 2.0.1, so pyspi 2.x as well) starts Wilson's iteration from the transposed Cholesky factor of the zero-lag covariance, which is not a square root of that covariance unless the two series are uncorrelated at lag zero.
  For a pair of slowly varying series with a long memory relative to the record and with correlated innovations, the iteration could then converge without a warning to a factor that is not minimum phase.
  Every value read from that factor was then wrong too, including the reported direction of flow.
  On the exact spectrum of such a pair, mean spectral GC was 0.145 from 0 to 1 and 0.034 from 1 to 0, where the true values are 0.022 and 0.
  pyspi now whitens each pair's spectrum by the upper-triangular square root of its zero-lag covariance before the backend factorises it, which gives the start spectral_connectivity adopted after 2.0.1 (its pull request 142).
  **The 12 bundled `dcoh_multitaper_*` and `sgc_nonparametric_*` SPIs change value**, as do the unbundled `dtf`, `ddtf`, `pdcoh` and `gpdcoh` classes: typical pairs move by about 1e-4, while slowly varying pairs, and pairs whose factorisation does not converge, move by more.
  Parametric `sgc_parametric_*` fits a VAR and does not change.
- **Group delay (`GroupDelay`) returned no finite value on any input**: the backend's one-sample coherence test takes the square root of a negative number.
  pyspi computes the standard one-sample test `(arctanh|C| − b)/sqrt(b)`, `b = 1/(2n − 2)` (Enochson & Goodman 1965; Bokil et al. 2007), applies Benjamini-Hochberg over the band, thins the longest significant run to one point per multitaper bandwidth, and fits the unwrapped phase against frequency.
  The delay is in samples (it was in seconds), and `rvalue` is `|r|`, undirected and not signed.
  It is not bundled (see [SPI set changes](#spi-set-changes)).
- **Coherence phase used linear statistics on wrapped angles.**
  `CoherencePhase` uses the circular mean `arg(mean(exp(i·phase)))` and builds the opposite orientation by negation; a resultant indistinguishable from zero, or an antipodal mean, gives NaN.
  `statistic="max"` is refused, since a maximum of wrapped angles depends on the branch cut.
  **The three `phase_multitaper_mean_*` values change.**
- **Spectral Granger causality ignored `fs`** in its parametric branch and mis-oriented its NaN mask, so an estimable cell could be blanked; no value changes at the shipped `fs=1`.
  Spectral GC is undefined at zero frequency, so a band given from `fmin=0` starts at `fs / 1e5`, and the identifier names that edge: at the shipped `fs=1` it is 1e-5, so eleven **`sgc_*_fmin-0_*` are renamed `sgc_*_fmin-1e-05_*`** (values unchanged).
  2.0.2's nonparametric method put the edge at 1e-5 in the units of `fs` whatever `fs` was, which at a small `fs` cut off part of the band; with the edge a fixed fraction of `fs`, rescaling `fs` and the band together leaves every value unchanged.
  On a series longer than 1e5 samples the nonparametric edge also leaves out the positive frequencies below `fs / 1e5` (10 of them at 1e6 samples).
  The default `fmin` is 0 (2.0.2: 1e-5), the same band at `fs=1`.
  Its default `fmax` was 0.5 whatever `fs` was, so at `fs=100` the default band was 0 to 0.5 Hz; it is now `fs / 2`, as for every other spectral SPI (no change at `fs=1`).
  An unknown `method` raises `ValueError`; any value other than `"nonparametric"` ran the parametric method.
  A cell with more than `nan_threshold` of its in-band frequencies NaN (or any, with `ignore_nan=False`) is not appropriate, with that fraction as the reason; 2.0.2 set it to NaN with a warning.
  An infinite in-band value (the parametric method's log ratio has no guard against a zero denominator) counts as missing, like NaN: it is left out of the band statistic, and past `nan_threshold` the cell is not appropriate, with that fraction as the reason; the cell was previously NaN with an Inf quality code and no reason.
- **Parametric spectral Granger causality (`sgc_parametric_*`) was fitted on an indefinite autocovariance.**
  The VAR is now fitted on the Yule-Walker autocovariance, which is positive semidefinite, the band uses the frequencies the model is evaluated at, and the automatic order search terminates.
- **Directed spectral measures used an open frequency band.**
  `dtf`, `dcoh`, `pdcoh`, `gpdcoh` and `ddtf` use the closed band their identifiers name, and `ddtf_*` uses the partial coherence in place of `sqrt(PDC)` (Korzeniewska et al. 2003).
- **Phase measures included 0 Hz and Nyquist**, where a real signal's cross-spectrum has no phase.
  `phase`, `icoh`, `plv`, `pli`, `wpli`, `dspli`, `dswpli`, `ppc` and `psi_multitaper_*` leave those bins out of the band; amplitude measures keep the closed band.
- **Frequency bands were not checked.**
  In 2.0.2 a band above `fs / 2`, with `fmin > fmax`, or holding no frequency of the series' grid gave NaN, or a value under an identifier that named a different band (`fmax=0.9` at `fs=1` gave the full-band value).
  Every multitaper and wavelet SPI, and spectral GC, now raises `ValueError` at construction unless `fs` is positive and finite and `0 <= fmin <= fmax <= fs / 2` (`fmin < fmax` for both `psi` classes), and the message says that the band is in the units of `fs`, which defaults to 1.
  A phase measure's band of zero width at 0 or `fs / 2`, which holds nothing but a real-valued bin at any length, is refused at construction too.
  A band with no frequency of the series' grid gives NaN when computed, labelled not appropriate, with the cause recorded in `Calculator.not_appropriate`; parametric `sgc`, whose grid does not depend on the series, refuses such a band with `ValueError` at construction.
  An unknown `statistic` raises `ValueError` rather than `NameError`.
  The README's *Frequency bands* section explains the units and how to give bands in Hz.
- **Spectral SPIs on a series too short for them are NaN, labelled not appropriate, with the cause recorded.**
  Parametric `sgc` fits an order `p` model only to a series of at least `max(20, 3p + 1)` observations: more observations than each equation has coefficients, and at least 20, below which the estimate does not separate coupled from uncoupled simulated pairs.
  So `sgc_parametric_*_order-None` and `sgc_parametric_*_order-1` are not appropriate below 20 observations and `sgc_parametric_*_order-20` below 61.
  Automatic order selection searches orders up to `min(max_order, (T - 1) // 3)` on `T` observations, and is not appropriate when BIC is still improving at the last of them.
  Multitaper `psi` needs a band at least two multitaper bandwidths wide, `T >= 4 NW fs / (fmax - fmin)`: at least 24 observations for `psi_multitaper_mean_fs-1_fmin-0_fmax-0-5` and 48 for the two half bands.
- **Spurious warnings from valid spectral SPIs.**
  The multitaper SPIs emitted numpy's "Mean of empty slice" on every call, from the NaN diagonal, and spectral GC warned that `fmin=0` was overridden.
  Neither warns now; for spectral GC `fmin=0` means a band from `fs / 1e5`, as its identifier states.
  Nor does an off-diagonal cell that is NaN at every in-band frequency (for example a spectral GC pair the backend returns as NaN): it is NaN, without numpy's "Mean of empty slice" or "All-NaN slice encountered".
  For spectral GC that cell is labelled not appropriate, with its reason; for the multitaper SPIs it is NaN with no reason.
- **Debiased squared PLI (`dspli_*`) was wrong where the cross-spectrum is real.**
  It is now the mean of taper-pair sign products (Vinck et al. 2011).
- **Cross-correlation (`CrossCorrelation`) was wrong four ways.**
  It mixed normalisations (a series against itself gave 1.11 at T = 10), correlated the raw series while dividing by demeaned ones, centred its lag window on lag +1, and set a significance band twice too wide that scaled with the lag window.
  It now uses the biased normalisation (zero lag is Pearson's r), demeaned series, a symmetric window and the amplitude cut `|r(l)| > 1.96/sqrt(T)`, which `sigonly` applies; this is not a significance test.
  `LagResolvedCorrelation` reads the same profile.
- **`softdtw_constraint-*` ignored its constraint** and equalled plain `softdtw`; the soft-DTW recursion is now restricted to its band.
- **`lcss_constraint-sakoe-chiba` and `lcss_constraint-itakura` were plain `lcss`**, because tslearn before 0.10 ignored `global_constraint` in `lcss` (tslearn #526).
  pyspi now computes constrained LCSS itself, with tslearn's band masks restricting which pairs may match but not where the recursion may pass (Vlachos et al. 2002); plain `lcss` still calls tslearn.
  **Both constrained values change**, by up to 0.4 for Sakoe-Chiba and 0.09 for Itakura.
- **`dtw_constraint-sakoe-chiba` is renamed `dtw_constraint-sakoe-chiba_radius-auto` and its values change.**
  2.x used tslearn's default radius of 1; the radius is now 10% of `T` or `1.5·√T`, whichever is smaller, with a floor of 10 and a cap of `T-1`, tunable with `PYSPI_DTW_SAKOE_LINEAR_FRAC`, `PYSPI_DTW_SAKOE_SQRT_COEFF` and `PYSPI_DTW_SAKOE_MIN_RADIUS`.
  Itakura-constrained DTW also applies the `sqrt(T)` normalisation on every path.
- **`hsic` and `hsic_biased` depended on the order of the two processes.**
  Each variable now gets its own median-heuristic kernel width, the median distance between its samples (Gretton et al. 2007).
- **`phi_Geo_*` stopped before its model was disconnected.**
  The solver now also requires the constraint to be met, and phi_G is evaluated at the block-diagonal projection (Oizumi et al. 2016).
- **`gwtau` left the start of the trajectory out of its distance vector** (Kravtsova et al. 2023); values change by the factor `sqrt((T - 1) / T)`.
- **Undefined values.**
  `cds` returned 0, its strongest evidence for `i -> j`, when undefined, and `anm`, `cds` and `xcorr_*` returned 0 or an arbitrary number for a pair with a constant series; all are now NaN.
  `prec_*` and `pcorr_*` reported a pseudo-inverse when the covariance estimate is singular; for `EmpiricalCovariance` and `MinCovDet` they are now NaN, labelled not appropriate, with the rank in the reason.
  A `GraphicalLasso` or `GraphicalLassoCV` fit on which scikit-learn's solver fails (`FloatingPointError`, as on strongly correlated processes) is still an error for every `cov_`, `prec_` and `pcorr_` SPI of that estimator, since the estimate exists and only the solver failed; the message now says so, and that another estimator may succeed.
- **Integer parameters** (`ConvergentCrossMapping(embedding_dimension=2.7)`, a fractional `max_tau`) were truncated after the identifier was built; they must now be integers.
- **SPI metadata (no value changes).**
  `InterDependenceScore` left `terms`, `pnorm` and `bandwidth` out of its identifier, and `SpectralGrangerCausality` left out `max_order` (when the order is selected), `ignore_nan` and `nan_threshold`, so two parameterisations could share a table column; non-default values are now appended (e.g. `ids_bw-0-25`), and every bundled identifier is unchanged.
  `IntegratedInformation` rejects an unknown `phitype`, a `normalization` other than 0 or 1 and a non-integer `delay` at construction.
  Smaller fixes: `Covariance`/`Precision` return a copy of the cached array; `SpearmanR` and `LaggedCorrelation(spearman)` handle a constant series in any position; `LaggedCorrelation.bivariate` returns NaN when either direction is undefined; `CrossmapEntropy` and `StochasticInteraction` reject non-positive `history_length`/`delay`; the wavelet PSI frequency floor is in Hz; spectral classes reject a `statistic` they cannot apply.

### Added: per-cell quality codes

Every cell of `calc.table` has a quality code saying what it is, in `calc.quality`: a `uint8` DataFrame with the same index and columns.
The design is shared with hctsa and pyhctsa, in a module (`pyspi/quality.py`) that the two packages keep identical: the value array holds a real, finite number or NaN, so it can be used directly, and the code says why a cell is NaN.
Codes 0-7 are hctsa's `TS_Quality` codes, so results can be compared code for code.
`pyspi.Quality` names them: `GOOD` (0), `ERROR` (1), `NAN` (2, undefined or not appropriate, and every diagonal cell), `INF` (3), `NEG_INF` (4), `COMPLEX` (5), and `NOT_COMPUTED` (255) for an SPI that has not run yet.
`pyspi.quality.quality_labels` and `quality_summary` turn codes into text and counts.

- **An Inf does not fail the whole SPI.**
  The finite cells are kept, the infinite cells are NaN with code `INF` or `NEG_INF`, and a warning gives the count.
  An SPI with no finite off-diagonal value is not appropriate or an error by the rule below.
- **Complex output is labelled, not truncated.**
  The raw output is classified before it is cast to float, so a cell with a non-zero imaginary part is NaN with code `COMPLEX`.
- **A failed pair is `ERROR`, not an anonymous NaN.**
  A pair that raises inside an SPI that otherwise succeeds (see "One undefined pair no longer voids an SPI" under Changed) is NaN with one warning, labelled `ERROR`, with its message in `calc.pair_errors` (`{spi: [(source, target, message), ...]}`).
  A pair whose input cannot support the estimate raises `pyspi.base.NotAppropriate` (a `ValueError`) and is labelled `NAN` instead, with its reason in `calc.pair_not_appropriate`, not in `calc.pair_errors`.
  `calc.errors` holds SPI-level failures only.
  An undirected SPI evaluates each pair once, as `(i, j)` with `i < j`, and mirrors it, so a failure is mirrored onto its lower cell and counted once in the warning; such an SPI raises when every pair fails, giving the estimator's message in `calc.errors`.
- An SPI that raises or returns the wrong shape is `ERROR` in every off-diagonal cell, with its message in `calc.errors`; an SPI that raises `NotAppropriate`, or whose every pair does, is `NAN` in every cell, with its reason in `calc.not_appropriate`.
  Such an SPI has not failed: it is absent from `calc.errors`, counted apart from the failed SPIs by `calc.summary()` (`n_not_appropriate`, `not_appropriate`), and resumed from a checkpoint rather than recomputed.
  An SPI that returns no finite value without raising keeps the codes of what it returned and is listed in `calc.not_appropriate` with the reason "the SPI returned no finite value and gave no reason"; if one of its pairs failed, it is in `calc.errors`.
  So, on a dataset of at least two processes, an SPI is in `calc.errors` only if a cell of it is coded `ERROR`, and in `calc.not_appropriate` only if none is.
- **Files and checkpoints keep the codes.**
  `.npz` files hold a `quality` array (`(n_spis, M, M)`, `uint8`), `pair_errors`, `not_appropriate` and `pair_not_appropriate`.
  `pyspi.load_results(path)` returns `Results(table, quality, errors, run_spec, pair_errors, not_appropriate, pair_not_appropriate)`; `load_table` keeps only its small metadata in `attrs`.
  Checkpoints store the codes in a `<spi>.quality` sidecar (and pair failures in `<spi>.pairs.json`).
- The summary printed after `compute()` counts the off-diagonal cells by code and lists each incomplete SPI with its counts, e.g. `one_infinite (1 Inf, 1 -Inf)`.

### Changed

- **`Calculator(subset=..., configfile=...)` collapsed into `config=`**, which accepts either a bundled name or a path to your own YAML.
- **`normalise=` renamed to `zscore=`** on `Calculator` and `Data`.
  Behaviour is unchanged (per-process z-score along time); the old name collided with `utils.normalise`, which was min-max, and with the per-SPI `normalise` arguments in `statistics/distance.py`.
- **Configs renamed and moved to `pyspi/configs/`.**
  The filename stem is the lookup key, so the cost-pruned sets are reachable by name.
- `load_dataset()` exposes only the three demo datasets (`forex`, `cml`, `standard_normal`); `available_datasets()` lists them.
- Per-SPI timings are printed after `compute()` (total and slowest five).
- **`Calculator.save()` and `pyspi.load_table()`** store results as `.npz`: the results in their natural `(n_spis, M, M)` shape plus names, each SPI's symmetry trait, the run spec, digest and errors, round-tripping exactly with nothing beyond numpy.
  Names are stored as `dtype='U'` and loaded with `allow_pickle=False`.
  `.csv` remains as a one-way human-readable export.
- **Dropped pickle and parquet output.**
  Pickle is version-fragile and executes arbitrary code on load, which is wrong for an archival scientific artifact, and parquet bought nothing over `.npz` for a dense float tensor while costing a ~40 MB pyarrow dependency.
- A config that keeps only part of a shared-cache group warns, since the cache is built regardless and the remaining members are close to free.
- `JIDTBase` is renamed `InfoTheoryBase`; config files are unaffected.
- **Every information-theoretic measure reports nats.**
  In 2.x the kernel and symbolic calculators reported bits while the Gaussian, KSG and Kozachenko ones reported nats (JIDT's split), so magnitudes on either side of that boundary differed by a factor of ln 2.
  Correlations between columns are unaffected; divide by ln 2 for the JIDT-comparable value.
  **All `kernel` and `symbolic` SPI values change by that factor.**
- **Kernel MI, time-lagged MI and TE exclude the point itself from its neighbour counts**, as the KSG estimators do: a leave-one-out density estimate (JIDT's `DYN_CORR_EXCL = 1`; JIDT's default counts the point itself).
  Counting it adds 1 to every count, which inflates the estimate most where counts are small.
  Kernel TE also scales the destination's next value like its past, as JIDT does.
  **`mi_kernel_*`, `tlmi_kernel_*` and `te_kernel_*` change value.**
  The kernel entropies, and the measures composed from them (`je`, `ce`, `si`, `xme`, `cce`), still count the point itself: a leave-one-out box-kernel entropy is infinite wherever a point's box is otherwise empty.
- **One singularity policy for every Gaussian quantity.**
  Each variable is treated as observed with independent noise of variance `1e-8 ×` its own variance (a deterministic analogue of JIDT's `NOISE_LEVEL_TO_ADD`), through one shared log-determinant, in MI, TLMI, entropy, joint and conditional entropy, TE and AIS.
  Gaussian MI acquires a bias of `ridge·r²/(1−r²)`: 5.6e-9 at ρ=0.6.
- **The AUTO Theiler window (`dyn_corr_excl="AUTO"`) is capped at `N // 10`** (hctsa's rule), so it can no longer approach the series length.
- **One undefined pair no longer voids an SPI.**
  A pair whose estimate raises is NaN while the other pairs keep their values.
  Its reason is in `calc.pair_not_appropriate` when the data cannot support the estimate (e.g., tied values for a Kozachenko-Leonenko entropy), and its message is in `calc.pair_errors` otherwise.
- **Input that cannot support an estimate is NaN, labelled not appropriate, with the reason in `calc.not_appropriate` or `calc.pair_not_appropriate`.**
  This covers refusals driven by the data (a series too short for a lag, order, embedding or window, ties, collinear series, no amplitude in a band) in the information-theoretic SPIs, `lagcorr_*`, `ccm_*`, `lccm_*`, `nli_*`, `liang_*`, `cgc_*`, the conditional spectral SPIs (`cpdc_*`, `cgpdc_*`, `cddtf_*`, `pcohmag_*`), `pac_*`, `edge_*`, `cds`, `es_*`, `tailasym_*`, `xi_*`, `mgc`, `dcorrx_*`, `mgcx_*`, `coint_*` and the multitaper spectral SPIs.
  `ccm_E-None_*` and `lccm_E-None_*` are not appropriate for a series of fewer than 41 observations, too few for their search over E = 1 to 10 (2.0.2 failed inside pyEDM for the shortest of these).
  A pair of linearly dependent series, such as a series and a scaled and shifted copy of it, is not appropriate for `sgc_*`, `dcoh_*` (and the other Wilson-derived `dtf`, `ddtf`, `pdcoh` and `gpdcoh` classes) and `coint_johansen_*`, and the other pairs keep their values.
  The test is on the covariance each estimator inverts or factorises, scaled to unit diagonal: the pair is refused when its smallest/largest eigenvalue is at most 1e-12, or at most the rounding error of the computation that produced it (`eps` times its condition number), which includes an indefinite matrix.
  That covariance is the zero-lag covariance of the multitaper spectrum for nonparametric `sgc` and the Wilson-derived SPIs, the Yule-Walker equations and the fitted innovation covariance for parametric `sgc` (its BIC search selects among the orders below the first that cannot be fitted, and refuses only when order 1 cannot), and the two residual covariances the test inverts for `coint_johansen_*`, which also refuses a pair for which statsmodels finds one singular or whose test eigenvalues are not all in [0, 1) (a negative or non-finite statistic).
  So a series and a nearly exact copy are refused too where the estimate would be set by rounding error; the check bounds that error from above, so near the boundary it is conservative by a small factor.
  `coint_aeg_*` refuses an orientation whose regression fits exactly to rounding level (a residual RMS at most 1e-12 of the regressed series'), where statsmodels warns of collinearity and returns a t-statistic of `-inf`, which was stored as NaN with no reason.
  statsmodels returns `-inf` without computing the statistic whenever the regression's R^2 is within 100 sqrt(eps) of 1, so a near-collinear orientation whose residual is above rounding level is a pair error, in `calc.pair_errors`, whose message says the library declined to compute it.
  A copy delayed by one sample is not refused by `sgc_*` or `dcoh_*`, whose values for it are finite estimates of an infinite quantity, and is refused by six of the eight bundled `coint_johansen_*` SPIs: with `det_order=1` and `k_ar_diff=1` each series is detrended separately, which leaves a residual between the copy and the lagged original, and the test returns a finite statistic.
  2.0.2 had no such check: parametric `sgc` caught the `LinAlgError` of a dependent pair as a `ValueError` and returned NaN for every pair, or, where rounding let the fit through, values set by rounding error; `coint_johansen_*` raised `LinAlgError`, which set the whole SPI to NaN.
  Each SPI in the list above checks its own requirement before it runs; at the bundled parameters the requirements are as follows.
  `cds` needs two bins of the cause holding more than 12 samples, so T ≥ 26, and is checked per pair.
  `es_*` needs two events in each series, so T ≥ 22 at quantile 0.95 and T ≥ 12 at 0.9, and is checked per pair.
  `tailasym_*` needs `floor((1 - u) T) ≥ 1` samples in each tail, so T ≥ 20 at u = 0.95 and T ≥ 10 at 0.9, and, per pair, a tail that ties do not leave empty.
  `ccm_E-1_convergence` and `ccm_E-10_convergence` compare two library sizes, so need T ≥ 22 and T ≥ 41.
  `di_kraskov_NN-4_n-5` needs T ≥ 10, and `te_symbolic_k-3` needs T ≥ 4.
  `dcorrx_maxlag-<L>` needs T ≥ L + 4, since with 3 samples the U-centred distance matrices vanish, and `mgcx_maxlag-<L>` needs T ≥ L + 5 for MGC.
  `pac_*` needs T > 27, the band-pass filter's pad length, and `pac_mi_*` also needs `n_bins` retained samples (T ≥ 34 at 18 bins).
  `coint_johansen_*_ardiff-<k>` needs T ≥ k + 2, and `coint_aeg_*_maxlag-<L>` needs T ≥ 2 (L + 1).
  `phi_*_t-1_*` needs T ≥ 6, more aligned samples than the 4 dimensions of the pair's past and present.
  `mgc` needs T ≥ 5.
  `xi_tau-<tau>` needs T ≥ tau + 2 and, per pair, a target that is not constant after the lag.
  The multitaper spectral SPIs need at least as many samples as tapers, `floor(2 NW - 1)`, so T ≥ 5 at the default NW = 3.
  For `es_*` and `tailasym_*`, ties (as in integer data) that leave too few samples above the quantile or none in a tail have a reason of their own.
- **`gpfit_*` is the leave-one-out mean squared error** of the fitted Gaussian process (Rasmussen & Williams 2006, eq. 5.12), not the in-sample error, which the RBF fit can drive to zero on unrelated pairs.
- **`gpfit_DotProduct` is fitted in O(T).**
  Its kernel matrix is a multiple of the identity plus a rank-2 term, so pyspi maximises the same marginal likelihood as scikit-learn's `GaussianProcessRegressor` (same start, bounds and L-BFGS-B call) from a thin QR of the predictor, without forming the T x T matrix.
  A pair takes 1.8 ms instead of 111 ms at T = 250, 1.9 ms instead of 1.77 s at T = 1000, and 2.1 ms instead of 12.1 s at T = 2000.
  **Values change.**
  On z-scored data (the default), most pairs agree with scikit-learn's fit to about 1e-12 relative, and pairs that it fits almost exactly (a series and its copy, an exact linear pair) by up to about 1e-6 relative on values near zero.
  Without z-scoring, on badly scaled data, values differ by up to about 10%, and pairs on which scikit-learn's Cholesky factorisation fails have a value.
  There the closed form is the more accurate: checked in exact rational arithmetic, its value is the leave-one-out error at the parameters it fits, and those parameters reach a marginal likelihood at least as high as scikit-learn's.
- **`gpfit_RBF` is fitted with a cheaper likelihood gradient.**
  The fit is scikit-learn's (same kernel matrix, Cholesky factor, likelihood, start, bounds and L-BFGS-B call) with a cheaper gradient: `K^-1` from LAPACK `potri` instead of two triangular solves against the identity, and no (T, T, 3) gradient tensor.
  A pair takes 9.2 ms instead of 20.4 ms at T = 100, 1.57 s instead of 3.12 s at T = 1000, and 8.6 s instead of 18.6 s at T = 2000.
  **Values change slightly**, since the gradient differs from scikit-learn's in the last bits.
  Most pairs agree with scikit-learn's fit to about 1e-12 relative, and near-interpolating pairs (such as a series and its copy), whose likelihood is flat near its optimum, by up to about 5e-5 relative.
  The drift baselines of `gpfit_DotProduct` and `gpfit_RBF` are regenerated.
- **`dcorr`, `dcorr_biased` and `dcorrx_*` use an O(T log T) algorithm from 800 samples.**
  From 800 samples, where it becomes the faster of the two, `dcorr`, `dcorr_biased` and each lagged term of `dcorrx` use hyppo's O(T log T) algorithm for scalar samples (Chaudhuri & Hu 2019) instead of the T x T matrices, with O(T) memory.
  At M=16, `dcorr` takes 0.17 s instead of 0.52 s at T=1000 and 0.81 s instead of 40.1 s at T=4000, and `dcorrx_maxlag-10` takes 3.7 s instead of 9.2 s at T=1000 and 17.8 s instead of 760 s at T=4000.
  Each series is first shifted to a median of zero, which leaves distance correlation unchanged and keeps the algorithm accurate on data far from zero.
  On z-scored data the values differ from those of the T x T matrices by rounding only, not bit for bit: in tests by at most 2.3e-12 for `dcorr` and `dcorrx`, and 1.3e-10 for `dcorr_biased` on sparse binary series, where the square root enlarges the rounding error of a value near zero.
  Shorter series are unchanged.
- **`Barycenter` gains `statistic="corr"`**, `2 mean(b^2) / mean_energy - 1`: Pearson's r for the Euclidean barycenter and an alignment-adjusted correlation for the DTW geometries.
  `bary_dtw_corr` and `bary_softdtw_corr` replace the `mean` SPIs, since the barycenter of two zero-mean series has mean close to zero.
- **Multitaper phase slope index follows Nolte et al. (2008), applies its band, and gains power with the length of the series.**
  `psi_multitaper_mean_*` is `Im sum_k conj(C_k) C_{k+1}` over neighbouring groups of in-band frequencies, where `C_k` is the coherency of group `k`'s mean cross- and auto-spectra.
  The groups have a target width of `0.4 fs / sqrt(T)` for a series of `T` observations, never less than one multitaper bandwidth `2 NW fs / T`; the band is cut at fixed frequencies into `K` and `K + 1` equal groups, `K = floor(band width / target)`, and the two sums are weighted by the fractional part, so the value changes continuously with `T`.
  Each group averages about `0.4 sqrt(T)` frequency bins, so the spread of the index between independent series falls as `T` grows, and the index of a short lag approaches the band integral of the coherence-weighted phase slope.
  The sign is right for lags below about `1.25 sqrt(T)` samples (19 at `T = 250`, 39 at 1000, 79 at 4000, 158 at 16000; `T / 12` below 225 observations).
  **Between that limit and twice it the index has the opposite sign**, so a process that leads by such a lag reads as following; beyond twice the limit the index is small and its sign alternates.
  The new `resolution` parameter fixes the target width in the units of `fs` (the sign is then right below about `fs / (2 resolution)` samples) and is appended to the identifier as `_res-<value>`, with dots written as dashes; the default, `None`, adds nothing.
  2.x took spectral-connectivity's sum over all pairs of thinned frequencies, which is not the published index, and its band variants all returned the full-band value.
  It stays unnormalised (the published jackknife needs epochs).
  **The three `psi_multitaper_mean_*` values change.**
- **No SPI reads the global NumPy RNG.**
  tslearn's subgradient barycenter took its update order from the global stream, and `MinCovDet` and `EllipticEnvelope` search from random subsets of the observations, so their values changed with the caller's seed and with which SPIs ran earlier.
  Each fit now uses its own fixed-seed generator, so a value is a function of the data alone.
  spectral_connectivity starts Wilson's factorisation from a random matrix drawn from the global stream when its Cholesky start fails, as it can for a pair of nearly identical series; pyspi refuses such a pair as linearly dependent before the backend reaches it, so nonparametric `sgc_*` and `dcoh_*` never take that path.
  **`cov_MinCovDet` changes value**, by about the estimator's own run-to-run spread, as do the `sgddtw` barycenter SPIs, which are not bundled.
- **scikit-learn >= 1.8 changes some covariance values.**
  scikit-learn 1.8 added the Croux-Haesbroeck consistency correction to `MinCovDet`/`EllipticEnvelope` (scikit-learn #32117), which cannot be switched off, so their covariance, precision and partial-correlation SPIs differ from 2.0.x.
  `GraphicalLasso` converges at `tol=enet_tol=1e-8`, so the value no longer tracks the solver path, which scikit-learn 1.8 also changed (#31987, #31906); values move by at most 1e-4 and agree across scikit-learn versions to about 1e-9.
- **`anm` pins its Gaussian-process kernel** to a fixed `ConstantKernel(1.0)*RBF(1.0)` with no optimiser, where it had relied on scikit-learn's default, which in 1.9 became an optimised kernel and shifted values by up to 7.6.
  Values are unchanged under scikit-learn <= 1.8.
  The kernel matrix is ill-conditioned, so `anm` varies by about 1e-4 relative across platforms.
- **`anm` standardises both series itself when the data are not z-scored** (`zscore=False`), with ddof=1 as `Data` does, so it no longer depends on their units.
  cdt also standardises both series, with ddof=0.
  The kernel's length scale is fixed, so on raw data rescaling the cause could reverse the inferred direction (on a cubic pair, scaling x by 1000 moved x -> y from 0.24 to 12.0, against 5.4 for y -> x), and an effect far from zero swamped the residual with rounding error.
  Values with the default `zscore=True` are unchanged; values with `zscore=False` change, and match those with `zscore=True` up to rounding.
  A pair whose cause or effect has a NaN or Inf is NaN.
- **`ccm_*` and `lccm_*` share tied neighbours, and find simplex neighbours without a KD-tree per random library.**
  Library points tied with a point's k-th nearest neighbour share the remaining neighbour places: with j library points strictly nearer and m tied, each tied point is weighted by (k - j)/m, which makes the prediction the mean of the simplex prediction over every way of breaking the tie.
  So a value does not depend on the order in which the library is stored, the sign of the series or z-scoring.
  This is the tie rule of cppEDM, which pyEDM 1.x used; pyEDM 2.5 takes whichever tied point its KD-tree returns.
  Without tied distances every `ccm_*` and `lccm_*` value agrees with a KD-tree search per random library (pyEDM 2.5's CCM) to rounding, below 1e-15 on z-scored data, and `lccm_E-None_k-5_tp` is identical.
  **With tied distances (integer, count or coarsely rounded data) values change.**
  At M=8, T=1000 on data with 16 levels, `ccm_E-1_mean` changes by up to 0.19, `ccm_E-1_convergence` by up to 0.31, `ccm_E-None_*` by up to 0.12, `lccm_E-None_k-5_skill` by up to 0.10, `lccm_E-None_k-5_tp` by up to 10 lags and `ccm_E-10_*` by under 0.01; on two-valued data `ccm_E-1_convergence` changes by up to 0.44.
  If you computed `ccm_*` or `lccm_*` on data with tied values using the release candidate 3.0.0rc1, recompute those SPIs, since a checkpoint holding them resumes with the earlier values.
  Each library variable's nearest points are tabulated once; a random library's k nearest members are read off that table, or found by a pass over a small library, in a numba kernel that also forms the predictions and correlations.
  On continuous data the eleven `ccm_*` and `lccm_*` SPIs of `full` together take 21.7 s instead of 187 s at M=8, T=1000.
  On tied data `ccm_E-1_*` is slower: 3.12 s instead of 1.64 s for one library variable and three targets at T=1000 on data with 16 levels.
- **Labels describe each SPI as computed.**
  The labels a bundled config writes for an SPI agree with the SPI: its sign with `issigned()`, its directedness with the class trait, and its linearity with the class where the class sets one; where these vary by variant (`lagcorr_*`, `coint_*`, `es_*`, `pec_*`), the labels are set per config entry.
  When a config's labels are merged with a class's, the class's directedness trait, its `linear`/`nonlinear`, its `issigned()` and its `timing` or `profile` win, and any remaining contradictory pair raises.
  2.0.2 applied only the class labels, not those in its config files.
  An SPI is `signed` when zero means no relationship (or no lead) and the sign says which of two opposite relationships holds, so that its absolute value measures the size of the effect (a covariance, or a lead/lag); every other SPI carries no sign label, whatever values it takes (`softdtw*`, the differential entropies and `coint_aeg_tstat_*` can be negative).
  A new group of labels says what each SPI's value is, and every SPI carries exactly one of them: `strength` for how strongly the pair depends (220 of the 231 SPIs of `full`), `timing` for an offset (`lagcorr_lag_*`, `lccm_*_tp`, `phase_multitaper_*`) or `profile` for how the dependence is distributed (`edge_*`, `tailasym_*`); an SPI for which neither its class nor its config declares one of the last two is labelled `strength` when its config is loaded, and two of the three on one SPI are refused.
  A `strength` is one-ended, higher meaning stronger, unless it is `signed` (its absolute value is the strength) or `inverted`, a new flag for a one-ended `strength` on which lower means stronger (the distances `dtw*`, `softdtw*`, `pdist_*` and `xpdist_*`, the entropies `je_*`, `ce_*`, `cce_*` and `xme_*`, `coint_aeg_tstat_*`, `anm`, `cds`, `reci` and `gpfit_*`); `inverted` goes only with `strength` and never with `signed`, and a config that combines them otherwise is refused.
  Labels that differ from 2.0.2's: the Kozachenko SPIs, `anm` and the rank correlations `SpearmanR` and `KendallTau` (which capture monotone, not only linear, dependence) are `nonlinear`; `gpfit_DotProduct` and `Cointegration` are `linear`; `coint_aeg_*` is `directed`; `ccm_*` other than `ccm_*_diff` is not signed; `hhg` is `undirected`; `phase`, `pli`, `wpli` and `psi` are `antisymmetric` and signed; `pec`, `pec_orth`, `pec_log` and `pec_orth_log` are signed; and the spectral SPIs that had no linearity label are `linear`, as is `psi_multitaper_*` (2.0.2: `linear/nonlinear`).
  Every SPI carries exactly one label from each group in `CONTRIBUTING.md`, spelled as there, including one module label (`M01`-`M14`, or `MXX` for one not assigned to a module): `psi_wavelet_*` and `wtc_*` are `frequency-dependent` (2.0.2's wavelet PSI was `time/frequency dependent`), and `pdist_*` and `ids` are `bivariate` and `contemporaneous`.
  `filter_spis` matches on the labels each SPI carries after merging, not on the raw YAML family labels, so per-variant traits are found and a matching family no longer selects all of its configs.
- **Conventions stated in the class docstrings:** `gc_gaussian_*` is half of Geweke's Granger causality; `xcorr_*_max` is the largest signed value; lower is stronger evidence for `anm`, `cds` and `reci`, higher for `ccm` and `igci`; `ccm_E-None_*` uses the larger of the pair's two embedding dimensions; `softdtw*` is the raw soft-DTW cost (it can be negative), named "Soft dynamic time warping"; `cohmag` is the magnitude-squared coherence.
- **Every SPI class has a docstring in one layout, shared with pyhctsa**: a summary line, what is computed with its direction and sign, a `References` section and a `Parameters` section with defaults.
  `Calculator`, `CalculatorFrame`, `CorrelationFrame`, `Data`, `load_table`, `load_results` and the functions in `pyspi.utils` have `Parameters` and `Returns` sections.
  Antisymmetric SPIs state their sign convention (`A[i, j] = -A[j, i]`; positive means the row leads).

**Faster, with identical values.**

- **Distance correlation and the Kraskov estimators.**
  `dcorr` and `dcorr_biased` evaluate only the retained order of each pair (2.0x at M=8, T=5000).
  Kraskov MI, time-lagged MI and transfer entropy count marginal neighbours with one batched tree query, less the temporally excluded neighbours, in O(N) memory (3-10x at T=5000, more with `dyn_corr_excl`).
- **`je_*` and `ce_*` of one estimator run in one parallel task.**
  `ce_*` reads the joint entropy `je_*` caches on the data, so under `compute(n_jobs > 1)` each pair's joint entropy is built once.
- **The five directed spectral measures share one spectral factorisation per pair.**
  `dtf`, `dcoh`, `pdcoh`, `gpdcoh` and `ddtf` are all read off the Wilson minimum-phase factor of a pair's cross-spectrum, which is now computed once per ordered pair, and the five classes form one scheduling task.
  7.6x faster on those measures (184 s to 24 s at M=40, T=1000), with about 40% less memory held per pair.
- **`mgc` and `mgcx_*` compute each series' share of the MGC map once.**
  scipy's MGC, which hyppo calls, ranks and centres both distance matrices and builds three local covariance maps for every pair, of which only one depends on the pair.
  pyspi keeps each series' ranks, centring and local variances (per lag for `mgcx_*`, within the 2 GiB cache of the distance-correlation family below) and calls scipy's own steps for the rest; values are bit-identical to hyppo's.
  At M=16, `mgc` is 6.1x faster at T=500, 5.4x at T=1000 and 2.6x at T=2000 (94.9 s to 36.7 s).
  These figures are with a 256 MiB cache; the default 2 GiB cache is faster again on long series, as given below.
  `mgcx_maxlag-10` is 3.7x faster at M=16, T=1000 (470 s to 127 s).
- **Itakura-constrained DTW.**
  pyspi builds tslearn's Itakura mask with NumPy and runs tslearn's recursion over each row's admitted columns only, in a numba kernel cached on disk; values are bit-identical to tslearn's.
  At M=16, T=800 the SPI takes 0.05 s instead of 0.23 s, and 0.14 s instead of 1.8 s in a new process.
  `lcss_constraint-itakura` uses the same mask.
- **Constrained LCSS.**
  `lcss_constraint-sakoe-chiba` and `lcss_constraint-itakura` run the LCSS recursion over each row's band only, in a numba kernel cached on disk, with O(T) memory instead of a T x T match matrix; values are bit-identical.
  At M=16, `lcss_constraint-sakoe-chiba` takes 0.003 s instead of 1.4-2.4 s at T=1000, and 0.008 s instead of about 15 s at T=4000.
  `lcss_constraint-itakura` takes 0.12 s instead of 1.7-2.6 s at T=1000, and 1.9 s instead of about 18 s at T=4000.
- **Constrained soft-DTW.**
  `softdtw_constraint-sakoe-chiba` and `softdtw_constraint-itakura` run tslearn's soft-DTW recursion over each row's admitted columns only, in a numba kernel cached on disk, without tslearn's T x T mask and cost matrix; values are bit-identical to tslearn's.
  A series with several replications is passed to tslearn.
  At M=16, Sakoe-Chiba takes 0.015 s instead of 0.47 s at T=1000, and 0.058 s instead of 2.9-8.5 s at T=4000.
  Itakura takes 2.00 s instead of 2.64 s at T=1000, and 31.8 s instead of about 36-42 s at T=4000: its cost is the soft minimum over the band, which tslearn already evaluated only inside the band.
- **The distance-correlation family centres each series once.**
  `dcorr`, `hsic` and `dcorrx` share each series' centred distance matrix (one per lag for `dcorrx`) across its pairs, and `hhg`, `mgc` and `mgcx_*` share their per-series parts in the same cache.
  From 800 samples `dcorr`, `dcorr_biased` and `dcorrx_*` build no T x T matrices, so the cache matters for them only on shorter series.
  The cache holds at most 2 GiB per SPI, per worker process (for `dcorrx_*` and `mgcx_*`, per lag), and the memory is released when the SPI returns.
  With `n_jobs` workers running these SPIs at once, the total can reach `n_jobs` times the cap: `hsic`, `hsic_biased`, `hhg`, `mgc` and `mgcx_maxlag-1` at M=16, T=4000 with 5 workers peak at 11.6 GB in total, against 6.1 GB with a 256 MiB cap.
  The environment variable `PYSPI_DCORR_CACHE_BYTES` (a whole number of bytes) changes the cap.
  2 GiB holds every series of `hsic` and `hhg` at M=16, T=4000, so each is prepared once; a larger dataset prepares some series more than once rather than holding more.
  Against a 256 MiB cap, in one process on one core, `hsic` takes 14.3 s instead of 319.6 s, `hsic_biased` 20.7 s instead of 212.3 s and `hhg` 163.3 s instead of 408.6 s at M=16, T=4000, and `mgc` 18.7 s instead of 34.1 s at M=16, T=2000.
  At T=800, `hsic` is 11x faster.
  pyspi applies hyppo's final step itself, with the same values as hyppo 0.5.2.
- `corr_kendall_*` (2.2x); `si_*`, `mi_kernel_*` and `xme_*` cache per-process entropies (2-3.7x); the directed spectral measures cache their tapers (1.6x); `ccm_*` (6-7x) and `anm` (6.9x) share each cause's work across its targets.
- **Undirected SPIs evaluate each unordered pair once** and mirror the value and any failure (`phi_*` 1.9x faster).
  For the distance SPIs among them (`hsic*`, `hhg`, `dcorr*`, `mgc`, `lcss*`, `softdtw*`, `gwtau`), a pair that raises is NaN with a warning, as for every other SPI, instead of failing the SPI.
  A direct `bivariate(data, i=i, j=j)` call with `i < j` on a fresh `Data` can differ in the last bit for `xcorr_*`, `je_*` and `ce_*`.
- **`hhg` in O(T^2 log T), ranking each series once.**
  The statistic is computed from row-wise ranks and 2-D dominance counts instead of hyppo's O(T^3) loop (about 9x), with values bit-identical to hyppo's.
  The ranks of each series' distance matrix are computed once for all its pairs and the dominance counts run in a numba kernel, a further 5.8x, 7.9x and 7.8x in CPU time at M=16 and T=500, 1000 and 2000 (72.8 s to 9.2 s at T=1000), and 3.8x, 4.1x and 3.2x at M=4.
  The cached ranks share the 2 GiB cache of the distance-correlation family above, or hold two series' ranks (16 T^2 bytes) when that is more.

### Added

- **74 new SPIs in `full`**, by family (the `fast` and `sonnet` sets that bundle them in brackets; the `benchmarked_p*` sets are ranked by cost over all of `full`, see [`bench/README.md`](bench/README.md)):
  - **`LagResolvedCorrelation`** (13): directed, lag-resolved cross-correlation `r_{i->j}(tau) = corr(x_i[t], x_j[t + tau])` over `L = min(max_lag, T // 4)` lags each way (Box et al. 2015; Mitra et al. 2014).
    `lagcorr_{lag,peak,asym}_L-{None,10}` give the signed lag of the largest `|r|` (antisymmetric), the signed `r` at that lag (undirected) and the lead/lag asymmetry `(S_{i->j} - S_{j->i}) / (S_{i->j} + S_{j->i})` (antisymmetric); `lagcorr_onesided_tau-{1,2,3,5,10,1e}_L-None` is the directed `r_{i->j}(tau)` at one lag shared by both directions of a pair (`1e` from the series' 1/e autocorrelation lengths); `lagcorr_onesidedpeak_L-None` is the largest lead `|r|` within the sum of those lengths.
    They replace the bundled `xcorr_*` (`lag`, `peak`, `asym` and `onesided_tau-1` at `L-None` in `fast`).
  - **Conditional VAR measures** (15), from one OLS VAR of all processes, so an indirect link or a common driver gives about 0: conditional Granger causality `cgc_p-{1,2,bic}` (Geweke 1984; Barnett & Seth 2014; on Geweke's scale, twice that of `gc_gaussian_*`), and `cpdc`, `cgpdc`, `cddtf` and `pcohmag` (partial directed coherence, generalised PDC, direct DTF and squared partial coherence) at `order=bic` over [0, 0.5], [0, 0.25] and [0.25, 0.5] cycles per sample (`cgc_p-bic`, `cpdc_p-bic_mean_fmin-0_fmax-0-5` and `pcohmag_p-bic_mean_fmin-0_fmax-0-5` in `fast`).
  - **`PartialCorrelation`** (6): `pcorr_<estimator>`, `-P_ij / sqrt(P_ii P_jj)` from the precision matrix of each bundled covariance estimator (`EmpiricalCovariance`, `GraphicalLasso`, `LedoitWolf`, `MinCovDet`, `OAS`, `ShrunkCovariance`), the correlation of `x_i` and `x_j` conditional on all other processes (Marrelec et al. 2006; Smith et al. 2011) (`EmpiricalCovariance` and `LedoitWolf` in `fast`).
  - **`NonlinearInterdependence`** (4): `nli_{L,N,H}_m-5_tau-1_k-5` and `nli_L_m-3_tau-1_k-5`, how well close delay vectors of the column process map onto close delay vectors of the row process (Arnhold et al. 1999; Quian Quiroga et al. 2002; Chicharro & Andrzejak 2009); only the asymmetry `A[i, j] - A[j, i]` indicates direction (`nli_L_m-5_tau-1_k-5` in `fast`).
  - **`LiangInformationFlow`** (4): `liang_{rate,norm}_k-1` and `liang-cond_{rate,norm}_k-1`, the Liang-Kleeman rate of information flow under a linear stochastic model, in nats per sample and signed, pairwise (Liang 2014) or conditioned on every other series (Liang 2021); `norm` divides by the target's entropy budget (Liang 2015) (`liang_norm_k-1` in `fast`).
  - **`EventSynchronisation`** (4): `es_strength_q-{0-95,0-9}`, the synchronisation strength of extremes in [0, 1] (undirected), and `es_asym_q-{0-95,0-9}`, their delay asymmetry in [-1, 1] (antisymmetric; positive when the extremes of the row precede those of the column) (Quian Quiroga, Kreuz & Grassberger 2002; Odenweller & Donner 2020) (`es_asym_q-0-95` in `fast`).
  - **`TailDependenceAsymmetry`** (2): `tailasym_q-{0-95,0-9}`, the empirical upper minus lower tail-dependence coefficient on ranks, in [-1, 1], zero under any elliptical copula (Joe 1997; Schmidt & Stadtmueller 2006) (`tailasym_q-0-95` in `fast`).
  - **`EdgeTimeSeries`** (3): `edge_excessvar`, `edge_topshare_f-0-05` and `edge_acf1`, whether a correlation is steady or bursty, from the edge time series `e_t = z_x(t) z_y(t)` (Faskowitz et al. 2020; Esfahlani et al. 2020), each about 0 for a Gaussian pair (`edge_excessvar` in `fast`).
  - **Convergent cross-mapping** (5): `ccm_E-{None,1,10}_convergence`, the cross-map skill at the largest library size minus that at the smallest (Sugihara et al. 2012), and lagged CCM `lccm_E-None_k-5_{tp,skill}` (Ye et al. 2015), the prediction horizon in `[-5, 5]` of peak skill (negative for a causal row -> column link) and that peak skill.
  - **Kernel MI, TLMI and TE with dynamic correlation exclusion** (3): `mi_kernel_W-0.25_DCE-AUTO`, `tlmi_kernel_W-0.25_DCE-AUTO` and `te_kernel_W-0.25_DCE-AUTO_k-1` (MI and TLMI in `fast`).
  - **`WaveletCoherence`** (3): `wtc_wavelet_mean_*` over the bands [0, 0.5], [0, 0.25] and [0.25, 0.5], Morlet wavelet coherence smoothed in time and scale (Torrence and Webster 1999; Grinsted et al. 2004), averaged over time outside the cone of influence.
    It detects coupling that is transient or changes phase lag during the record; the local estimate is biased upwards, so independent series give values well above zero.
    A band holding none of its 64 grid frequencies is refused at construction; a series too short for its wavelets, or a band that the cone of influence leaves empty, gives NaN, labelled not appropriate, with the cause recorded.
  - **`ChatterjeeXi`** (2): `xi_tau-{0,1}`, Chatterjee's rank correlation xi (Chatterjee 2021), directed, tending to 1 iff the column process is a measurable function of the row process and to 0 iff they are independent (`xi_tau-0` in `fast`).
  - **`CrossPairwiseDistance`** (2): `xpdist_euclidean_tau-1_{mean,min}_rmse`, a shifted-path Euclidean upper bound on DTW.
  - **`Barycenter`** (2): `bary_dtw_corr` and `bary_softdtw_corr` (see **Changed**) (`bary_dtw_corr` in `sonnet`).
  - **`PhaseAmplitudeCoupling`** (2): `pac_mi_excess_p-0-01-0-05_a-0-15-0-4` and `pac_mi_excess_p-0-05-0-1_a-0-2-0-45`, the modulation index (Tort et al. 2010) of the column's amplitude envelope by the row's phase, less its mean over 100 circular time-shift surrogates.
    The `mi`, `mvl` (Özkurt & Schnitzler 2011), `_excess` and `_z` statistics are available at any band pair; an amplitude band narrower than twice the top phase frequency is refused (Aru et al. 2015).
    Time-shift surrogates do not remove the spurious coupling of sharp non-sinusoidal waveforms (Kramer et al. 2008).
  - **`di_kraskov_NN-4_n-5`** (1): directed information from the KSG/Frenzel-Pompe conditional-MI estimator (see **Fixed**).
  - **`te_symbolic_k-3`** (1): symbolic transfer entropy with 3-sample ordinal patterns (Staniek & Lehnertz 2008), with a bias under independence of about 0.13, 0.03 and 0.01 nats at T = 300, 1000 and 3000.
  - **`phasealigned_welch_nperseg-auto`** (1): the zero-lag correlation maximised over all-pass (phase-only) filtering of one process, `sum_f w_f |S_jk(f)| / sqrt(sum_f w_f S_jj(f) sum_f w_f S_kk(f))` from Welch cross-spectra, undirected and in [0, 1], with a null floor of about `sqrt(pi / (4K))` for `K` segments.
    A series too short for its segments (`T < 20` for the automatic length) gives NaN, labelled not appropriate, with the cause recorded.
  - **`ppc_hilbert_adaptive`** (1): the pairwise phase consistency (Vinck et al. 2010) of band-passed Hilbert phases, averaged over log-spaced bands weighted by the rhythmic power the two processes share above their `1/f` backgrounds, so no band has to be chosen.
    On a series shorter than 46 samples it is NaN, labelled not appropriate, with the cause recorded.
- **Statistics available by name but not bundled:** `LaggedCorrelation` (`corr_{pearson,spearman,kendall}_tau-<k>[-sq]`), the undirected average of the two one-sided lag-k correlations (`linear` for Pearson, `nonlinear` for Spearman and Kendall); `ConvergentCrossMapping(statistic="slope")`, the slope of skill against `ln L`; `ConditionalGrangerCausality(statistic="coef")`, the signed net lagged coefficient; and the `PhaseAmplitudeCoupling` statistics above.
- **Dynamic correlation exclusion for the kernel estimators** of MI, time-lagged MI and TE: `dyn_corr_excl` (an integer or `"AUTO"`) applies to `estimator="kernel"` as well as `"kraskov"`, with the same `_DCE-<value>` suffix.
  As in JIDT (`DYN_CORR_EXCL = w + 1`), each probability is normalised by the number of samples compared and an empty joint box contributes 0; if every joint box is empty the result is NaN (JIDT gives 0).
  The window removes the dependence that autocorrelation adds and can take MI below zero, so read values against surrogates.
- **The multitaper bandwidth is a parameter.**
  Every multitaper SPI in `pyspi/statistics/spectral.py` takes `time_halfbandwidth_product` (`NW`, default 3, the value every bundled SPI uses).
  A larger `NW` averages more tapers (`floor(2 NW) - 1`), lowering the variance and upward bias of coherence-type measures at the cost of frequency resolution.
  A value other than 3 is appended to the identifier as `_nw-<value>`, with dots written as dashes.
- **Input with time along rows.**
  `Calculator(dim_order=...)`, `Calculator.load_dataset(..., dim_order=...)` and the command line's `--dim-order` pass the layout to `Data`, so `dim_order="sp"` reads a `(T, M)` array or a DataFrame with one column per process; the default stays `"ps"`, `(M, T)`.
  When `dim_order` is not given and the data are read as more processes than observations, which 2.0.2 accepted silently, `Data` warns and names both ways out: `dim_order="sp"` for the other layout, or `dim_order="ps"` to state that this one is intended.
  An explicit `dim_order` never warns.
  A DataFrame's index (`"ps"`) or columns (`"sp"`) name the processes, unless they are a `RangeIndex`; 2.0.2 dropped them.
  Equal values give bit-identical results whatever array holds them: a DataFrame, a Fortran-ordered or a strided array is read into one memory layout before preprocessing, since z-scoring a differently laid-out array can differ in the last bit.
- **Feature vectors.**
  `Calculator.feature_vector()` and `pyspi.feature_vector(table)` flatten a results table to one value per independent pairwise feature: only `i < j` for `undirected` and `antisymmetric` SPIs, both orientations for `directed` and `asymmetric` ones.
  Self-pairs are dropped unless `include_self=True`, and NaNs are kept, so the length and order depend only on the config and `M`.
  `pyspi.feature_vector(table)` uses the traits saved in the `.npz` (`table.attrs["directedness"]`), or an explicit `directedness={identifier: trait}`; an SPI with no known trait raises `ValueError`.
- **`Directed.directedness()`** returns the one symmetry trait an SPI carries: `undirected`, `antisymmetric` (`A[i, j] == -A[j, i]`, a new label), `directed` or `asymmetric`.
- **Parallel computation and checkpoints.**
  `Calculator.compute(n_jobs=...)` follows the joblib convention (see Breaking changes), and `compute(checkpoint_dir=...)` writes each SPI as it finishes and resumes from it.
  Under the spawn start method (the default on macOS and Windows), a script without an `if __name__ == "__main__":` guard, or one read from standard input, raises a `RuntimeError` that says so.
  A checkpoint directory carries a `run.json` manifest bound to `Calculator.run_digest`, which hashes the config contents, the dataset bytes and the computation version, so a different dataset, config, preprocessing or process order is refused rather than reused; failed checkpoints are retried by default.
  A checkpoint written under other pyspi or dependency versions (as recorded in `run.json`) is refused too, naming each package that changed, since a dependency upgrade can change values and a resumed table would mix the two; the refused run leaves `run.json` as it was.
  Checkpoint files are named after SPI identifiers, so a config with two identifiers that are equal ignoring letter case is refused, as they would share one file on a case-insensitive file system (the macOS and Windows defaults).
- **Run records.**
  `Calculator.errors`, `Calculator.run_spec`, `Calculator.run_digest`, `Calculator.to_frame()` (long-form results, one row per `(spi, source, target)`), `Calculator.summary()` and a `repr` for `Calculator`.
  `run_spec` records `computation_version`, `pyspi_version` and `dependency_versions`, saved with every `.npz` and returned by `load_table` in `attrs`.
  `pyspi.COMPUTATION_VERSION` is bumped whenever a change can alter a valid SPI output; record it with saved results, and do not pool results computed under different values.
- `ConvergentCrossMapping` has a `bivariate` method.

### Dependencies

- **Floors, relative to 2.0.2** (`pyproject.toml` is the source of truth):

  | | 2.0.2 | 3.0.0 |
  |:--|:--|:--|
  | Python | `>=3.8` | **`>=3.11`** (scikit-learn >= 1.8 needs it; 3.10 reaches end of life in October 2026). CI matrix 3.11-3.13 |
  | numpy | `<2.0.0` | **`>=2.0`** |
  | scikit-learn | unpinned | **`>=1.8`** |
  | pyEDM | `==1.15.2.0` | **`>=2.5`** |
  | mne | `==0.23.0` | `>=1.6`, plus new `mne-connectivity>=0.5` |
  | spectral-connectivity | unpinned | **`>=2.0,<3`** |
  | scipy / pandas / statsmodels / nitime / hyppo / tslearn | unpinned | `>=1.13` / `>=2.2.2` / `>=0.14.2` / `>=0.11` / `>=0.5.2` / `>=0.10`; new `dtaidistance>=2.3.12` |
  | removed | `jpype1`, `cdt==0.5.23`, `torch`, `h5py`, `seaborn`, `sktime`, `dill`, `future`, `setuptools<81` | (`aeon` is an optional `tsfile` extra for `.ts` files) |

- Dropped unused runtime dependencies (`h5py`, `seaborn`, and the intermediate `plotly`, `matplotlib`, `nbformat`). Plotting and notebook packages moved to a `bench` extra.
- Every floor is a release that installs and runs with NumPy 2 on Python 3.11.
  Older pandas and statsmodels wheels were built against NumPy 1 and fail to import under NumPy 2 ("numpy.dtype size changed"), and hyppo releases before 0.5.2 do not declare the `future` package they import.
- **`spectral-connectivity` is bounded: `>=2.0,<3`.**
  `DirectedCoherence` reads two private `Connectivity` properties (`_transfer_function`, `_noise_covariance`), because the public `directed_coherence()` does not compute the bounded form of Baccalá et al. (1998) that pyspi reports.
  1.x returns a frequency grid without the Nyquist bin, which changes the statistics of bands that end at the Nyquist frequency, so 2.0 is the floor.
- **`cdt` and `torch` are gone.**
  pyspi used four functions from `cdt.causality.pairwise` (the ANM independence score, the conditional distribution similarity statistic, the RECI regression-error score and IGCI), now transcribed in `pyspi/lib/pairwise_causal.py` on NumPy/SciPy/scikit-learn, with cdt's MIT licence retained at `pyspi/lib/LICENSE-cdt.txt`.
  **No value changes**: the transcription is bit-identical to cdt 0.6.
  torch entered only because cdt imports its Torch-backed models at load; the installed size goes from 1.1 GB to 567 MB, and each worker of `compute(n_jobs=…)` starts 1.5–1.7 s faster.
- `numba>=0.61` is a direct dependency (`DynamicTimeWarping`'s Itakura kernel); tslearn already requires the same floor.
- Build requires `setuptools>=77`, matching the PEP 639 licence metadata.
- New extras: `bench` and `tsfile`; `testing` now requires `pytest>=7` (2.0.2 pinned `pytest==5.4.2`).
- Licence: **GPL-3.0-or-later** (2.0.2: GPL-3.0), as agreed by the maintainer.
  `pyspi/lib/LICENSE-jidt.txt` joins the cdt and ids notices in `license-files`.

### Testing

- The test suite runs; in 2.0.2 collection aborted on an undeclared `dill` dependency.
- The information-theoretic estimators are checked against closed forms (Gaussian MI, entropy and TE on a known AR(1), independence, and information-theoretic identities) and against hard-coded JIDT 1.6.1 outputs, with no Java needed.
- The corrected measures are each checked against a closed form, a textbook implementation or a third-party reference (see [References](#references)); every directed SPI family is checked for the row = source convention; and each bundled SPI's config labels are checked against the SPI and against a fixed label vocabulary.
- Every SPI in `full` has its symmetry labels checked against its values on the three drift fixtures: no `undirected` SPI is asymmetric, and every antisymmetric matrix is labelled `antisymmetric`.
- A drift suite recomputes every SPI in `full` on three small frozen datasets and fails on any change in value beyond rounding, in the NaN pattern, or in the SPI set, and on any SPI that raises or returns no finite value.
- The source distribution includes the whole test suite with its baselines and fixtures, so `pytest` runs from an unpacked sdist.
- CI builds the wheel, installs it into a clean environment, and from outside the source tree resolves every bundled config and dataset, computes `fabfour`, and round-trips the NPZ through the CLI. The regression job installs from `uv.lock`, the resolution the baselines were frozen against, and an advisory job reports drift under the latest dependencies.

### References

Definitions the corrected measures are checked against:

- Massey, J. (1990). Causality, feedback and directed information. *Proc. ISITA*, 303–305. — the `sum_i I(X^i; Y_i | Y^{i-1})` form now implemented by `DirectedInfo`.
- Frenzel, S. & Pompe, B. (2007). Partial mutual information for coupling analysis of multivariate time series. *Phys. Rev. Lett.* 99, 204101. — the conditional-MI estimator behind `di_kraskov` and kraskov transfer entropy.
- Kraskov, A., Stögbauer, H. & Grassberger, P. (2004). Estimating mutual information. *Phys. Rev. E* 69, 066138. — KSG estimator and its effective-sample conditions.
- Kozachenko, L. & Leonenko, N. (1987). Sample estimate of the entropy of a random vector. *Probl. Inf. Transm.* 23, 95–101. — the k-NN entropy that is undefined on tied data.
- Baccalá, L., Sameshima, K., Ballester, G., Do Valle, A. & Timo-Iaria, C. (1998). Studying the interaction between brain structures via directed coherence and Granger causality. *Appl. Sig. Process.* 5, 40–48. — `DC_ij = sqrt(σ_jj)|H_ij| / sqrt(Σ_k σ_kk|H_ik|²)`, the bounded form now computed.
- Kamiński, M. & Blinowska, K. (1991). A new method of the description of the information flow in the brain structures. *Biol. Cybern.* 65, 203–210. — DTF, and the `[target, source]` convention that pyspi transposes to `row = source`.
- Enochson, L. & Goodman, N. (1965). *Gaussian approximations to the distribution of sample coherence.* — the one-sample coherence significance test the group-delay backend gets wrong.
- Bokil, H., Purpura, K., Schoffelen, J.-M., Thomson, D. & Mitra, P. (2007). Comparing spectra and coherences for groups of unequal size. *J. Neurosci. Methods* 159, 337–345. — the same z-transform, with its bias and variance both `1/(2n − 2)`.
- Gotman, J. (1983). Measurement of small time differences between EEG channels. *Electroencephalogr. Clin. Neurophysiol.* 56, 501–514. — group delay as the slope of coherence phase against frequency.
- Staniek, M. & Lehnertz, K. (2008). Symbolic transfer entropy. *Phys. Rev. Lett.* 100, 158101. — one ordinal-pattern length at unit delay, source and destination alike.
- Hoyer, P., Janzing, D., Mooij, J., Peters, J. & Schölkopf, B. (2008). Nonlinear causal discovery with additive noise models. *NIPS* 21, 689–696. — `anm`.
- Fonollosa, J. A. R. (2019). Conditional distribution variability measures for causality detection. In *Cause Effect Pairs in Machine Learning*, Springer, 339–347. — `cds`.
- Blöbaum, P., Janzing, D., Washio, T., Shimizu, S. & Schölkopf, B. (2018). Cause-effect inference by comparing regression errors. *AISTATS*. — `reci`.
- Daniušis, P. et al. (2010). Inferring deterministic causal relations. *UAI*. — `igci`.
- Wibral, M., Vicente, R. & Lindner, M. (2014). Transfer entropy in neuroscience. — the maximum corrected AIS embedding criterion, as distinct from Ragwitz local-prediction selection (Ragwitz & Kantz 2002).
- Gao, W., Oh, S. & Viswanath, P. (2018). Demystifying fixed k-nearest neighbor information estimators. *IEEE Trans. Inf. Theory* 64, 5629–5661. — why the KSG error is not O(1/√N) in general.
- Vlachos, M., Kollios, G. & Gunopulos, D. (2002). Discovering similar multidimensional trajectories. *Proc. ICDE*, 673–684. — LCSS with a band that limits which pairs may match, as `lcss_constraint-*` now computes.
- Shen, C., Chung, J., Mehta, R., Xu, T. & Vogelstein, J. T. (2024). Independence testing for temporal data. *Trans. Mach. Learn. Res.* — the lagged sum behind `dcorrx` and `mgcx`, `sum_l (n - l)/n * S(target[l:], source[:n-l])`.
- Chaudhuri, A. & Hu, W. (2019). A fast algorithm for computing distance correlation. *Comput. Stat. Data Anal.* 135, 15–24. — the O(T log T) distance covariance of scalar samples that `dcorr` and `dcorrx` use from 800 samples.
- Gretton, A., Bousquet, O., Smola, A. & Schölkopf, B. (2005). Measuring statistical dependence with Hilbert-Schmidt norms. *ALT*, LNCS 3734, 63–77. — HSIC.
- Gretton, A., Fukumizu, K., Teo, C. H., Song, L., Schölkopf, B. & Smola, A. J. (2007). A kernel statistical test of independence. *NIPS* 20, 585–592. — the median-heuristic kernel width, which `hsic` sets per variable.
- Vinck, M., Oostenveld, R., van Wingerden, M., Battaglia, F. & Pennartz, C. (2011). An improved index of phase-synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias. *NeuroImage* 55, 1548–1565. — the debiased squared PLI and wPLI as means over taper pairs.
- Oizumi, M., Tsuchiya, N. & Amari, S. (2016). Unified framework for information integration based on information geometry. *PNAS* 113, 14817–14822. — geometric integrated information as the KL divergence to the nearest disconnected model, the constrained minimum `phi_Geo_*` must reach.
- Korzeniewska, A., Mańczak, M., Kamiński, M., Blinowska, K. & Kasicki, S. (2003). Determination of information flow direction among brain structures by a modified directed transfer function (dDTF) method. *J. Neurosci. Methods* 125, 195–207. — the direct DTF as full-frequency DTF times partial coherence.
- Geweke, J. (1982). Measurement of linear dependence and feedback between multiple time series. *J. Am. Stat. Assoc.* 77, 304–313. — spectral Granger causality, checked on an exact VAR spectrum and through a Yule-Walker fit.
- Cuturi, M. & Blondel, M. (2017). Soft-DTW: a differentiable loss function for time-series. *ICML*. — the soft-DTW recursion that the constrained `softdtw_constraint-*` variants are checked against.
- Lizier, J. (2014). JIDT: an information-theoretic toolkit. *Front. Robot. AI* 1, 11. — the reference implementation the NumPy port was validated against.

### Migrating from 2.x

| 2.x | 3.0 |
|:----|:----|
| `Calculator(subset="all")` | `Calculator(config="full")` (old form still works, with a `DeprecationWarning`, until 4.0) |
| `Calculator(subset="fast")` (also `fabfour`, `sonnet`) | `Calculator(config="fast")` (other names unchanged) |
| `Calculator(configfile="my.yaml")` | `Calculator(config="my.yaml")` (deprecated shim as above) |
| `Calculator(normalise=False)` | `Calculator(zscore=False)` (deprecated shim; also on `Data` and `CalculatorFrame`) |
| `Calculator(dataset, name, labels, "all", "my.yaml", False, False)` (positional) | raises `TypeError`; pass every argument after `dataset` as a keyword |
| `Data(..., normalise=False)` | `Data(..., zscore=False)` |
| `pyspi/config.yaml` | `pyspi/configs/full.yaml` |
| `pyspi/fast_config.yaml` | `pyspi/configs/fast.yaml` |
| `pyspi/sonnet_config.yaml` | `pyspi/configs/sonnet.yaml` |
| `pyspi/fabfour_config.yaml` | `pyspi/configs/fabfour.yaml` |
| `pyspi/phiconf.yaml` | removed |
| *(no 2.x equivalent)* | `pyspi/configs/benchmarked_p{99,95,90,80}.yaml`, new cost-pruned sets |
| `load_dataset("cml7" \| "var1" \| "kuramoto")` | removed (test fixtures) |
| `utils.normalise` | removed (min-max; use `scipy.stats.zscore`) |
| `utils.standardise`, `utils.strshort` | removed (unused) |
| `utils.check_optional_deps` | removed (no optional runtime deps remain) |
| `JIDTBase` | `InfoTheoryBase` |
| `utils.is_jpype_jvm_available` | removed (no JVM) |
| `setup.py`, `requirements.txt` | removed; install metadata is in `pyproject.toml` |
| `MutualInfo`/`TimeLaggedMutualInfo`/`TransferEntropy(estimator="kozachenko")` | raises `NotImplementedError`; use `estimator="kraskov"` (2.x returned NaN) |
| SPI classes given parameters their estimator ignores (e.g. symbolic/kernel TE with `k_tau`, `l_history`, `l_tau`) | raises; remove them from 2.x YAML files |
| `CorrelationFrame.get_pvalues()`, `.compute_significant_values()`, `.get_average_correlation(remove_insig=True)` | raise `NotImplementedError` (the p-values were invalid) |
| `Data.to_numpy()` returning a writable view; `Data` aliasing its input | read-only; `Data` copies and freezes its input |
| `parse_bivariate` with ambiguous `i`/`j` (built a `Warning` and carried on) | raises `ValueError` |
| pickled results tables | cannot be loaded; re-save with `Calculator.save()` (`.npz`) and read with `pyspi.load_table()` |
| `A[i, j]` of `sgc`, `dcoh`, `pdcoh`, `gpdcoh`, `dtf`, `ddtf` (influence of j on i) | transposed: row = source, column = target; transpose saved 2.x results |
| SPI identifiers in saved 2.x results | 22 renamed, 128 removed, 74 added; see [SPI set changes](#spi-set-changes) |
| `import pyspi` replacing `sys.stdout`/`sys.stderr`, seeding NumPy's global RNG, setting `OMP_NUM_THREADS` | no longer |
| `phase_multitaper_max_*` | removed; `CoherencePhase(statistic="max")` raises because ordinary maxima of wrapped angles are branch-cut dependent |

### SPI set changes

**Relative to pyspi 2.0.2, `full` goes from 285 SPIs to 231.**
The delta below was computed by instantiating `Calculator(subset="all")` under 2.0.2 and `Calculator(config="full")` under 3.0.0 (no computation) and comparing identifiers, with renames matched by class and parameters.

| Change | SPIs | Families |
|:-------|-----:|:---------|
| 2.0.2 `config.yaml` | 285 | |
| Unchanged identifier | 135 | (values may still change; see "Further value changes") |
| **Renamed** (identifier only, except DTW) | 22 | `sgc` (11), Kraskov DCE (4), `cce`/`di_gaussian` `n` (3), auto-embedding method (3), DTW Sakoe-Chiba (1) |
| **Removed** | 128 | duplicate, constant or degenerate (30); carried by an SPI that stays bundled (63); tracking something other than coupling (27); other estimators not bundled (8) |
| **Added** | 74 | `LagResolvedCorrelation` (13), conditional spectral measures (12), `PartialCorrelation` (6), `NonlinearInterdependence` (4), `LiangInformationFlow` (4), `EventSynchronisation` (4), `ConvergentCrossMapping` convergence (3), `ConditionalGrangerCausality` (3), `EdgeTimeSeries` (3), kernel MI/TLMI/TE with dynamic correlation exclusion (3), `WaveletCoherence` (3), `ChatterjeeXi` (2), `CrossPairwiseDistance` (2), `Barycenter` correlation (2), `LaggedConvergentCrossMapping` (2), `PhaseAmplitudeCoupling` (2), `TailDependenceAsymmetry` (2), and one each of `di_kraskov`, `te_symbolic_k-3`, `PhaseAlignedCorrelation` and `AdaptivePhaseConsistency` |
| 3.0.0 `full.yaml` | 231 | 285 − 128 + 74 |

Other bundled sets: `fast` goes from 217 SPIs (2.0.2 `fast_config.yaml`) to 138.
`fabfour` keeps its 4, with `spearmanr` in place of `spearmanr-sq` (no squared rank correlation is bundled).
`sonnet` keeps its 14, with two substitutions (`pli_multitaper_max_fs-1_fmin-0_fmax-0-5` becomes the band `mean`, and `bary_dtw_mean` becomes `bary_dtw_corr`) and three renamed identifiers.
The cost-pruned `benchmarked_p99`, `p95`, `p90` and `p80` sets are new in 3.0 (229, 213, 207 and 185 SPIs), ranked by single-core cost at M = 16, T = 1000 over all of `full`, with a few SPIs placed by hand (listed in each config's header).
The complete added, removed and renamed identifier lists are in [`docs/spi_changes_2.0.2_to_3.0.0.md`](docs/spi_changes_2.0.2_to_3.0.0.md).

Every removal except `phase_multitaper_max_*` and `te_symbolic_k-1_kt-1_l-1_lt-1` is from the bundled configs only: the classes accept those parameters, so each SPI can still be computed from a custom config.
An SPI counts as carried by another when it is an exact function of an SPI that stays bundled, or agrees with one at Spearman |ρ| ≥ 0.99 on simulated multivariate systems of coupled processes.

**Removed (128)**

| SPI | Why |
|:----|:----|
| `dspli_multitaper_max_*`, `dswpli_multitaper_max_*` (6) | Constant 1.0 on essentially any input: with one recording the debiased statistics are estimated across a few tapers, so the band maximum is 1. `mean` variants kept. |
| `phase_multitaper_max_*` (3) | The maximum of a wrapped phase depends on the branch cut. `CoherencePhase` refuses `statistic="max"`. |
| `te_symbolic_k-1_kt-1_l-1_lt-1` | A length-1 ordinal pattern has one symbol, so TE is identically zero; `k_history=1` is refused. |
| `te_symbolic_k-10_kt-1_l-1_lt-1` | `10!` symbols against about 90 usable samples at T=100. Still available as `te_symbolic_k-10` for long series. |
| `di_kernel_W-0.5`, `di_kozachenko` (2) | Composed from separately estimated entropies whose biases do not cancel: 3.8-4.4 on independent data at every T (kernel), and negative values (Kozachenko). `di_kraskov_NN-4_n-5` replaces them. |
| `igci` | Not bundled; the class remains as `InformationGeometricCausalInference`. |
| `cov_EllipticEnvelope`, `cov-sq_EllipticEnvelope`, `prec_EllipticEnvelope`, `prec-sq_EllipticEnvelope` (4) | Equal to the `*_MinCovDet` SPIs (`EllipticEnvelope.fit` is `MinCovDet.fit` plus an outlier threshold). |
| `lmfit_Lasso`, `lmfit_ElasticNet` (2) | Constant `(T - 1) / T` (Lasso always; ElasticNet unless `|r| > 0.5`) at sklearn's `alpha = 1` on z-scored data. |
| `bary_euclidean_mean` | Identically 0: the Euclidean barycenter of two zero-mean series has mean 0. |
| `cce_kernel_W-0.5`, `xme_kernel_W-0.5_k10` (2) | Fixed-width box kernel in ten to eleven dimensions; the bias does not shrink with T. `xme_kernel_W-0.5_k1` stays. |
| `pli_multitaper_max_*`, `wpli_multitaper_max_*` (6) | Saturate at 1 for every pair at T >= 1000, as the `dspli` maxima do; `mean` variants kept. |
| `psi_wavelet_max_*` (3) | The maximum over time of a bounded instantaneous phase slope tends to its bound whatever the data; `mean` variants kept. |
| `bary_{dtw,sgddtw,softdtw}_mean` (3) | The barycenter of two zero-mean series has mean close to zero. Replaced by `bary_*_corr`. |
| `bary-sq_{dtw,sgddtw,softdtw}_mean` (3) | A monotone function of `bary_*_corr`. |
| `cov_ShrunkCovariance`, `cov_LedoitWolf`, `cov_OAS` (3) | On z-scored data, the empirical correlation times one shrinkage factor per dataset, so `cov_EmpiricalCovariance` carries them. |
| `cov_GraphicalLasso` | At `alpha = 0.01` the penalty barely moves the covariance, so `cov_EmpiricalCovariance` carries it. `pcorr_GraphicalLasso` stays. |
| `cov-sq_{EmpiricalCovariance,ShrunkCovariance,GraphicalLasso,LedoitWolf,MinCovDet,OAS}` (6) | The exact square of a covariance SPI. |
| `prec{,-sq}_{EmpiricalCovariance,GraphicalLasso,LedoitWolf,MinCovDet,OAS,ShrunkCovariance}` (12) | `pcorr_<estimator>` is the same precision entry rescaled to [-1, 1], and replaces them. |
| `{cov,cov-sq,prec,prec-sq}_GraphicalLassoCV` (4) | The cross-validated penalty can set every off-diagonal entry to exactly 0, and the empirical and fixed-penalty estimators detect coupling as well at a small fraction of the cost. |
| `spearmanr-sq` | The exact square of `spearmanr`. |
| `kendalltau`, `kendalltau-sq` (2) | Ranks pairs as `spearmanr` does. |
| `je_gaussian`, `ce_gaussian` (2) | On z-scored data, a constant minus `mi_gaussian`. |
| `lmfit_Ridge`, `lmfit_BayesianRidge`, `lmfit_SGDRegressor` (3) | In-sample error of a linear fit of one z-scored series on another, a function of r² that `mi_gaussian` carries (`SGDRegressor` is the same fit by a noisier optimiser). |
| `pdist_cosine`, `pdist_euclidean`, `bary-sq_euclidean_mean` (3) | On z-scored series, `1 − r`, `sqrt(2T(1 − r))` and `(1 + r)/2` of the Pearson correlation r. |
| `phi_Geo_t-1_norm-1`, `phi_star_t-1_norm-1` (2) | The `norm-0` value divided by a constant under z-scoring. |
| `pdcoh_multitaper_*`, `gpdcoh_multitaper_*` (12) | Fitted on one pair, PDC equals DTF and gPDC equals DC² at every frequency. |
| `ppc_multitaper_*` (6) | PPC = (N·PLV² − 1)/(N − 1) at every frequency, so `plv_*` carries it. |
| `xcorr_max_sig-True`, `xcorr_mean_sig-{True,False}` and their `xcorr-sq_*` forms (6) | The directed `lagcorr_*` SPIs read the same cross-correlation profile and replace them. |
| `dtf_multitaper_*`, `ddtf_multitaper_*` (12) | Fitted on one pair, DTF's direction follows which process is less predictable rather than which drives the other. `dcoh_*` is the bundled directed spectral family. |
| `gd_multitaper_delay_*` (3) | NaN unless a run of significant coherence spans three independent frequencies, which most pairs lack; `lagcorr_lag_*` carries the lead/lag. |
| `bary{,-sq}_{euclidean,dtw,sgddtw,softdtw}_max` (8) | On z-scored input the barycenter's maximum is `sqrt((1 + corr) / 2)` times its crest factor, which follows the two marginals more than their coupling. |
| `ccm_E-{None,1,10}_diff` (3) | Has the wrong sign under stochastic coupling. `lccm_E-None_k-5_tp` is the directed CCM statistic. |
| `gwtau` | On z-scored series it mostly tracks the difference between the two lag-1 autocorrelations rather than the coupling. |

**Added (74)**: see the new SPIs under **Added**.

**Renamed (22)**: no value change, except the DTW row.
In every case a parameter that changes the measure was absent from, or misreported by, the identifier.

| Was | Is | Why |
|:----|:---|:----|
| `sgc_*_fmin-0_*` (11) | `sgc_*_fmin-1e-05_*` | Spectral GC is undefined at zero frequency, so `fmin=0` starts the band at `fs / 1e5`, 1e-5 at `fs=1`, but the identifier was built from the argument. |
| `mi_kraskov_NN-4_DCE`, `tlmi_kraskov_NN-4_DCE`, `te_kraskov_NN-4_DCE_k-1_...`, `te_kraskov_NN-4_DCE_k-2_...` (4) | `..._DCE-AUTO...` | The Theiler window's value, not just its presence: 5, 10 and `"AUTO"` shared one name. |
| `cce_gaussian`, `cce_kozachenko`, `di_gaussian` (3) | `..._n-5` | `n` changes the measure. |
| `te_kraskov_NN-4_DCE_k-max-10_tau-max-4`, `te_kraskov_NN-4_k-max-10_tau-max-4`, `gc_gaussian_k-max-10_tau-max-2` (3) | `..._MAX-CORR-AIS_k-max-*` (the first also `DCE` to `DCE-AUTO`) | The auto-embedding method changes what is computed. Values are those of 2.0.2's search, which selects the source embedding too. |
| `dtw_constraint-sakoe-chiba` (1) | `dtw_constraint-sakoe-chiba_radius-auto` | The radius is chosen from the series length instead of tslearn's default of 1. **Values change** (by up to 8.5). |

Symbolic transfer entropy identifiers also lose the three embedding parameters the estimator never applied: `te_symbolic_k-<k>_kt-1_l-1_lt-1` → `te_symbolic_k-<k>`.

Values for the directed spectral classes listed under **Fixed** are also transposed relative to 2.x.

**Further value changes** (beyond those above, relative to 2.0.2; see **Fixed** and **Changed**):

| SPIs | Count | Cause |
|:-----|------:|:------|
| `ccm_E-{None,1,10}_{mean,max}` | 6 | Transposed to source-by-target; library sizes reach the largest library. |
| `softdtw_constraint-{sakoe-chiba,itakura}` | 2 | The constraint is applied. |
| `dcorrx_maxlag-{1,10}`, `mgcx_maxlag-{1,10}` | 4 | Transposed; lagged terms follow the published definition. |
| `coint_aeg_tstat_*` | 3 | Transposed: the column is regressed on the row. |
| `hsic`, `hsic_biased` | 2 | Each variable's own kernel width. |
| `mi`, `tlmi` `_kraskov_NN-4_DCE-AUTO` | 2 | Theiler-window digamma term. |
| `mi`, `tlmi`, `te` `_kraskov_NN-4_DCE-AUTO*` | 5 | AUTO Theiler window capped at `N // 10`. |
| `phi_Geo_t-1_norm-0` | 1 | Optimiser runs to a disconnected model. |
| `dcoh_*` | 6 | Closed frequency band. |
| `sgc_parametric_*` | 18 | Yule-Walker VAR fit (autocovariance about the mean and divided by `T`, where 2.0.2 divided by `T - k`), which moves the causality spectrum by up to about 1.5% at `T = 500`, 5-10% at `T = 100` and more on shorter series; and corrected frequency labels. |
| `phase`, `icoh`, `plv`, `pli`, `wpli`, `dspli` `_multitaper_mean_*`; `plv_multitaper_max_*` | 21 | Real-valued 0 Hz and Nyquist bins left out of the band (`dspli` also: taper-pair sign products). |
| `psi_multitaper_mean_*` | 3 | Nolte's sum over neighbouring groups of frequencies `0.4 / sqrt(T)` cycles per sample wide, or one multitaper bandwidth, `6 / T`, where that is wider (`T <= 225`) (see **Fixed**); the half bands also: closed band less the real-valued bins. |
| `gpfit_DotProduct`, `gpfit_RBF` | 2 | Leave-one-out MSE. |
