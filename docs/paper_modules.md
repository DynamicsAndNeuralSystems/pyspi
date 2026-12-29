# Modules of the pyspi paper

The pyspi paper grouped its 237 statistics of pairwise interactions (SPIs) into 14 modules of SPIs that behave similarly, `M01` to `M14`, by hierarchical clustering of their empirical similarity (Cliff et al. 2023, [doi:10.1038/s43588-023-00519-x](https://doi.org/10.1038/s43588-023-00519-x)).
This page records which SPI the paper assigned to which module.

pyspi 3.0.0 and 3.0.1 carried these codes as SPI labels in the bundled configs, with `MXX` for an SPI not assigned to a module.
They are no longer labels: an assignment is a result of the paper, not a property of an SPI, and it cannot be extended to an SPI the paper did not analyse.
In 3.0.0 and 3.0.1, 67 of the SPIs added in 3.0 also carried a code; those codes are not assignments of the paper and are not listed here.

A config of your own that still has the codes loads as before, and they are ordinary labels of its SPIs.

## Reading the table

- The [table](#assignments) lists the 147 of the paper's 237 SPIs that are in `full`, each with the module of the paper's supplementary table of SPIs.
  The other 90 are no longer bundled.
- No SPI added since the paper has an assignment.
  That includes ten that pyspi 2.0.2 already had: `ids`, `xme_gaussian_k1`, `xme_gaussian_k10`, `xme_kozachenko_k1`, `xme_kozachenko_k10`, `xme_kernel_W-0.5_k1`, `pdist_cityblock`, `pdist_chebyshev`, `pdist_canberra` and `pdist_braycurtis`.
- SPIs are listed under their current identifiers.
  Some were renamed in 3.0: see [`spi_changes_2.0.2_to_3.0.0.md`](spi_changes_2.0.2_to_3.0.0.md), which also lists the SPIs that `full` no longer holds.
- An assignment describes the implementation used in the paper.
  Some implementations have changed since, and with them the values: see the [CHANGELOG](../CHANGELOG.md).
- `M07` and `M09` have no SPI in `full`.

| Module | SPIs in the paper | Of them in `full` |
|:-------|------------------:|------------------:|
| `M01` | 13 | 10 |
| `M02` | 2 | 2 |
| `M03` | 7 | 3 |
| `M04` | 5 | 5 |
| `M05` | 21 | 17 |
| `M06` | 42 | 18 |
| `M07` | 12 | 0 |
| `M08` | 6 | 3 |
| `M09` | 3 | 0 |
| `M10` | 17 | 13 |
| `M11` | 6 | 6 |
| `M12` | 26 | 20 |
| `M13` | 11 | 11 |
| `M14` | 66 | 39 |
| All | 237 | 147 |

## The `sonnet` config

`sonnet` is a fixed list of 14 SPIs that represent the paper's modules.
It has kept its 14 since 2.0.2, with two substitutions in 3.0: `pli_multitaper_max_fs-1_fmin-0_fmax-0-5` became `pli_multitaper_mean_fs-1_fmin-0_fmax-0-5`, and `bary_dtw_mean` became `bary_dtw_corr`.
Three others were renamed.
Of its present SPIs, 13 are in the table: two from `M14` and one from each other module except `M07` and `M09`.
The remaining one, `bary_dtw_corr`, was added in 3.0 and has no assignment.

## A config of one module

No function selects SPIs by identifier, but a config is a YAML file, so one can be written from the entries of `full` whose identifiers you want.
This example keeps the five SPIs of `M04`:

```python
import importlib

import yaml

from pyspi.calculator import Calculator, load_config_yaml, resolve_config

wanted = {
    "te_kraskov_NN-4_MAX-CORR-AIS_k-max-10_tau-max-4",
    "te_kraskov_NN-4_DCE-AUTO_MAX-CORR-AIS_k-max-10_tau-max-4",
    "te_kraskov_NN-4_DCE-AUTO_k-2_kt-1_l-1_lt-1",
    "te_kraskov_NN-4_DCE-AUTO_k-1_kt-1_l-1_lt-1",
    "te_kraskov_NN-4_k-1_kt-1_l-1_lt-1",
}

config = {}
for module_name, classes in load_config_yaml(resolve_config("full")).items():
    module = importlib.import_module(module_name, "pyspi")
    for class_name, entry in classes.items():
        kept = []
        for params in entry.get("configs") or [{}]:
            arguments = {k: v for k, v in params.items() if k != "labels"}
            if getattr(module, class_name)(**arguments).identifier in wanted:
                kept.append(params)
        if kept:
            config.setdefault(module_name, {})[class_name] = {**entry, "configs": kept}

with open("m04.yaml", "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)

calc = Calculator(config="m04.yaml")
```

## Assignments

| Module | SPI |
|:-------|:----|
| M01 | `phase_multitaper_mean_fs-1_fmin-0_fmax-0-5` |
| M01 | `phase_multitaper_mean_fs-1_fmin-0_fmax-0-25` |
| M01 | `phase_multitaper_mean_fs-1_fmin-0-25_fmax-0-5` |
| M01 | `psi_multitaper_mean_fs-1_fmin-0_fmax-0-5` |
| M01 | `psi_multitaper_mean_fs-1_fmin-0_fmax-0-25` |
| M01 | `psi_multitaper_mean_fs-1_fmin-0-25_fmax-0-5` |
| M01 | `pli_multitaper_mean_fs-1_fmin-0_fmax-0-25` |
| M01 | `pli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5` |
| M01 | `wpli_multitaper_mean_fs-1_fmin-0_fmax-0-25` |
| M01 | `wpli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5` |
| M02 | `anm` |
| M02 | `cds` |
| M03 | `cce_gaussian_n-5` |
| M03 | `cce_kozachenko_n-5` |
| M03 | `di_gaussian_n-5` |
| M04 | `te_kraskov_NN-4_MAX-CORR-AIS_k-max-10_tau-max-4` |
| M04 | `te_kraskov_NN-4_DCE-AUTO_MAX-CORR-AIS_k-max-10_tau-max-4` |
| M04 | `te_kraskov_NN-4_DCE-AUTO_k-2_kt-1_l-1_lt-1` |
| M04 | `te_kraskov_NN-4_DCE-AUTO_k-1_kt-1_l-1_lt-1` |
| M04 | `te_kraskov_NN-4_k-1_kt-1_l-1_lt-1` |
| M05 | `si_gaussian_k-1` |
| M05 | `gc_gaussian_MAX-CORR-AIS_k-max-10_tau-max-2` |
| M05 | `gc_gaussian_k-1_kt-1_l-1_lt-1` |
| M05 | `phi_star_t-1_norm-0` |
| M05 | `phi_Geo_t-1_norm-0` |
| M05 | `sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-5_order-None` |
| M05 | `sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-25_order-None` |
| M05 | `sgc_parametric_mean_fs-1_fmin-0-25_fmax-0-5_order-None` |
| M05 | `sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-5_order-1` |
| M05 | `sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-25_order-1` |
| M05 | `sgc_parametric_mean_fs-1_fmin-0-25_fmax-0-5_order-1` |
| M05 | `sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-5_order-None` |
| M05 | `sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-25_order-None` |
| M05 | `sgc_parametric_max_fs-1_fmin-0-25_fmax-0-5_order-None` |
| M05 | `sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-5_order-1` |
| M05 | `sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-25_order-1` |
| M05 | `sgc_parametric_max_fs-1_fmin-0-25_fmax-0-5_order-1` |
| M06 | `dcoh_multitaper_mean_fs-1_fmin-0_fmax-0-5` |
| M06 | `dcoh_multitaper_mean_fs-1_fmin-0_fmax-0-25` |
| M06 | `dcoh_multitaper_mean_fs-1_fmin-0-25_fmax-0-5` |
| M06 | `dcoh_multitaper_max_fs-1_fmin-0_fmax-0-5` |
| M06 | `dcoh_multitaper_max_fs-1_fmin-0_fmax-0-25` |
| M06 | `dcoh_multitaper_max_fs-1_fmin-0-25_fmax-0-5` |
| M06 | `sgc_nonparametric_mean_fs-1_fmin-1e-05_fmax-0-5` |
| M06 | `sgc_nonparametric_mean_fs-1_fmin-1e-05_fmax-0-25` |
| M06 | `sgc_nonparametric_mean_fs-1_fmin-0-25_fmax-0-5` |
| M06 | `sgc_nonparametric_max_fs-1_fmin-1e-05_fmax-0-5` |
| M06 | `sgc_nonparametric_max_fs-1_fmin-1e-05_fmax-0-25` |
| M06 | `sgc_nonparametric_max_fs-1_fmin-0-25_fmax-0-5` |
| M06 | `sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-5_order-20` |
| M06 | `sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-25_order-20` |
| M06 | `sgc_parametric_mean_fs-1_fmin-0-25_fmax-0-5_order-20` |
| M06 | `sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-5_order-20` |
| M06 | `sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-25_order-20` |
| M06 | `sgc_parametric_max_fs-1_fmin-0-25_fmax-0-5_order-20` |
| M08 | `psi_wavelet_mean_fs-1_fmin-0_fmax-0-5_mean` |
| M08 | `psi_wavelet_mean_fs-1_fmin-0_fmax-0-25_mean` |
| M08 | `psi_wavelet_mean_fs-1_fmin-0-25_fmax-0-5_mean` |
| M10 | `dtw` |
| M10 | `dtw_constraint-itakura` |
| M10 | `dtw_constraint-sakoe-chiba_radius-auto` |
| M10 | `softdtw` |
| M10 | `softdtw_constraint-itakura` |
| M10 | `softdtw_constraint-sakoe-chiba` |
| M10 | `lcss` |
| M10 | `lcss_constraint-itakura` |
| M10 | `lcss_constraint-sakoe-chiba` |
| M10 | `plv_multitaper_mean_fs-1_fmin-0_fmax-0-5` |
| M10 | `plv_multitaper_mean_fs-1_fmin-0_fmax-0-25` |
| M10 | `plv_multitaper_mean_fs-1_fmin-0-25_fmax-0-5` |
| M10 | `plv_multitaper_max_fs-1_fmin-0-25_fmax-0-5` |
| M11 | `pec` |
| M11 | `pec_orth` |
| M11 | `pec_log` |
| M11 | `pec_orth_log` |
| M11 | `pec_orth_abs` |
| M11 | `pec_orth_log_abs` |
| M12 | `cohmag_multitaper_mean_fs-1_fmin-0_fmax-0-5` |
| M12 | `cohmag_multitaper_mean_fs-1_fmin-0_fmax-0-25` |
| M12 | `cohmag_multitaper_mean_fs-1_fmin-0-25_fmax-0-5` |
| M12 | `cohmag_multitaper_max_fs-1_fmin-0_fmax-0-5` |
| M12 | `cohmag_multitaper_max_fs-1_fmin-0_fmax-0-25` |
| M12 | `cohmag_multitaper_max_fs-1_fmin-0-25_fmax-0-5` |
| M12 | `icoh_multitaper_mean_fs-1_fmin-0_fmax-0-5` |
| M12 | `icoh_multitaper_mean_fs-1_fmin-0_fmax-0-25` |
| M12 | `icoh_multitaper_mean_fs-1_fmin-0-25_fmax-0-5` |
| M12 | `icoh_multitaper_max_fs-1_fmin-0_fmax-0-5` |
| M12 | `icoh_multitaper_max_fs-1_fmin-0_fmax-0-25` |
| M12 | `icoh_multitaper_max_fs-1_fmin-0-25_fmax-0-5` |
| M12 | `plv_multitaper_max_fs-1_fmin-0_fmax-0-5` |
| M12 | `plv_multitaper_max_fs-1_fmin-0_fmax-0-25` |
| M12 | `dspli_multitaper_mean_fs-1_fmin-0_fmax-0-5` |
| M12 | `dspli_multitaper_mean_fs-1_fmin-0_fmax-0-25` |
| M12 | `dspli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5` |
| M12 | `dswpli_multitaper_mean_fs-1_fmin-0_fmax-0-5` |
| M12 | `dswpli_multitaper_mean_fs-1_fmin-0_fmax-0-25` |
| M12 | `dswpli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5` |
| M13 | `coint_johansen_max_eig_stat_order-0_ardiff-10` |
| M13 | `coint_johansen_trace_stat_order-0_ardiff-10` |
| M13 | `coint_johansen_max_eig_stat_order-0_ardiff-1` |
| M13 | `coint_johansen_trace_stat_order-0_ardiff-1` |
| M13 | `coint_johansen_max_eig_stat_order-1_ardiff-10` |
| M13 | `coint_johansen_trace_stat_order-1_ardiff-10` |
| M13 | `coint_johansen_max_eig_stat_order-1_ardiff-1` |
| M13 | `coint_johansen_trace_stat_order-1_ardiff-1` |
| M13 | `coint_aeg_tstat_trend-c_autolag-aic_maxlag-10` |
| M13 | `coint_aeg_tstat_trend-ct_autolag-aic_maxlag-10` |
| M13 | `coint_aeg_tstat_trend-ct_autolag-bic_maxlag-10` |
| M14 | `cov_EmpiricalCovariance` |
| M14 | `cov_MinCovDet` |
| M14 | `spearmanr` |
| M14 | `dcorr` |
| M14 | `dcorr_biased` |
| M14 | `mgc` |
| M14 | `hsic` |
| M14 | `hsic_biased` |
| M14 | `hhg` |
| M14 | `mgcx_maxlag-1` |
| M14 | `mgcx_maxlag-10` |
| M14 | `dcorrx_maxlag-1` |
| M14 | `dcorrx_maxlag-10` |
| M14 | `reci` |
| M14 | `ccm_E-None_mean` |
| M14 | `ccm_E-None_max` |
| M14 | `ccm_E-1_mean` |
| M14 | `ccm_E-1_max` |
| M14 | `ccm_E-10_mean` |
| M14 | `ccm_E-10_max` |
| M14 | `je_kozachenko` |
| M14 | `je_kernel_W-0.5` |
| M14 | `ce_kozachenko` |
| M14 | `ce_kernel_W-0.5` |
| M14 | `si_kozachenko_k-1` |
| M14 | `si_kernel_W-0.5_k-1` |
| M14 | `mi_gaussian` |
| M14 | `mi_kraskov_NN-4` |
| M14 | `mi_kraskov_NN-4_DCE-AUTO` |
| M14 | `mi_kernel_W-0.25` |
| M14 | `tlmi_gaussian` |
| M14 | `tlmi_kraskov_NN-4` |
| M14 | `tlmi_kraskov_NN-4_DCE-AUTO` |
| M14 | `tlmi_kernel_W-0.25` |
| M14 | `te_kernel_W-0.25_k-1` |
| M14 | `pli_multitaper_mean_fs-1_fmin-0_fmax-0-5` |
| M14 | `wpli_multitaper_mean_fs-1_fmin-0_fmax-0-5` |
| M14 | `gpfit_DotProduct` |
| M14 | `gpfit_RBF` |
