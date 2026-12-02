"""Deprecation shims for the 2.x keyword arguments and renamed configs (removed in 4.0).

2.x spelled the preprocessing flag ``normalise`` and chose SPIs with
``subset`` / ``configfile``; 3.0 uses ``zscore`` and a single ``config``.
Each helper maps the old spelling onto the new one with a
``DeprecationWarning`` and refuses a call that mixes both spellings.
A renamed config (`RENAMED_CONFIGS`) loads its new name, with a warning.

``stacklevel`` is the depth of the warning's target counted from the public
function that calls the helper: the default of 2 points at the caller of that
public function, i.e. the user's line.
"""

from __future__ import annotations

import warnings


def resolve_zscore(zscore, normalise, stacklevel=2):
    """Return the effective ``zscore`` (default True) given a legacy ``normalise``."""
    if normalise is None:
        return True if zscore is None else zscore
    if zscore is not None:
        raise TypeError("Pass either 'zscore' or the deprecated 'normalise', not both.")
    warnings.warn(
        "'normalise' is deprecated and will be removed in pyspi 4.0; use 'zscore'.",
        DeprecationWarning, stacklevel=stacklevel + 1,
    )
    return normalise


# The config a Calculator or `pyspi compute` uses when none is given.
DEFAULT_CONFIG = "fastest_90"

# Old config names that still load, with a warning, until pyspi 4.0. The
# benchmarked_p* names are the cost-ranked sets of 3.0.0; `fast`, a 2.x name,
# now loads fastest_90, a different set of SPIs from 3.0.0's `fast`.
RENAMED_CONFIGS = {
    "fast": "fastest_90",
    "benchmarked_p80": "fastest_80",
    "benchmarked_p90": "fastest_90",
    "benchmarked_p95": "fastest_95",
    "benchmarked_p99": "fastest_99",
}


def renamed_config_message(old):
    """The deprecation message for the old config name ``old``."""
    new = RENAMED_CONFIGS[old]
    if old == "fast":
        return (f"config='fast' is deprecated and will be removed in pyspi 4.0; it now "
                f"loads {new!r}, a different set of SPIs. Use config={new!r}.")
    return (f"config={old!r} is deprecated and will be removed in pyspi 4.0; "
            f"it is now called {new!r}. Use config={new!r}.")


def resolve_config_alias(config, stacklevel=2):
    """Return ``config``, or its new name if it is a renamed config (`RENAMED_CONFIGS`)."""
    text = str(config)
    if text not in RENAMED_CONFIGS:
        return config
    warnings.warn(renamed_config_message(text), DeprecationWarning,
                  stacklevel=stacklevel + 1)
    return RENAMED_CONFIGS[text]


def resolve_config_arg(config, subset, configfile, stacklevel=2):
    """Return the effective ``config`` (default `DEFAULT_CONFIG`) given legacy ``subset``/``configfile``."""
    if subset is None and configfile is None:
        return DEFAULT_CONFIG if config is None else resolve_config_alias(config, stacklevel + 1)
    if config is not None:
        raise TypeError(
            "Pass either 'config' or the deprecated 'subset'/'configfile', not both."
        )
    if subset is not None and configfile is not None:
        raise TypeError(
            "'subset' and 'configfile' are both deprecated and mutually exclusive; "
            "use a single 'config'."
        )
    if configfile is not None:
        warnings.warn(
            "'configfile' is deprecated and will be removed in pyspi 4.0; "
            "use config=<path to yaml>.",
            DeprecationWarning, stacklevel=stacklevel + 1,
        )
        return configfile
    mapped = {"all": "full", **RENAMED_CONFIGS}.get(subset, subset)
    warnings.warn(
        f"'subset' is deprecated and will be removed in pyspi 4.0; use config={mapped!r}.",
        DeprecationWarning, stacklevel=stacklevel + 1,
    )
    return mapped


def translate_calculator_kwargs(kwargs, stacklevel=2):
    """Rewrite legacy keys in a ``Calculator(**kwargs)`` dict (used by CalculatorFrame)."""
    if not any(k in kwargs for k in ("subset", "configfile", "normalise", "config")):
        return kwargs
    kwargs = dict(kwargs)
    legacy_config = {k: kwargs.pop(k, None) for k in ("subset", "configfile")}
    config = kwargs.pop("config", None)
    normalise = kwargs.pop("normalise", None)
    zscore = kwargs.pop("zscore", None)
    if any(v is not None for v in legacy_config.values()):
        kwargs["config"] = resolve_config_arg(
            config, stacklevel=stacklevel + 1, **legacy_config)
    elif config is not None:
        kwargs["config"] = resolve_config_alias(config, stacklevel + 1)
    if normalise is not None:
        kwargs["zscore"] = resolve_zscore(zscore, normalise, stacklevel=stacklevel + 1)
    elif zscore is not None:
        kwargs["zscore"] = zscore
    return kwargs
