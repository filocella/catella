# __init__.py

import warnings

# catella_cpp doesn't declare free-threading support, so Python 3.13+
# auto-enables the GIL on import and warns; suppress the warning.
warnings.filterwarnings(
    "ignore",
    message=".*global interpreter lock.*",
    category=RuntimeWarning,
)

from catella.__about__ import __version__ as __version__
from catella.api import *

__all__ = [
    "SimSettings",
    "compute_config",
    "compute_empirical_prob",
    "compute_linker_hist",
    "compute_model_prob",
    "compute_occup",
    "downsample",
    "estimate_energy_scale",
    "estimate_llink",
    "extract_config",
    "extract_linker_stats",
    "filter_dropout",
    "load",
    "load_raw",
    "plot_config",
    "plot_dropout_ecdf",
    "plot_linker_hist",
    "plot_meth",
    "plot_occup",
    "qc",
    "run",
    "sort_by_linkage",
]
