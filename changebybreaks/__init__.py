"""ChangeByBreaks: per-pixel single-break change detection by BIC model comparison."""
from .breakfit import bic, fit_breaks, fit_series
from .prep import annual_composite, fit_stack, flag_changes, relative_to_reference

__version__ = "0.1.0"
__all__ = ["bic", "fit_breaks", "fit_series", "annual_composite", "relative_to_reference",
           "fit_stack", "flag_changes"]
