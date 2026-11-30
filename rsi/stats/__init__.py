"""Statistics for the RSI audit: criteria C1-C4, task graph, dynamics and gate rules.

Every function works on pure arrays. A system's sealed-item results are a dict
``family -> np.ndarray`` of 0/1 outcomes, shape ``(n_items,)`` or ``(n_runs, n_items)``.
All systems are scored on the same sealed items in the same order (paired comparisons).
"""
from .core import (f_score, paired_bootstrap, point_stat, percentile_lb, selection_bar,
                   paired_gain_se)

__all__ = ["f_score", "paired_bootstrap", "point_stat", "percentile_lb", "selection_bar",
           "paired_gain_se"]
