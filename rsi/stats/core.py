"""Core estimators shared by the criteria and the gate.

References: proposal §3 (f, bar), Table 1 caption (LB = lower end of the 95% bootstrap
interval over items and runs); notes Prop. 6(a) (selection bar).
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

Results = dict  # family -> np.ndarray of 0/1, shape (n_items,) or (n_runs, n_items)


def _as_2d(a) -> np.ndarray:
    """Return outcomes as float array of shape (n_runs, n_items)."""
    x = np.asarray(a, dtype=float)
    if x.ndim == 1:
        return x[None, :]
    if x.ndim == 2:
        return x
    raise ValueError(f"outcome array must be 1-D or 2-D, got shape {x.shape}")


def family_means(res: Results, families: Optional[Sequence[str]] = None) -> dict:
    """pi(u) for each family: mean over runs and items (proposal §3)."""
    fams = list(res) if families is None else list(families)
    return {u: float(_as_2d(res[u]).mean()) for u in fams}


def f_score(res: Results, families: Optional[Sequence[str]] = None) -> float:
    """Overall success f = (1/k) sum_u pi(u), families equally weighted (proposal §3).

    ``families`` restricts the average (default: all keys of ``res``).
    """
    pi = family_means(res, families)
    if not pi:
        raise ValueError("no families")
    return float(np.mean(list(pi.values())))


def f_from_pi(pi: dict, families: Optional[Sequence[str]] = None):
    """f from a pi-dict whose values may be scalars or replicate arrays (vectorised)."""
    fams = list(pi) if families is None else list(families)
    return sum(pi[u] for u in fams) / len(fams)


def _check_paired(systems: Sequence[Results], families: Sequence[str]) -> dict:
    n = {}
    for u in families:
        sizes = {_as_2d(s[u]).shape[1] for s in systems}
        if len(sizes) != 1:
            raise ValueError(f"family {u!r}: systems have different item counts {sizes}; "
                             "paired comparison needs the same sealed items")
        n[u] = sizes.pop()
    return n


def paired_bootstrap(stat_fn: Callable[[list], np.ndarray], systems: Sequence[Results],
                     n_boot: int = 2000, rng: Optional[np.random.Generator] = None,
                     families: Optional[Sequence[str]] = None) -> np.ndarray:
    """Paired percentile bootstrap over items (within family) and runs.

    Each replicate draws, for every family, ONE multiset of item indices (with replacement,
    stratified by family) and applies it to every system, so comparisons stay paired
    (Table 1 caption: "bootstrap interval over items and runs"). When outcome arrays are
    2-D ``(n_runs, n_items)`` the runs are also resampled with replacement; systems with
    the same number of runs share the run indices (paired runs), others get their own.

    ``stat_fn(pis)`` receives a list (one per system) of dicts ``family -> array (B,)`` of
    replicate family means and must return an array of shape ``(B,)`` or ``(B, m)``
    (it must therefore be written with numpy broadcasting). Returns that array.
    Implementation: item resampling is done with multinomial count weights, so all systems
    and runs of a family are handled by one matrix product.
    """
    rng = np.random.default_rng() if rng is None else rng
    systems = list(systems)
    fams = list(systems[0]) if families is None else list(families)
    n_items = _check_paired(systems, fams)
    run_counts = [_as_2d(s[fams[0]]).shape[0] for s in systems]
    # one run-index matrix per distinct run count (shared across systems => paired runs)
    run_idx = {}
    for r in sorted(set(run_counts)):
        run_idx[r] = rng.integers(0, r, size=(n_boot, r)) if r > 1 else None
    pis = [dict() for _ in systems]
    cols = np.arange(n_boot)
    for u in fams:
        n = n_items[u]
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)  # (B, n)
        blocks = [_as_2d(s[u]) for s in systems]
        stacked = np.concatenate(blocks, axis=0)  # (sum R, n)
        means = counts @ stacked.T / n  # (B, sum R)
        start = 0
        for i, blk in enumerate(blocks):
            r = blk.shape[0]
            m = means[:, start:start + r]  # (B, r)
            start += r
            if r == 1:
                pis[i][u] = m[:, 0]
            else:
                pis[i][u] = m[cols[:, None], run_idx[r]].mean(axis=1)
    return np.asarray(stat_fn(pis))


def point_stat(stat_fn: Callable[[list], np.ndarray], systems: Sequence[Results],
               families: Optional[Sequence[str]] = None) -> np.ndarray:
    """Evaluate ``stat_fn`` on the observed data (pi-dicts hold arrays of shape (1,))."""
    fams = list(systems[0]) if families is None else list(families)
    pis = [{u: np.array([_as_2d(s[u]).mean()]) for u in fams} for s in systems]
    out = np.asarray(stat_fn(pis))
    return out[0]


def percentile_lb(reps: np.ndarray, level: float = 0.95) -> np.ndarray:
    """Lower end of the two-sided percentile interval (2.5th percentile for 95%).

    NaN replicates are kept and make the LB NaN only if more than half are NaN; otherwise
    they are counted as failures by placing them at -inf (conservative)."""
    r = np.asarray(reps, dtype=float)
    q = 100 * (1 - level) / 2
    nan = np.isnan(r)
    if nan.any():
        if nan.mean(axis=0).max() > 0.5:
            return np.full(r.shape[1:], np.nan) if r.ndim > 1 else np.nan
        r = np.where(nan, -np.inf, r)
    return np.percentile(r, q, axis=0)


def selection_bar(se: float, n_candidates: int, alpha: float = 0.05) -> float:
    """Bar SE * sqrt(2 ln(N/alpha)) a best-of-N measured gain must clear (notes Prop. 6a;
    proposal §3). With N=1 it is still sqrt(2 ln(1/alpha)) SE (sub-Gaussian bound)."""
    if n_candidates < 1:
        raise ValueError("n_candidates must be >= 1")
    return float(se * np.sqrt(2.0 * np.log(n_candidates / alpha)))


def paired_gain_se(res_new: Results, res_old: Results,
                   families: Optional[Sequence[str]] = None) -> float:
    """Standard error of the paired overall gain Delta f = f_new - f_old.

    Delta f = (1/k) sum_u mean_i d_u(i) with d_u(i) = new_u(i) - old_u(i) on the same items,
    so SE^2 = (1/k^2) sum_u Var(d_u)/n_u (sample variance, ddof=1). With 2-D arrays the
    per-item difference is first averaged over runs (runs treated as fixed repeats).
    """
    fams = list(res_new) if families is None else list(families)
    var = 0.0
    for u in fams:
        d = _as_2d(res_new[u]).mean(axis=0) - _as_2d(res_old[u]).mean(axis=0)
        if d.size < 2:
            raise ValueError("need at least 2 items per family")
        var += d.var(ddof=1) / d.size
    return float(np.sqrt(var) / len(fams))
