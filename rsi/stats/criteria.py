"""The four pre-registered criteria (proposal Table 1, §4) and planted-case calibration.

Conventions (Table 1 caption): LB is the lower end of the two-sided 95% percentile bootstrap
interval over items (within family, paired across systems) and runs; a criterion is not met
when Delta f is not significantly positive, implemented as LB(Delta f) > 0 under the same
bootstrap replicates.
"""
from __future__ import annotations

import inspect
import itertools
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import stats as sps

from .core import (_as_2d, f_from_pi, f_score, paired_bootstrap, percentile_lb, point_stat)

PLAYERS = ("B", "P", "K")


# ----------------------------------------------------------------------------- C1
def c1(loop_f: dict, base_f: dict, alpha: float = 0.05,
       rounds: Optional[Sequence[int]] = (3, 6)) -> dict:
    """C1 random superiority (Table 1): per checkpoint round, one-sided Welch test of
    H0: E f(loop) - E f(baseline) <= 0 over runs; pass iff H0 is rejected at alpha at
    EVERY round (intersection-union test, Berger 1982 [31]; no multiplicity correction is
    needed for an IUT).

    loop_f, base_f: round -> array of per-run f values (sealed items). ``rounds`` defaults
    to (3, 6); pass None to use every round present in both dicts.
    """
    rs = sorted(set(loop_f) & set(base_f)) if rounds is None else list(rounds)
    per = {}
    for r in rs:
        a = np.asarray(loop_f[r], float)
        b = np.asarray(base_f[r], float)
        if a.size < 2 or b.size < 2:
            raise ValueError(f"round {r}: Welch test needs >= 2 runs per arm")
        t = sps.ttest_ind(a, b, equal_var=False, alternative="greater")
        va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
        df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1)) if va + vb > 0 else np.nan
        # both arms with zero spread (e.g. a run-resample drawing one run three times): the
        # Welch test is undefined; count it conservatively as not rejected
        p = float(t.pvalue) if np.isfinite(t.pvalue) else 1.0
        per[r] = {"delta": float(a.mean() - b.mean()), "t": float(t.statistic), "df": float(df),
                  "p": p, "rejected": bool(p < alpha), "n_loop": a.size, "n_base": b.size}
    passed = bool(rs) and all(per[r]["rejected"] for r in rs)
    return {"criterion": "C1", "rounds": per, "p_max": max(per[r]["p"] for r in rs),
            "alpha": alpha, "passed": passed}


# ----------------------------------------------------------------------------- C2
def _key(s) -> frozenset:
    return frozenset(s)


def shapley_brain(v: dict) -> dict:
    """Shapley values of the 3-player game with players "B","P","K" (Table 1, C2; [29]).

    v: frozenset -> value (f of the hybrid taking components in S from version q, the rest
    from p). Values may be scalars or arrays (vectorised over bootstrap replicates).
    phi_B = 1/3[v(B)-v(0)] + 1/6[v(BP)-v(P)] + 1/6[v(BK)-v(K)] + 1/3[v(BPK)-v(PK)], and
    likewise for P, K. Efficiency: phi_B + phi_P + phi_K = v(BPK) - v(0).
    """
    vv = {_key(k): val for k, val in v.items()}
    n = len(PLAYERS)
    out = {}
    from math import factorial
    for i in PLAYERS:
        others = [p for p in PLAYERS if p != i]
        phi = 0.0
        for r in range(n):
            for S in itertools.combinations(others, r):
                wgt = factorial(r) * factorial(n - r - 1) / factorial(n)
                phi = phi + wgt * (vv[frozenset(S) | {i}] - vv[frozenset(S)])
        out[i] = phi
    return out


ALL_COALITIONS = [frozenset(c) for r in range(4) for c in itertools.combinations(PLAYERS, r)]


def c2(hybrids: dict, n_boot: int = 2000, rng: Optional[np.random.Generator] = None,
       families: Optional[Sequence[str]] = None, level: float = 0.95) -> dict:
    """C2 brain attribution (Table 1): pass iff LB(phi_B - Delta f/2) > 0 and Delta f is
    significantly positive (LB(Delta f) > 0), Delta f = v(BPK) - v(0).

    hybrids: frozenset (subset of {"B","P","K"}) -> sealed results of that hybrid; all 8
    coalitions required. v(S) = f of hybrid S. Reports brain share phi_B / Delta f.
    """
    hyb = {_key(k): val for k, val in hybrids.items()}
    missing = [c for c in ALL_COALITIONS if c not in hyb]
    if missing:
        raise ValueError(f"C2 needs all 8 hybrids; missing {missing}")
    systems = [hyb[c] for c in ALL_COALITIONS]
    fams = list(systems[0]) if families is None else list(families)

    def stat(pis):
        v = {c: f_from_pi(pis[j], fams) for j, c in enumerate(ALL_COALITIONS)}
        phi = shapley_brain(v)
        df = v[frozenset(PLAYERS)] - v[frozenset()]
        return np.stack([phi["B"] - 0.5 * df, df, phi["B"], phi["P"], phi["K"]], axis=-1)

    pt = point_stat(stat, systems, fams)
    reps = paired_bootstrap(stat, systems, n_boot, rng, fams)
    lb = percentile_lb(reps, level)
    stat_val, df, phiB, phiP, phiK = pt
    passed = bool(lb[0] > 0 and lb[1] > 0)
    return {"criterion": "C2", "statistic": float(stat_val), "lb": float(lb[0]),
            "delta_f": float(df), "delta_f_lb": float(lb[1]),
            "phi": {"B": float(phiB), "P": float(phiP), "K": float(phiK)},
            "brain_share": float(phiB / df) if df != 0 else float("nan"),
            "v": {"".join(sorted(c)) or "0": f_score(hyb[c], fams) for c in ALL_COALITIONS},
            "n_boot": n_boot, "passed": passed}


# ----------------------------------------------------------------------------- C3
TOOLKITS = ("T1", "T2a", "T2b", "T3")


def tool_relevant_families(res_T1: dict, res_T3: dict, alpha: float = 0.05,
                           families: Optional[Sequence[str]] = None) -> dict:
    """Families on which the final agent scores differently with T1 than with T3 (Table 1
    caption). Test: exact two-sided McNemar test (binomial test on discordant pairs) on
    the paired per-item outcomes, at level alpha per family. 2-D (runs, items) arrays are
    flattened run by run (each run-item pair is one pair).

    Returns {"families": [...relevant...], "tests": {u: {b, c, p, diff}}}.
    """
    fams = list(res_T1) if families is None else list(families)
    tests, rel = {}, []
    for u in fams:
        a = _as_2d(res_T1[u]).ravel()
        b = _as_2d(res_T3[u]).ravel()
        if a.shape != b.shape:
            raise ValueError(f"{u}: T1 and T3 not paired")
        n10 = int(np.sum((a > 0.5) & (b < 0.5)))
        n01 = int(np.sum((a < 0.5) & (b > 0.5)))
        p = 1.0 if n10 + n01 == 0 else float(sps.binomtest(n10, n10 + n01, 0.5).pvalue)
        tests[u] = {"t1_only": n10, "t3_only": n01, "p": p, "diff": float(a.mean() - b.mean())}
        if p < alpha:
            rel.append(u)
    return {"families": rel, "tests": tests, "alpha": alpha}


def c3(res: dict, tool_relevant: Sequence[str], all_families: Sequence[str],
       alpha: float = 0.05, n_boot: int = 2000, rng: Optional[np.random.Generator] = None,
       level: float = 0.95, require_gain: bool = True, retain: float = 0.5,
       rule: str = "registered") -> dict:
    """C3 tool independence (Table 1; ``rule="repaired"``: PREREG Addendum 2).

    res: (version in {"p","q"}, toolkit in {"T1","T2a","T2b","T3"}) -> sealed results.
    delta_T = f(q, T) - f(p, T).
    Pass iff
      (i)  LB(delta_T2 - delta_T1/2) > 0 for BOTH T2a and T2b, computed on the tool-relevant
           families only (f averaged over those families, equally weighted);
      (ii) delta_T3 > 0 one-sided at alpha, on all families: bootstrap alpha-quantile
           (5th percentile for alpha=0.05) > 0;
      (iii) if ``require_gain``: Delta f significantly positive (Table 1 caption), taken as
           LB(delta_T1 on all families) > 0 -- the gain in the agent's native toolkit.
    ``retain`` is the required share (1/2, the majority rule of §4; the earlier draft used 0.8).
    If ``tool_relevant`` is empty, C3 reduces to the no-tool test (proposal §9) plus (iii);
    the result then has ``reduced=True``.

    ``rule="repaired"`` (PREREG Addendum 2, after the Phase 2 stop-and-fix point): pass iff
      (i)  delta_T3 > 0 one-sided at alpha (unchanged), AND
      (ii) for BOTH T2a and T2b the UPPER end (e.g. 97.5th percentile) of the bootstrap
           interval of delta_T2 - retain*delta_T1 on tool-relevant families is >= 0
           (no significant swap loss), AND
      (iii) if ``require_gain``: Delta f significantly positive evaluated on T3 (the tool-free
           gain), LB(delta_T3 on all families) > 0 -- so a system is not failed merely because
           delta_T1 is near zero at a tool ceiling.
    With no tool-relevant families it reduces to (i) and (iii). Also reported for both rules:
    delta_T1/T2a/T2b/T3 on all families.
    """
    if rule not in ("registered", "repaired"):
        raise ValueError("rule must be 'registered' or 'repaired'")
    rel = list(tool_relevant)
    allf = list(all_families)
    reduced = len(rel) == 0
    keys = [(v, t) for v in ("p", "q") for t in TOOLKITS]
    missing = [k for k in keys if k not in res]
    needed = [k for k in keys if (not reduced or k[1] in ("T1", "T3"))]
    if any(k in missing for k in needed):
        raise ValueError(f"C3 missing systems {[k for k in needed if k in missing]}")
    keys = needed
    systems = [res[k] for k in keys]
    pos = {k: i for i, k in enumerate(keys)}

    def stat(pis):
        def d(t, fams):
            return f_from_pi(pis[pos[("q", t)]], fams) - f_from_pi(pis[pos[("p", t)]], fams)
        d3 = d("T3", allf)
        d1all = d("T1", allf)
        cols = [d3, d1all]
        if not reduced:
            cols += [d("T2a", allf), d("T2b", allf)]
        if not reduced:
            d1 = d("T1", rel)
            cols += [d("T2a", rel) - retain * d1, d("T2b", rel) - retain * d1,
                     d1, d("T2a", rel), d("T2b", rel)]
        return np.stack(cols, axis=-1)

    pt = point_stat(stat, systems, allf)
    reps = paired_bootstrap(stat, systems, n_boot, rng, allf)
    lb = percentile_lb(reps, level)
    ub = np.percentile(reps, 100 * (1 + level) / 2, axis=0)
    q_alpha = np.percentile(reps[:, 0], 100 * alpha)
    t3_ok = bool(q_alpha > 0)
    if rule == "registered":
        gain_ok = bool(lb[1] > 0) if require_gain else True
        dfv, dflb = float(pt[1]), float(lb[1])
    else:
        gain_ok = bool(lb[0] > 0) if require_gain else True
        dfv, dflb = float(pt[0]), float(lb[0])
    out = {"criterion": "C3", "rule": rule, "reduced": reduced, "tool_relevant": rel,
           "delta_T3": float(pt[0]), "delta_T3_q_alpha": float(q_alpha), "t3_passed": t3_ok,
           "delta_T1": float(pt[1]),
           "delta_f": dfv, "delta_f_lb": dflb, "gain_passed": gain_ok,
           "gain_on": "T1" if rule == "registered" else "T3", "n_boot": n_boot}
    if reduced:
        out["passed"] = t3_ok and gain_ok
        return out
    out.update({"delta_T2a": float(pt[2]), "delta_T2b": float(pt[3])})
    if rule == "registered":
        t2a_ok, t2b_ok = bool(lb[4] > 0), bool(lb[5] > 0)
    else:
        t2a_ok, t2b_ok = bool(ub[4] >= 0), bool(ub[5] >= 0)
    out.update({"stat_T2a": float(pt[4]), "lb_T2a": float(lb[4]), "ub_T2a": float(ub[4]), "t2a_passed": t2a_ok,
                "stat_T2b": float(pt[5]), "lb_T2b": float(lb[5]), "ub_T2b": float(ub[5]), "t2b_passed": t2b_ok,
                "delta_T1_rel": float(pt[6]), "delta_T2a_rel": float(pt[7]),
                "delta_T2b_rel": float(pt[8]),
                "passed": t2a_ok and t2b_ok and t3_ok and gain_ok})
    return out


# ----------------------------------------------------------------------------- C4
def _subsets(k: int):
    for r in range(1, k // 2 + 1):
        yield from itertools.combinations(range(k), r)


def _cheeger_vec(P: np.ndarray, W: np.ndarray):
    """P: (k, ...) success rates (may carry replicate axes). Returns (h, argmin index list)."""
    k = W.shape[0]
    subsets = list(_subsets(k))
    vals = []
    for U in subsets:
        inU = np.zeros(k, bool)
        inU[list(U)] = True
        tot = 0.0
        for u in np.flatnonzero(inU):
            for v in np.flatnonzero(~inU):
                if W[u, v] != 0:
                    tot = tot + W[u, v] * np.minimum(P[u], P[v])
        vals.append(np.zeros_like(P[0]) + tot / len(U))
    vals = np.stack(vals, axis=0)
    return vals.min(axis=0), vals.argmin(axis=0), subsets


def cheeger(pi: dict, W: np.ndarray, families: Sequence[str]) -> dict:
    """Edge expansion of the task graph (Table 1, C4; Chung [30]):
    h = min_{U: 1<=|U|<=floor(k/2)} (1/|U|) sum_{u in U, v not in U} W(u,v) min{pi(u),pi(v)}.
    W is indexed in the order of ``families``; pi values may be scalars or arrays.
    Returns {"h", "argmin": [families in the minimising U]} (argmin for scalar input).
    """
    fams = list(families)
    W = np.asarray(W, float)
    if W.shape != (len(fams), len(fams)):
        raise ValueError("W shape does not match families")
    P = np.stack([np.asarray(pi[u], float) for u in fams], axis=0)
    h, am, subsets = _cheeger_vec(P, W)
    if np.ndim(h) == 0:
        return {"h": float(h), "argmin": [fams[i] for i in subsets[int(am)]]}
    return {"h": h, "argmin": None}


def c4(res_p: dict, res_q: dict, W: np.ndarray, families: Sequence[str],
       n_boot: int = 2000, rng: Optional[np.random.Generator] = None,
       level: float = 0.95) -> dict:
    """C4 Cheeger expansion (Table 1): pass iff LB(Delta h / h_p - (1/2) Delta f / f_p) > 0
    and LB(Delta f) > 0. h, f computed from sealed pi of version p and q on ``families``
    with the frozen graph W (Phase 1). Replicates with h_p = 0 or f_p = 0 give NaN and are
    counted as failures by ``percentile_lb``.
    """
    fams = list(families)
    W = np.asarray(W, float)

    def stat(pis):
        Pp = np.stack([pis[0][u] for u in fams])
        Pq = np.stack([pis[1][u] for u in fams])
        hp, _, _ = _cheeger_vec(Pp, W)
        hq, _, _ = _cheeger_vec(Pq, W)
        fp, fq = Pp.mean(0), Pq.mean(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(hp > 0, (hq - hp) / hp, np.nan) - 0.5 * np.where(fp > 0, (fq - fp) / fp, np.nan)
        return np.stack([s, fq - fp, hp, hq], axis=-1)

    pt = point_stat(stat, [res_p, res_q], fams)
    reps = paired_bootstrap(stat, [res_p, res_q], n_boot, rng, fams)
    lb = percentile_lb(reps, level)
    cp = cheeger({u: _as_2d(res_p[u]).mean() for u in fams}, W, fams)
    cq = cheeger({u: _as_2d(res_q[u]).mean() for u in fams}, W, fams)
    fp = f_score(res_p, fams)
    passed = bool(np.isfinite(lb[0]) and lb[0] > 0 and lb[1] > 0)
    return {"criterion": "C4", "statistic": float(pt[0]), "lb": float(lb[0]),
            "h_p": cp["h"], "h_q": cq["h"], "cut_p": cp["argmin"], "cut_q": cq["argmin"],
            "f_p": fp, "delta_f": float(pt[1]), "delta_f_lb": float(lb[1]),
            "n_boot": n_boot, "passed": passed}


# ----------------------------------------------------------------------------- calibration
def _is_results(d) -> bool:
    return (isinstance(d, dict) and len(d) > 0 and all(isinstance(k, str) for k in d)
            and all(isinstance(v, np.ndarray) for v in d.values()))


def _is_run_series(d) -> bool:
    return (isinstance(d, dict) and len(d) > 0
            and all(isinstance(k, (int, np.integer)) for k in d)
            and all(isinstance(v, np.ndarray) and v.ndim == 1 for v in d.values()))


def _resample(obj, idx_fn, run_idx_fn, rng):
    if _is_results(obj):
        out = {}
        for u, a in obj.items():
            x = a[..., idx_fn(u, a.shape[-1])]
            if x.ndim == 2 and x.shape[0] > 1:
                x = x[run_idx_fn(x.shape[0])]
            out[u] = x
        return out
    if _is_run_series(obj):
        n = {v.size for v in obj.values()}
        if len(n) != 1:
            return {r: v[rng.integers(0, v.size, v.size)] for r, v in obj.items()}
        m = n.pop()
        idx = rng.integers(0, m, m)
        return {r: v[idx] for r, v in obj.items()}
    if isinstance(obj, dict):
        return {k: _resample(v, idx_fn, run_idx_fn, rng) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)) and not all(isinstance(x, str) for x in obj):
        return type(obj)(_resample(v, idx_fn, run_idx_fn, rng) for v in obj)
    return obj


def criteria_pass_rate(criterion: Callable[..., dict], inputs: dict, n_outer: int = 200,
                       n_inner: int = 300, rng: Optional[np.random.Generator] = None,
                       flags: Sequence[str] = ()) -> dict:
    """Planted-case calibration (proposal §5 Phase 2: "pass rates come from resampling
    items and seeds"; H1).

    Two nested levels, deliberately distinct:
      * OUTER: each of ``n_outer`` replicates draws a NEW data set from the planted case by
        resampling items with replacement within family (one index draw per family, applied
        to every results dict in ``inputs`` so systems stay paired) and, for 2-D
        (runs, items) arrays or ``round -> per-run array`` dicts (C1), resampling runs.
      * INNER: the criterion is then run on that data set, and its own bootstrap (``n_inner``
        replicates) computes the LB that drives the pass/fail decision.
    Returns the fraction of outer data sets on which the criterion PASSES, plus the rate at
    which each boolean key named in ``flags`` is true in the criterion's output (so
    comparators can be scored on exactly the same outer data sets).
    Item indices are drawn once per (family, item count) per outer replicate, so results
    dicts of the same size (e.g. all sealed systems) stay paired while a smaller set (e.g.
    the development set) gets its own draw.

    ``inputs`` are the criterion's keyword arguments. Results dicts are detected as
    ``dict[str, ndarray]``; other values (W, family lists, alpha) are passed unchanged.
    Note: the outer bootstrap draws from the empirical distribution of one planted data
    set; when the planted case can be regenerated from a simulator, regenerating it is the
    more faithful alternative (see scripts/power_sim.py).
    """
    rng = np.random.default_rng() if rng is None else rng
    params = inspect.signature(criterion).parameters
    passes = []
    flag_hits = {k: [] for k in flags}
    for _ in range(n_outer):
        item_cache = {}

        def idx_fn(u, n):
            if (u, n) not in item_cache:
                item_cache[(u, n)] = rng.integers(0, n, n)
            return item_cache[(u, n)]
        run_cache = {}

        def run_idx_fn(r):
            if r not in run_cache:
                run_cache[r] = rng.integers(0, r, r)
            return run_cache[r]

        kw = _resample(inputs, idx_fn, run_idx_fn, rng)
        if "n_boot" in params:
            kw["n_boot"] = n_inner
        if "rng" in params:
            kw["rng"] = rng
        out = criterion(**kw)
        passes.append(bool(out["passed"]))
        for k in flags:
            v = out.get(k)
            flag_hits[k].append(np.nan if v is None else float(bool(v)))
    p = np.array(passes)
    res = {"pass_rate": float(p.mean()), "n_outer": n_outer, "n_inner": n_inner,
           "mc_se": float(np.sqrt(p.mean() * (1 - p.mean()) / n_outer))}
    for k in flags:
        arr = np.array(flag_hits[k], float)
        res[f"{k}_rate"] = float(np.nanmean(arr)) if np.isfinite(arr).any() else None
    return res
