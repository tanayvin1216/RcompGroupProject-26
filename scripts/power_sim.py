"""Planning simulation for the §7 power statements of the proposal (simulated data only).

Assumptions (stated, not measured):
  * k = 5 core families; mean base solve rate 0.4 per family (C4 uses 0.30..0.50).
  * Item heterogeneity: item i of a family has latent difficulty a_i ~ N(mu, SIGMA_ITEM^2)
    on the logit scale (SIGMA_ITEM = 1.0); a system with family rate p solves it with
    probability expit(a_i + b(p)), b chosen so the population rate equals p. Outcomes of
    different systems are independent given a_i. Pairing therefore comes only from shared
    item difficulty (moderate positive correlation between systems).
  * C1: per-run f ~ Normal(mu_arm, sd) with equal sd in both arms; one checkpoint;
    margin expressed in between-run sd units.
  * C2: additive hybrid game, v(S) = f0 + G*(s*[B in S] + (1-s)/2*([P in S] + [K in S])),
    so phi_B = s*G; G = 18 points; all 8 hybrids scored on the same sealed items.
  * C3: 2 tool-relevant families (2 x 300 = 600 items at full size); version q gains 20
    points on every family under T1; under T2a/T2b/T3 the gain on tool-relevant families is
    retention * 20, elsewhere 20.
  * C4: base rates (0.30, 0.35, 0.40, 0.45, 0.50); W: clusters {f0,f1,f2} and {f3,f4},
    within-cluster weight 0.6, between 0.1. Generalist: +10 on every family. Strongest-family
    specialist: +30 on f4. One-cluster specialist: +15 on f3 and f4 (strong cluster).
  * Gate: 80-item development set (16 per family) reused; 3 useless candidates (true rate
    equal to the incumbent's); the bar uses fresh acceptance items for each candidate.
  * Regression alarm: one family drops by 15 or 10 points on fresh acceptance items;
    exact one-sided McNemar at alpha = 0.05.
Usage: python scripts/power_sim.py [--n-sims 200] [--n-boot 500] [--seed 0]
Writes results/power_sim.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import lru_cache

import numpy as np
from scipy import optimize, special
from scipy import stats as sps

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsi.stats.criteria import ALL_COALITIONS, c2, c3, c4  # noqa: E402
from rsi.stats.gate import keep_if_better, regression_alarm, statistical_gate  # noqa: E402

K = 5
FAMS = [f"f{i}" for i in range(K)]
BASE = 0.4
SIGMA_ITEM = 1.0
ALPHA = 0.05
SIZES = {"full": {"sealed": 300, "accept": 100, "runs": 5},
         "fallback": {"sealed": 150, "accept": 50, "runs": 3}}

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(80)
_GH_W = _GH_W / _GH_W.sum()


def _pop_rate(m):
    return float(np.sum(_GH_W * special.expit(m + SIGMA_ITEM * _GH_X)))


@lru_cache(maxsize=None)
def offset(p: float) -> float:
    """Logit offset m with population mean rate p for a ~ N(m, SIGMA_ITEM^2)."""
    return optimize.brentq(lambda m: _pop_rate(m) - p, -20, 20)


def items(rng, n):
    return SIGMA_ITEM * rng.standard_normal(n)  # centred item effects


def draw(rng, z, p):
    return (rng.random(z.size) < special.expit(z + offset(round(p, 6)))).astype(float)


def system(rng, Z, rates):
    return {u: draw(rng, Z[u], rates[u]) for u in Z}


# ----------------------------------------------------------------------------- C1
def c1_margin(runs, rng, n_sims=20000):
    grid = np.arange(0.0, 4.01, 0.05)
    power = []
    for d in grid:
        a = rng.standard_normal((n_sims, runs)) + d
        b = rng.standard_normal((n_sims, runs))
        p = sps.ttest_ind(a, b, axis=1, equal_var=False, alternative="greater").pvalue
        power.append(np.mean(p < ALPHA))
    power = np.array(power)
    i = np.flatnonzero(power >= 0.8)[0]
    d = grid[i - 1] + (0.8 - power[i - 1]) / (power[i] - power[i - 1]) * (grid[i] - grid[i - 1])
    return float(d)


# ----------------------------------------------------------------------------- C2
def c2_rate(share, n, n_sims, n_boot, rng, gain=0.18):
    passes = []
    for _ in range(n_sims):
        Z = {u: items(rng, n) for u in FAMS}
        hyb = {}
        for c in ALL_COALITIONS:
            v = BASE + gain * (share * ("B" in c) + (1 - share) / 2 * (("P" in c) + ("K" in c)))
            hyb[c] = system(rng, Z, {u: v for u in FAMS})
        passes.append(c2(hyb, n_boot=n_boot, rng=rng)["passed"])
    return float(np.mean(passes))


# ----------------------------------------------------------------------------- C3
def c3_rate(retention, n, n_sims, n_boot, rng, gain=0.20, retain=0.5, n_rel=2):
    rel = FAMS[:n_rel]
    passes = []
    for _ in range(n_sims):
        Z = {u: items(rng, n) for u in FAMS}
        res = {}
        for t in ("T1", "T2a", "T2b", "T3"):
            res[("p", t)] = system(rng, Z, {u: BASE for u in FAMS})
            g = {u: (gain if (t == "T1" or u not in rel) else retention * gain) for u in FAMS}
            res[("q", t)] = system(rng, Z, {u: BASE + g[u] for u in FAMS})
        passes.append(c3(res, rel, FAMS, n_boot=n_boot, rng=rng, retain=retain)["passed"])
    return float(np.mean(passes))


# ----------------------------------------------------------------------------- C4
C4_BASE = dict(zip(FAMS, [0.30, 0.35, 0.40, 0.45, 0.50]))
C4_W = np.full((K, K), 0.1)
C4_W[np.ix_([0, 1, 2], [0, 1, 2])] = 0.6
C4_W[np.ix_([3, 4], [3, 4])] = 0.6
np.fill_diagonal(C4_W, 0.0)
C4_CASES = {"generalist_+10": {u: 0.10 for u in FAMS},
            "strongest_family_+30": {u: (0.30 if u == "f4" else 0.0) for u in FAMS},
            "one_cluster_+15": {u: (0.15 if u in ("f3", "f4") else 0.0) for u in FAMS}}


def c4_rate(case, n, n_sims, n_boot, rng):
    passes = []
    for _ in range(n_sims):
        Z = {u: items(rng, n) for u in FAMS}
        p = system(rng, Z, C4_BASE)
        q = system(rng, Z, {u: C4_BASE[u] + C4_CASES[case][u] for u in FAMS})
        passes.append(c4(p, q, C4_W, FAMS, n_boot=n_boot, rng=rng)["passed"])
    return float(np.mean(passes))


# ----------------------------------------------------------------------------- gate
def gate_rates(n_acc, n_sims, rng, n_dev=80, n_cand=3):
    per_dev = n_dev // K
    kib, bar = [], []
    for _ in range(n_sims):
        Zd = {u: items(rng, per_dev) for u in FAMS}
        old_dev = system(rng, Zd, {u: BASE for u in FAMS})
        kib.append(any(keep_if_better(system(rng, Zd, {u: BASE for u in FAMS}), old_dev)["commit"]
                       for _ in range(n_cand)))
        ok = False
        for _ in range(n_cand):
            Za = {u: items(rng, n_acc) for u in FAMS}
            old = system(rng, Za, {u: BASE for u in FAMS})
            new = system(rng, Za, {u: BASE for u in FAMS})
            ok |= statistical_gate(new, old, n_cand, ALPHA)["commit"]
        bar.append(ok)
    return float(np.mean(kib)), float(np.mean(bar))


def alarm_rate(drop, n_acc, n_sims, rng):
    hits = []
    for _ in range(n_sims):
        Z = {u: items(rng, n_acc) for u in FAMS}
        old = system(rng, Z, {u: BASE for u in FAMS})
        new = system(rng, Z, {u: (BASE - drop if u == "f0" else BASE) for u in FAMS})
        hits.append("f0" in regression_alarm(new, old, ALPHA)["fired_on"])
    return float(np.mean(hits))


def run(size, n_sims, n_boot, rng):
    s = SIZES[size]
    out = {"sizes": s}
    out["C1_margin_sd_at_80pct"] = {f"{s['runs']}_runs": c1_margin(s["runs"], rng),
                                    "8_runs": c1_margin(8, rng)}
    out["C2_pass_rate_by_brain_share"] = {str(sh): c2_rate(sh, s["sealed"], n_sims, n_boot, rng)
                                          for sh in (0.5, 0.6, 0.7)}
    out["C3_pass_rate"] = {
        "full_retention": c3_rate(1.0, s["sealed"], n_sims, n_boot, rng),
        "half_retention": c3_rate(0.5, s["sealed"], n_sims, n_boot, rng),
        "full_retention_draft_80pct_rule": c3_rate(1.0, s["sealed"], n_sims, n_boot, rng, retain=0.8)}
    out["C4_pass_rate"] = {c: c4_rate(c, s["sealed"], n_sims, n_boot, rng) for c in C4_CASES}
    kib, bar = gate_rates(s["accept"], max(n_sims, 1000), rng)
    out["useless_best_of_3_commit_rate"] = {"keep_if_better": kib, "statistical_bar": bar}
    out["regression_alarm_detection"] = {f"drop_{int(d*100)}": alarm_rate(d, s["accept"], max(n_sims, 1000), rng)
                                         for d in (0.15, 0.10)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-sims", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", nargs="+", default=list(SIZES))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results",
                                                   "power_sim.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    results = {"assumptions": {"base_rate": BASE, "sigma_item_logit": SIGMA_ITEM, "k": K,
                               "alpha": ALPHA, "n_sims": a.n_sims, "n_boot": a.n_boot,
                               "seed": a.seed}}
    for size in a.sizes:
        results[size] = run(size, a.n_sims, a.n_boot, rng)
    results["runtime_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(results, fh, indent=2)

    rows = []
    for size in a.sizes:
        r = results[size]
        for sec, vals in r.items():
            if sec == "sizes":
                continue
            for k, v in vals.items():
                rows.append((size, sec, k, v))
    w = max(len(f"{x[1]}.{x[2]}") for x in rows)
    print(f"{'size':9s} {'quantity':{w}s}  value")
    for size, sec, k, v in rows:
        print(f"{size:9s} {sec + '.' + k:{w}s}  {v:.3f}")
    print(f"runtime {results['runtime_s']} s; wrote {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
