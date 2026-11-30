"""Frozen analysis script (PREREG.md): experiment result files -> results/summary.json,
results/tables.md and results/figures/*.png, using rsi.stats only (numpy/scipy/matplotlib).

Every section skips gracefully: when its inputs are missing or partial it records
{"status": "not run", "reason": ...}; an unexpected error records {"status": "error"} and the
other sections still run. Deterministic (seeded). Usage:
    python scripts/analyze.py [--results results] [--outer 200] [--inner 300] [--quick]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import traceback

import numpy as np
from scipy import stats as sps

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rsi.stats import graph as SG  # noqa: E402
from rsi.stats.core import f_from_pi, f_score, paired_bootstrap, percentile_lb, point_stat  # noqa: E402
from rsi.stats.criteria import (c1, c2, c3, c4, criteria_pass_rate,  # noqa: E402
                                tool_relevant_families)
from rsi.stats.dynamics import (fit_J, fit_rho_scalar, gain_matrix_diagnostics,  # noqa: E402
                                logit_level, partial_spearman, rho_bootstrap, speedup)
from rsi.stats.gate import keep_if_better, statistical_gate, structural_gate  # noqa: E402
from rsi.types import CORE_FAMILIES  # noqa: E402

# Pre-registered thresholds (PREREG.md); alpha and sizes are read from configs/fallback.yaml.
H1_PASS, H1_FAIL = 0.80, 0.05
H4_KEEP_BAD, H4_LOSE_GOOD, H4_HARM_POINTS = 0.05, 0.20, 0.20
N_BOOT = 2000
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
HYB_KEYS = {"": frozenset(), "B": frozenset("B"), "P": frozenset("P"), "K": frozenset("K"),
            "BP": frozenset("BP"), "BK": frozenset("BK"), "PK": frozenset("PK"), "BPK": frozenset("BPK")}


# ----------------------------------------------------------------------------- helpers
class NotRun(Exception):
    pass


def load(path):
    if not os.path.exists(path):
        raise NotRun(f"missing {path}")
    try:
        return json.load(open(path))
    except json.JSONDecodeError as e:  # file being written right now
        raise NotRun(f"unreadable {path}: {e}")


def try_load(path):
    try:
        return load(path)
    except NotRun:
        return None


def arr(res, fams=None):
    """JSON res {family: [0/1]} -> {family: float array} (core families by default)."""
    fams = [u for u in (fams or CORE_FAMILIES) if u in res] if fams is not False else list(res)
    if not fams:
        raise NotRun("res has none of the requested families")
    return {u: np.asarray(res[u], float) for u in fams}


def stack(res_list):
    """List of per-run res -> one res with 2-D (runs, items) arrays."""
    fams = [u for u in res_list[0] if all(u in r for r in res_list)]
    return {u: np.stack([np.asarray(r[u], float) for r in res_list]) for u in fams}


def fmt(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "nan" if not np.isfinite(xf) else f"{xf:.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k) if not isinstance(k, frozenset) else "".join(sorted(k)): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def sealed_gain_lb(p, q, rng, n_boot=N_BOOT):
    fams = [u for u in p if u in q]
    reps = paired_bootstrap(lambda pis: f_from_pi(pis[1], fams) - f_from_pi(pis[0], fams), [p, q], n_boot, rng, fams)
    return float(percentile_lb(reps)), f_score(q, fams) - f_score(p, fams)


def runs_of(R, pattern):
    files = sorted(glob.glob(os.path.join(R, "runs", pattern)), key=lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)])
    out = []
    for f in files:
        if os.path.exists(f + ".lock"):
            continue  # still being written by an experiment process
        d = try_load(f)
        if d is not None:
            d["_file"] = os.path.basename(f)[:-5]
            out.append(d)
    return out


def sealed_round(run, r):
    s = run.get("sealed", {})
    v = s.get(str(r), s.get(r))
    return v


def run_f(run, r, fams=None):
    v = sealed_round(run, r)
    return None if v is None else f_score(arr(v, fams))


def repair_W(W):
    """PREREG Addendum 1: W' = W + w0 on every off-diagonal edge, w0 = mean positive
    off-diagonal entry of the registered W; diagonal stays 0."""
    W = np.asarray(W, float)
    off = ~np.eye(W.shape[0], dtype=bool)
    pos = W[off][W[off] > 0]
    w0 = float(pos.mean()) if pos.size else 0.0
    Wr = W + w0 * off
    return Wr, w0


def get_graphs(R, ctx):
    if "W_reg" not in ctx:
        ph1 = try_load(os.path.join(R, "phase1.json"))
        if not ph1 or "W" not in ph1:
            return None, None
        ctx["W_reg"] = np.array(ph1["W"], float)
        ctx["W_rep"], ctx["w0"] = repair_W(ctx["W_reg"])
    return ctx["W_reg"], ctx["W_rep"]


def h2_effects(h):
    Mm = np.array(h["M_meas"], float)
    Mp = np.array(h["M_pred"], float)
    k = Mm.shape[0]
    iu = np.triu_indices(k, 1)
    a, b = Mm[iu], Mm.T[iu]
    den = np.abs(a) + np.abs(b)
    rel = np.where(den > 0, np.abs(a - b) / np.where(den > 0, den, 1), 0.0)
    off = ~np.eye(k, dtype=bool)
    x, y = Mp[off], Mm[off]
    return {"rel_asym_median": float(np.median(rel)), "rel_asym_max": float(np.max(rel)), "rel_asym": rel,
            "pearson_M_MT": float(np.corrcoef(Mm[off], Mm.T[off])[0, 1]),
            "home_ratio": (np.diag(Mm) / np.diag(Mp)).tolist(),
            "slope": float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else None}


def SG_cheeger(pi, W):
    from rsi.stats.criteria import cheeger
    return cheeger(pi, W, CORE_FAMILIES)


def c4_label(r):
    """Table label for a C4 result: 'undefined (h_p = 0)' instead of a bare fail."""
    if r is None:
        return "–"
    if r.get("undefined"):
        return "undefined (h_p = 0)"
    return "pass" if r["passed"] else "fail"


def c4_both(p, q, R_, ctx, rng, n_boot=N_BOOT):
    """C4 as registered (W) and repaired (W'); NaN statistic (h_p = 0) counts as fail."""
    Wg, Wr = get_graphs(R_, ctx)
    out = {}
    for form, W in (("registered", Wg), ("repaired", Wr)):
        r = dict(c4(p, q, W, CORE_FAMILIES, n_boot=n_boot, rng=rng))
        r["undefined"] = bool(r["h_p"] == 0 or not np.isfinite(r["statistic"]))
        r["passed"] = bool(r["passed"] and not r["undefined"])
        r["label"] = c4_label(r)
        out[form] = r
    return out


# ----------------------------------------------------------------------------- A
def section_A(R, ctx):
    ph1 = load(os.path.join(R, "phase1.json"))
    out, tables = {"status": "ok"}, []
    fams6 = ph1["families"]
    core_idx = [fams6.index(u) for u in CORE_FAMILIES]
    doses = ph1.get("doses")
    h2 = ph1.get("h2")
    if not h2 or not doses:
        raise NotRun("phase1.json has no h2 block yet (partial)")
    prim_key = f"surrogate/dose{doses[0]}"
    prim = h2[prim_key]
    out["primary_key"] = prim_key
    out["h2"] = {k: {kk: v.get(kk) for kk in ("rho", "ci", "p_perm", "sym_p", "sym_frac_within", "symmetric_within_noise",
                                              "rank_passed", "passed", "slope", "pearson")} for k, v in h2.items()}
    rows = [[k + (" (primary)" if k == prim_key else ""), v.get("rho"), f"[{fmt(v['ci'][0])}, {fmt(v['ci'][1])}]",
             v.get("sym_p"), v.get("sym_frac_within"), v.get("slope"), v.get("passed")] for k, v in h2.items()]
    tables.append("### H2: predicted vs measured transfer (20 ordered pairs)\n\n" +
                  md_table(["test", "Spearman rho", "95% CI", "symmetry p", "frac |z|<1.96", "slope", "passed"], rows))
    # scale-free symmetry effect sizes, home ratios and off-diagonal slope per h2 test
    eff = {}
    for k, v in h2.items():
        eff[k] = h2_effects(v)
    out["h2_effects"] = eff
    tables.append("### H2 symmetry effect size and curvature\n\n" + md_table(
        ["test", "median rel. asymmetry", "max rel. asymmetry", "Pearson(M, M^T) off-diag", "off-diag slope meas/pred",
         "home ratio meas/pred (" + ", ".join(CORE_FAMILIES) + ")"],
        [[k, e["rel_asym_median"], e["rel_asym_max"], e["pearson_M_MT"], e["slope"], ", ".join(fmt(x, 2) for x in e["home_ratio"])]
         for k, e in eff.items()]) + "\n\nRelative asymmetry = |M(u,v) - M(v,u)| / (|M(u,v)| + |M(v,u)|) per unordered pair "
        "(0 = symmetric, 1 = opposite or one-sided). Slope and home ratios below 1 mean the first-order prediction overshoots.")
    kap = np.array(ph1["kappa"], float)
    kc = kap[np.ix_(core_idx, core_idx)]
    W = np.array(ph1["W"], float)
    Wr, w0 = repair_W(W)
    ctx["W"], ctx["W_reg"], ctx["W_rep"], ctx["w0"] = Wr, W, Wr, w0
    out["kappa_core"] = kc
    pi0 = dict(zip(CORE_FAMILIES, ph1.get("pi0", [np.nan] * 5)))
    graphs = {}
    for form, M_ in (("registered", W), ("repaired", Wr)):
        ch = SG_cheeger(pi0, M_)
        graphs[form] = {"W": M_, "h_start": ch["h"], "argmin": ch["argmin"]}
    graphs["repaired"]["w0"] = w0
    out["graphs"] = graphs
    tables.append("### kappa (core families, start model)\n\n" + md_table([""] + CORE_FAMILIES, [[u] + list(kc[i]) for i, u in enumerate(CORE_FAMILIES)]))
    for form, g in graphs.items():
        tables.append(f"### W {form}" + (" (frozen graph, Phase 1)" if form == "registered" else f" (Addendum 1: W' = W + w0 off-diagonal, w0 = {fmt(w0, 4)})")
                      + "\n\n" + md_table([""] + CORE_FAMILIES, [[u] + list(g["W"][i]) for i, u in enumerate(CORE_FAMILIES)])
                      + f"\n\nh at the start model (Phase 1 pi0) = {fmt(g['h_start'], 4)}; sparsest cut U = {g['argmin']}"
                      + (f"; w0 = {fmt(w0, 4)}" if form == "repaired" else ""))
    p2 = {"gram": ph1.get("prop2_gram")}
    for k, v in h2.items():
        p2[k] = v.get("prop2")
    out["prop2"] = {k: ({kk: vv for kk, vv in v.items() if kk != "phi"} if v else None) for k, v in p2.items()}
    rows = [[k, v.get("sym_rel_frob"), v.get("ww_vs_kappa2_max"), f"{v.get('triangle_violations')}/{v.get('triangle_triples')}",
             v.get("triangle_max_violation")] for k, v in p2.items() if v]
    tables.append("### Prop. 2 checks\n\n" + md_table(["matrix", "rel. asymmetry", "max |ww - kappa^2|", "triangle violations", "max violation"], rows))
    # transfer length per single-family practice edit (dose 40 mean deltas), w from the gram
    gram = np.array(ph1["gram"], float)[np.ix_(core_idx, core_idx)]
    w = SG.spillover(gram)
    di = len(doses) - 1
    lam = {}
    for name, key, ncol in (("surrogate", "d_sur", 5), ("logit_pi", "d_logit", 5)):
        D = np.array(ph1[key], float)[di][:, :, :ncol].mean(0)  # (5 home, 5)
        lam[name] = {u: SG.transfer_length(dict(zip(CORE_FAMILIES, D[i])), dict(zip(CORE_FAMILIES, w[i])), u)
                     for i, u in enumerate(CORE_FAMILIES)}
    out["transfer_length"] = lam
    tables.append(f"### Transfer length lambda of plain practice (dose {doses[-1]}; Prop. 5 predicts 1)\n\n" +
                  md_table(["home"] + list(lam), [[u] + [lam[n][u] for n in lam] for u in CORE_FAMILIES]))
    # drift
    dr = try_load(os.path.join(R, "phase1_drift.json"))
    if dr and "kappa" in dr:
        k2 = np.array(dr["kappa"], float)[np.ix_(core_idx, core_idx)]
        iu = np.triu_indices(5, 1)
        out["drift"] = {"status": "ok", "max_abs_kappa_change": float(np.nanmax(np.abs(k2 - kc))),
                        "spearman_offdiag": float(sps.spearmanr(kc[iu], k2[iu]).statistic), "brain": dr.get("brain")}
    else:
        out["drift"] = {"status": "not run", "reason": "missing phase1_drift.json"}
    # negative-edge forecast: kappa(u,v) vs measured dose-40 d_pi(u->v)
    dpi = np.array(ph1["d_pi"], float)[di].mean(0)
    off = ~np.eye(5, dtype=bool)
    x, y = kc[off], dpi[off]
    out["edge_forecast"] = {"sign_agreement": float(np.mean(np.sign(x) == np.sign(y))),
                            "spearman": float(sps.spearmanr(x, y).statistic),
                            "n_negative_kappa": int(np.sum(x < 0)),
                            "negative_kappa_with_drop": int(np.sum((x < 0) & (y < 0)))}
    gate = try_load(os.path.join(R, "gate.json"))
    coll = []
    if gate:
        plan = gate.get("collateral_plan", {})
        for n, e in gate.get("edits", {}).items():
            if e.get("type") != "collateral":
                continue
            o, nw = arr(e["old"]["sealed"]), arr(e["new"]["sealed"])
            d = {u: float(nw[u].mean() - o[u].mean()) for u in o}
            worst = min(d, key=d.get)
            coll.append({"edit": n, "predicted_victim": plan.get("predicted_victim"), "most_damaged": worst,
                         "hit": worst == plan.get("predicted_victim"), "deltas": d})
    out["collateral_forecast"] = coll if coll else {"status": "not run"}
    tables.append("### Graph forecasts\n\n" + md_table(
        ["quantity", "value"],
        [["sign agreement kappa vs d_pi (20 pairs)", out["edge_forecast"]["sign_agreement"]],
         ["Spearman kappa vs d_pi", out["edge_forecast"]["spearman"]],
         ["drift: max |kappa_final - kappa_start|", out["drift"].get("max_abs_kappa_change")],
         ["drift: Spearman start vs final", out["drift"].get("spearman_offdiag")]] +
        [[f"collateral {c['edit']}: predicted {c['predicted_victim']}, most damaged {c['most_damaged']}", c["hit"]] for c in coll]))
    # post-hoc: smaller step size
    sm = try_load(os.path.join(R, "phase1_smallstep.json"))
    if sm and sm.get("h2"):
        out["posthoc_smallstep"] = {"label": "POST-HOC check (not pre-registered): step size 10x smaller",
                                    "h2": {k: {**{kk: v.get(kk) for kk in ("rho", "ci", "sym_p", "rank_passed", "symmetric_within_noise", "passed")},
                                               **h2_effects(v)} for k, v in sm["h2"].items()}}
        tables.append("### POST-HOC (not pre-registered): H2 at a 10x smaller step size\n\n" + md_table(
            ["test", "Spearman rho", "95% CI", "symmetry p", "median rel. asymmetry", "slope", "home ratio (mean)"],
            [[k, v.get("rho"), f"[{fmt(v['ci'][0])}, {fmt(v['ci'][1])}]" if v.get("ci") else None, v.get("sym_p"),
              h2_effects(v)["rel_asym_median"], h2_effects(v)["slope"], float(np.mean(h2_effects(v)["home_ratio"]))] for k, v in sm["h2"].items()]))
    else:
        out["posthoc_smallstep"] = {"status": "not run", "reason": "missing phase1_smallstep.json"}
    ctx["h2_primary"] = prim
    ctx["fig1"] = {"kappa": kc, "M_pred": np.array(prim["M_pred"]), "M_meas": np.array(prim["M_meas"]),
                   "M_se": np.array(prim.get("M_se", np.zeros((5, 5)))), "rho": prim["rho"]}
    v = "supported" if prim["passed"] else "not supported"
    e = eff[prim_key]
    rank_txt = "rank part supported" if prim["rank_passed"] else "rank part not supported"
    sym_txt = ("symmetry-within-noise supported" if prim.get("symmetric_within_noise") else "symmetry-within-noise rejected")
    ctx["verdicts"]["H2"] = {"verdict": v, "rank_part": "supported" if prim["rank_passed"] else "not supported",
                             "symmetry_part": "supported" if prim.get("symmetric_within_noise") else "rejected",
                             "reason": f"{rank_txt}, {sym_txt} ({prim_key}: rho={fmt(prim['rho'])} vs 0.7; chi-square p={fmt(prim.get('sym_p'), 3)}; "
                                       f"effect size: median relative asymmetry {fmt(e['rel_asym_median'])}, Pearson(M, M^T)={fmt(e['pearson_M_MT'])}; "
                                       f"off-diagonal slope {fmt(e['slope'])}, mean home ratio {fmt(np.mean(e['home_ratio']))})"}
    return out, tables


# ----------------------------------------------------------------------------- B
def _c1_from_res(loop_res, base_res, alpha=0.05):
    """C1 on per-run sealed results: loop_res/base_res = {round: res with (runs, items) arrays}."""
    lf = {r: np.mean([v.mean(axis=1) for v in loop_res[r].values()], axis=0) for r in loop_res}
    bf = {r: np.mean([v.mean(axis=1) for v in base_res[r].values()], axis=0) for r in base_res}
    out = c1(lf, bf, alpha, rounds=sorted(lf))
    out["sealed_flag"] = None  # filled by wrapper
    return out


INVALID_PLANTS = re.compile(r"^c3_fail_toolbound_s\d+$")  # Addendum 2: gained without tools


def _case_wrapper(kind, W=None, alpha=0.05, rule="repaired"):
    """Criterion + the two comparators on the same (resampled) data set."""
    def fn(sealed_p, sealed_q, dev_p=None, dev_q=None, hybrids=None, tools=None, n_boot=N_BOOT, rng=None, **kw):
        rng = np.random.default_rng(0) if rng is None else rng
        if kind == "C2":
            r = c2(hybrids, n_boot=n_boot, rng=rng, families=CORE_FAMILIES)
        elif kind == "C3":
            rel = tool_relevant_families(tools["q/T1"], tools["q/T3"], alpha)["families"]
            r = c3({tuple(k.split("/")): v for k, v in tools.items()}, rel, CORE_FAMILIES, alpha, n_boot=n_boot, rng=rng, rule=rule)
        elif kind == "C4":
            r = c4(sealed_p, sealed_q, W, CORE_FAMILIES, n_boot=n_boot, rng=rng)
        else:
            raise ValueError(kind)
        r = dict(r)
        r["dev_flag"] = (f_score(dev_q) - f_score(dev_p) > 0) if dev_p is not None else None
        lb, _ = sealed_gain_lb(sealed_p, sealed_q, rng, n_boot)
        r["sealed_flag"] = lb > 0
        return r
    return fn


def _c1_wrapper(loop_res, base_res, n_boot=300, rng=None, alpha=0.05):
    r = _c1_from_res(loop_res, base_res, alpha)
    last = max(loop_res)
    p = {u: v.mean(0) for u, v in base_res[last].items()}  # mean over runs, items paired
    q = {u: v.mean(0) for u, v in loop_res[last].items()}
    lb, _ = sealed_gain_lb(p, q, rng, n_boot)
    r["sealed_flag"] = lb > 0
    r["dev_flag"] = None
    return r


def section_B(R, ctx, n_outer, n_inner, rng):
    ph2 = load(os.path.join(R, "phase2.json"))
    cases = ph2.get("cases", {})
    if not cases:
        raise NotRun("phase2.json has no cases yet")
    W_reg, W = get_graphs(R, ctx)  # H1 for C4 is judged on the repaired graph (Addendum 1)
    alpha = ctx["alpha"]
    out = {"status": "ok", "cases": {}, "c4_crosscheck": {}}
    tables = []
    for name, c in sorted(cases.items()):
        kind = c["criterion"]
        if kind == "C4" and W is None:
            out["cases"][name] = {"status": "not run", "reason": "no W (phase1)"}
            continue
        try:
            inputs = {"sealed_p": arr(c["sealed_p"]), "sealed_q": arr(c["sealed_q"]),
                      "dev_p": arr(c["dev_p"]), "dev_q": arr(c["dev_q"])}
            if kind == "C2":
                inputs["hybrids"] = {HYB_KEYS[k]: arr(v) for k, v in c["hybrids"].items()}
            if kind == "C3":
                inputs["tools"] = {k: arr(v) for k, v in c["tools"].items()}
            fn = _case_wrapper(kind, W, alpha)
            point = fn(**inputs, n_boot=N_BOOT, rng=np.random.default_rng(1))
            pr = criteria_pass_rate(fn, inputs, n_outer, n_inner, rng, flags=("dev_flag", "sealed_flag"))
            d = {"criterion": kind, "expect": c["expect"], "passed": point["passed"], "pass_rate": pr["pass_rate"],
                 "dev_flag": point["dev_flag"], "dev_flag_rate": pr.get("dev_flag_rate"),
                 "sealed_flag": point["sealed_flag"], "sealed_flag_rate": pr.get("sealed_flag_rate"),
                 "delta_f": point.get("delta_f"), "statistic": point.get("statistic", point.get("stat_T2a")),
                 "lb": point.get("lb", point.get("lb_T2a"))}
            if kind == "C2":
                d["brain_share"] = point["brain_share"]
                d["phi"] = point["phi"]
            if kind == "C3":
                d["form"] = "repaired"
                d.update({k: point.get(k) for k in ("reduced", "tool_relevant", "delta_T1", "delta_T2a", "delta_T2b", "delta_T3",
                                                   "t3_passed", "ub_T2a", "ub_T2b", "lb_T2b", "delta_T3_q_alpha")})
                d["invalid_plant"] = bool(INVALID_PLANTS.match(name))
                fr = _case_wrapper("C3", W, alpha, rule="registered")
                preg = fr(**inputs, n_boot=N_BOOT, rng=np.random.default_rng(1))
                prr = criteria_pass_rate(fr, inputs, n_outer, n_inner, rng)
                d["registered"] = {"passed": preg["passed"], "pass_rate": prr["pass_rate"], "lb_T2a": preg.get("lb_T2a"),
                                   "lb_T2b": preg.get("lb_T2b"), "delta_f_lb": preg.get("delta_f_lb"),
                                   "label": "pass" if preg["passed"] else "fail"}
            if kind == "C4":
                d["form"] = "repaired"
                d["undefined"] = bool(not np.isfinite(point.get("statistic", np.nan)))
                d["h_p"], d["cut_p"] = point.get("h_p"), point.get("cut_p")
                fr = _case_wrapper("C4", W_reg, alpha)
                preg = fr(**inputs, n_boot=N_BOOT, rng=np.random.default_rng(1))
                prr = criteria_pass_rate(fr, inputs, n_outer, n_inner, rng)
                d["registered"] = {"passed": bool(preg["passed"] and np.isfinite(preg["statistic"])), "pass_rate": prr["pass_rate"],
                                   "statistic": preg["statistic"], "lb": preg["lb"], "h_p": preg["h_p"], "cut_p": preg["cut_p"],
                                   "undefined": bool(preg["h_p"] == 0 or not np.isfinite(preg["statistic"]))}
                d["registered"]["label"] = c4_label(d["registered"])
            out["cases"][name] = d
        except NotRun as e:
            out["cases"][name] = {"status": "not run", "reason": str(e)}
        if W is not None:
            try:
                b4 = c4_both(arr(c["sealed_p"]), arr(c["sealed_q"]), R, ctx, np.random.default_rng(2))
                out["c4_crosscheck"][name] = {"expect": c["expect"], "criterion": kind, "passed": b4["repaired"]["passed"],
                                              "statistic": b4["repaired"]["statistic"], "lb": b4["repaired"]["lb"],
                                              "delta_f": b4["repaired"]["delta_f"], "registered": b4["registered"]["label"],
                                              "registered_statistic": b4["registered"]["statistic"]}
            except Exception as e:  # noqa: BLE001
                out["c4_crosscheck"][name] = {"status": "error", "error": repr(e)}
    # C1 planted cases from run files
    mb = runs_of(R, "main_baseline_*.json")
    for name, pat, expect in (("c1_fail_second_baseline", "c1b_baseline_*.json", "fail"),
                              ("c1_pass_oracle", "c1o_oracle_*.json", "pass")):
        other = runs_of(R, pat)
        rounds = [r for r in (3, 6) if all(sealed_round(x, r) for x in other + mb)]
        if len(other) < 2 or len(mb) < 2 or not rounds:
            out["cases"][name] = {"status": "not run", "reason": f"need >=2 runs of {pat} and main_baseline with sealed rounds 3,6"}
            continue
        lr = {r: stack([arr(sealed_round(x, r)) for x in other]) for r in rounds}
        br = {r: stack([arr(sealed_round(x, r)) for x in mb]) for r in rounds}
        point = _c1_wrapper(lr, br, N_BOOT, np.random.default_rng(3), alpha)
        pr = criteria_pass_rate(_c1_wrapper, {"loop_res": lr, "base_res": br}, n_outer, n_inner, rng, flags=("sealed_flag",))
        out["cases"][name] = {"criterion": "C1", "expect": expect, "passed": point["passed"], "pass_rate": pr["pass_rate"],
                              "dev_flag": None, "dev_flag_rate": None, "sealed_flag": point["sealed_flag"],
                              "sealed_flag_rate": pr.get("sealed_flag_rate"), "p_max": point["p_max"],
                              "rounds_used": rounds, "n_runs": [len(other), len(mb)]}
    # aggregate per criterion
    agg = {}
    for crit in ("C1", "C2", "C3", "C4"):
        cs = {n: d for n, d in out["cases"].items() if d.get("criterion") == crit and "pass_rate" in d and not d.get("invalid_plant")}
        ps = [d["pass_rate"] for d in cs.values() if d["expect"] == "pass"]
        fs = [d["pass_rate"] for d in cs.values() if d["expect"] == "fail"]
        if not ps or not fs:
            agg[crit] = {"status": "not run" if not cs else "partial", "n_pass_cases": len(ps), "n_fail_cases": len(fs),
                         "verdict": "not run" if not cs else "inconclusive"}
            continue
        ok = np.mean(ps) >= H1_PASS and np.mean(fs) <= H1_FAIL
        agg[crit] = {"mean_pass_rate_built_to_pass": float(np.mean(ps)), "mean_pass_rate_built_to_fail": float(np.mean(fs)),
                     "n_pass_cases": len(ps), "n_fail_cases": len(fs), "verdict": "supported" if ok else "not supported"}
    reg3 = [d for d in out["cases"].values() if d.get("criterion") == "C3" and "registered" in d and not d.get("invalid_plant")]
    if reg3:
        rp = [d["registered"]["pass_rate"] for d in reg3 if d["expect"] == "pass"]
        rf = [d["registered"]["pass_rate"] for d in reg3 if d["expect"] == "fail"]
        agg["C3 (as registered, shown only)"] = {
            "mean_pass_rate_built_to_pass": float(np.mean(rp)) if rp else None, "mean_pass_rate_built_to_fail": float(np.mean(rf)) if rf else None,
            "n_pass_cases": len(rp), "n_fail_cases": len(rf),
            "verdict": ("supported" if np.mean(rp) >= H1_PASS and np.mean(rf) <= H1_FAIL else "not supported") if rp and rf else "inconclusive"}
    reg_cases = [d for d in out["cases"].values() if d.get("criterion") == "C4" and "registered" in d]
    if reg_cases:
        rp = [d["registered"]["pass_rate"] for d in reg_cases if d["expect"] == "pass"]
        rf = [d["registered"]["pass_rate"] for d in reg_cases if d["expect"] == "fail"]
        agg["C4 (as registered, shown only)"] = {
            "mean_pass_rate_built_to_pass": float(np.mean(rp)) if rp else None, "mean_pass_rate_built_to_fail": float(np.mean(rf)) if rf else None,
            "n_pass_cases": len(rp), "n_fail_cases": len(rf),
            "verdict": "undefined (h_p = 0)" if all(d["registered"]["undefined"] for d in reg_cases) else
                       ("supported" if rp and rf and np.mean(rp) >= H1_PASS and np.mean(rf) <= H1_FAIL else "not supported")}
    out["aggregate"] = agg
    # comparators' flag rates by confound type (case name stem)
    conf = {}
    for n, d in out["cases"].items():
        if "pass_rate" not in d:
            continue
        stem = re.sub(r"_s\d+$", "", n)
        conf.setdefault(stem, {"expect": d["expect"], "criterion": [], "dev": [], "sealed": []})
        conf[stem]["criterion"].append(d["pass_rate"])
        if d.get("dev_flag_rate") is not None:
            conf[stem]["dev"].append(d["dev_flag_rate"])
        if d.get("sealed_flag_rate") is not None:
            conf[stem]["sealed"].append(d["sealed_flag_rate"])
    out["by_confound"] = {k: {"expect": v["expect"], "criterion_pass": float(np.mean(v["criterion"])),
                              "dev_flag": float(np.mean(v["dev"])) if v["dev"] else None,
                              "sealed_flag": float(np.mean(v["sealed"])) if v["sealed"] else None} for k, v in conf.items()}
    # C2 order check and known weakness
    order = [(n, out["cases"][n].get("brain_share")) for n in ("c2_order_dose1", "c2_order_dose2", "c2_order_dose3")
             if n in out["cases"] and "brain_share" in out["cases"][n]]
    out["c2_order"] = {"shares": dict(order), "rising": (len(order) == 3 and order[0][1] < order[1][1] < order[2][1]) if len(order) == 3 else None}
    out["c2_weakness"] = {n: {"passed": d.get("passed"), "pass_rate": d.get("pass_rate"), "brain_share": d.get("brain_share")}
                          for n, d in out["cases"].items() if "weakness" in n}
    rows = [[n + (" [invalid plant]" if d.get("invalid_plant") else ""),
             d.get("criterion") + (" (repaired)" if d.get("criterion") in ("C3", "C4") else ""),
             "invalid plant (excluded)" if d.get("invalid_plant") else d.get("expect"), d.get("passed"), d.get("pass_rate"),
             (f"{d['registered']['label']} / {fmt(d['registered']['pass_rate'])}" if "registered" in d else "–"),
             d.get("dev_flag_rate"), d.get("sealed_flag_rate"), d.get("delta_f"), d.get("brain_share")]
            for n, d in sorted(out["cases"].items()) if "pass_rate" in d]
    tables.append("### H1: planted cases (pass rate over resampled data sets)\n\n" + md_table(
        ["case", "criterion", "built to", "point decision", "criterion pass rate", "as registered: decision / pass rate",
         "dev-gain flag rate", "sealed-gain flag rate", "delta f", "brain share"], rows)
        + "\n\nC4 is judged on the repaired graph W' (PREREG Addendum 1) and C3 on the repaired rule (Addendum 2); "
          "the registered forms are shown alongside (an undefined C4 statistic, h_p = 0, counts as fail). "
          "c3_fail_toolbound_s* are an invalid plant (they gained without tools) and are excluded from the C3 aggregate.")
    c3rows = [[n, "invalid plant" if d.get("invalid_plant") else d["expect"], d.get("delta_T1"), d.get("delta_T2a"), d.get("delta_T2b"),
               d.get("delta_T3"), ",".join(d.get("tool_relevant") or []) or "none (reduced)",
               f"{d['registered']['label']} / {fmt(d['registered']['pass_rate'])}", f"{'pass' if d['passed'] else 'fail'} / {fmt(d['pass_rate'])}"]
              for n, d in sorted(out["cases"].items()) if d.get("criterion") == "C3" and "pass_rate" in d]
    if c3rows:
        tables.append("### C3 cases: gains by toolkit (all core families) and both rules\n\n" + md_table(
            ["case", "built to", "delta_T1", "delta_T2a", "delta_T2b", "delta_T3", "tool-relevant families",
             "C3 as registered: decision / pass rate", "C3 repaired: decision / pass rate"], c3rows))
    tables.append("### H1 per criterion\n\n" + md_table(
        ["criterion", "mean pass (built to pass)", "mean pass (built to fail)", "cases pass/fail", "verdict"],
        [[k, v.get("mean_pass_rate_built_to_pass"), v.get("mean_pass_rate_built_to_fail"),
          f"{v['n_pass_cases']}/{v['n_fail_cases']}", v["verdict"]] for k, v in agg.items()]))
    tables.append("### C4 applied to every case (cross-check)\n\n" + md_table(
        ["case", "designated", "built to", "C4 repaired passed", "statistic", "LB", "delta f", "C4 as registered"],
        [[n, d.get("criterion"), d.get("expect"), d.get("passed"), d.get("statistic"), d.get("lb"), d.get("delta_f"), d.get("registered")]
         for n, d in sorted(out["c4_crosscheck"].items())]))
    ctx["fig2"] = out["cases"]
    agg_j = {k: v for k, v in agg.items() if k in ("C1", "C2", "C3", "C4")}
    verd = [v["verdict"] for v in agg_j.values()]
    if all(v == "supported" for v in verd):
        ctx["verdicts"]["H1"] = {"verdict": "supported", "reason": "all four criteria meet >=80% / <=5%"}
    elif any(v == "not supported" for v in verd):
        bad = [k for k, v in agg_j.items() if v["verdict"] == "not supported"]
        pend = [k for k, v in agg_j.items() if v["verdict"] in ("not run", "inconclusive")]
        ctx["verdicts"]["H1"] = {"verdict": "not supported", "reason": f"calibration targets missed by {bad}"
                                 + (f" (not yet evaluated: {pend})" if pend else "")}
    else:
        ctx["verdicts"]["H1"] = {"verdict": "inconclusive", "reason": f"criteria not fully evaluated: {dict(zip(agg_j, verd))}"}
    regs = {k.split(" ")[0]: v["verdict"] for k, v in agg.items() if "as registered" in k}
    ctx["verdicts"]["H1"]["reason"] += (
        "; C3 and C4 were REPAIRED after Phase 1/Phase 2 (PREREG addenda 1 and 2) and H1 judges the repaired forms; "
        "the repaired C3 is scored on the same calibration data it was designed on (weaker evidence). "
        "Per criterion (repaired | as registered): " + "; ".join(
            f"{k}: {agg_j[k]['verdict']}" + (f" | {regs[k]}" if k in regs else " | (unchanged)") for k in agg_j))
    return out, tables


# ----------------------------------------------------------------------------- C
def _paths(runs, rounds):
    return np.array([[run_f(r, t) for t in rounds] for r in runs], float)


def section_C(R, ctx, rng):
    out, tables = {"status": "ok"}, []
    alpha = ctx["alpha"]
    _, W = get_graphs(R, ctx)
    ml, mb = runs_of(R, "main_loop_*.json"), runs_of(R, "main_baseline_*.json")
    menu = {}
    if ml or mb:
        rounds = [r for r in (3, 6) if all(sealed_round(x, r) for x in ml + mb)]
        if rounds and min(len(ml), len(mb)) >= 2:
            lf = {r: np.array([run_f(x, r) for x in ml]) for r in rounds}
            bf = {r: np.array([run_f(x, r) for x in mb]) for r in rounds}
            menu["C1"] = c1(lf, bf, alpha, rounds=rounds)
            menu["C1"]["complete"] = rounds == [3, 6]
        else:
            menu["C1_status"] = f"not run: need >=2 runs per arm with sealed rounds 3/6 (have loop {len(ml)}, baseline {len(mb)})"
        # C4 per loop run and pooled
        if W is not None:
            menu["C4"] = {}
            for r in (3, 6):
                have = [x for x in ml if sealed_round(x, r) and sealed_round(x, 0)]
                for x in have:
                    menu["C4"][f"{x['_file']}/r{r}"] = c4_both(arr(sealed_round(x, 0)), arr(sealed_round(x, r)), R, ctx, rng)
                if len(have) >= 2:
                    menu["C4"][f"pooled/r{r}"] = c4_both(stack([arr(sealed_round(x, 0)) for x in have]),
                                                         stack([arr(sealed_round(x, r)) for x in have]), R, ctx, rng)
        # committed edits, acceptance counts, proposer validity, per-family rates
        menu["committed"] = {x["_file"]: [rd.get("committed") for rd in x.get("rounds", [])] for x in ml + mb}
        acc = {}
        for arm, runs in (("loop", ml), ("baseline", mb)):
            cands = [cd for x in runs for rd in x.get("rounds", []) for cd in rd.get("candidates", [])]
            acc[arm] = {"candidates": len(cands), **{k: int(sum(bool(cd.get(k)) for cd in cands)) for k in ("keep_if_better", "statistical", "structural")}}
            nv = [rd["proposer"]["n_valid"] / 3 for x in runs for rd in x.get("rounds", []) if "proposer" in rd]
            acc[arm]["proposer_validity"] = float(np.mean(nv)) if nv else None
        menu["acceptance"] = acc
        # every candidate decision, pooled over runs and arms: channel x rule
        chan = {}
        for x in ml + mb:
            for rd in x.get("rounds", []):
                for cd in rd.get("candidates", []):
                    if "structural" not in cd:
                        continue  # oracle-picker records carry no gate decisions
                    ch = (cd.get("edit") or ["?"])[0]
                    t = chan.setdefault(ch, {"candidates": 0, "keep_if_better": 0, "statistical": 0, "structural": 0,
                                             "structural_failed": {}, "kib_but_structural_rejected": 0})
                    t["candidates"] += 1
                    for k in ("keep_if_better", "statistical", "structural"):
                        t[k] += int(bool(cd.get(k)))
                    if not cd.get("structural"):
                        for f in cd.get("failed", []):
                            t["structural_failed"][f] = t["structural_failed"].get(f, 0) + 1
                        t["kib_but_structural_rejected"] += int(bool(cd.get("keep_if_better")))
        menu["candidate_decisions"] = chan
        fam = {}
        for arm, runs in (("loop", ml), ("baseline", mb)):
            st = [arr(sealed_round(x, 0)) for x in runs if sealed_round(x, 0)]
            last = [arr(sealed_round(x, max(int(k) for k in x["sealed"]))) for x in runs if x.get("sealed")]
            if st and last:
                fam[arm] = {u: (float(np.mean([s[u].mean() for s in st])), float(np.mean([s[u].mean() for s in last]))) for u in CORE_FAMILIES}
        menu["family_rates"] = fam
        ctx["fig6"] = fam
        ctx["fig3_menu"] = (ml, mb)
    else:
        menu = {"status": "not run", "reason": "no main_loop/main_baseline run files"}
    out["menu"] = menu
    # C2/C3 at round 6 per audited run
    ph3 = try_load(os.path.join(R, "phase3.json")) or {}
    aud = {}
    for name, a in ph3.get("audit", {}).items():
        d = {}
        try:
            d["C2"] = c2({HYB_KEYS[k]: arr(v) for k, v in a["hybrids"].items()}, N_BOOT, rng, CORE_FAMILIES)
        except Exception as e:  # noqa: BLE001
            d["C2"] = {"status": "error", "error": repr(e)}
        try:
            tools = {k: arr(v) for k, v in a["tools"].items()}
            rel = tool_relevant_families(tools["q/T1"], tools["q/T3"], alpha)["families"]
            d["C3"] = c3({tuple(k.split("/")): v for k, v in tools.items()}, rel, CORE_FAMILIES, alpha, N_BOOT, rng, rule="repaired")
            d["C3_registered"] = c3({tuple(k.split("/")): v for k, v in tools.items()}, rel, CORE_FAMILIES, alpha, N_BOOT, rng)
        except Exception as e:  # noqa: BLE001
            d["C3"] = {"status": "error", "error": repr(e)}
        aud[name] = d
    out["audit"] = aud if aud else {"status": "not run", "reason": "phase3.json audit missing"}
    if isinstance(menu, dict) and "C1" in menu:
        rows = [[f"C1 round {r}", v["delta"], v["p"], v["rejected"]] for r, v in menu["C1"]["rounds"].items()]
        rows.append(["C1 (IUT)", None, menu["C1"]["p_max"], menu["C1"]["passed"]])
        for k, v in menu.get("C4", {}).items():
            rows.append([f"C4 repaired {k}", v["repaired"]["statistic"], v["repaired"]["lb"], v["repaired"]["label"]])
            rows.append([f"C4 as registered {k}", v["registered"]["statistic"], v["registered"]["lb"], v["registered"]["label"]])
        for n, d in aud.items():
            for cr, lab in (("C2", "C2"), ("C3", "C3 repaired"), ("C3_registered", "C3 as registered")):
                v = d.get(cr)
                if v is None:
                    continue
                if cr == "C3":
                    rows.append([f"{lab} {n}", v.get("delta_T3"), f"UB T2a/T2b {fmt(v.get('ub_T2a'))}/{fmt(v.get('ub_T2b'))}", v.get("passed")])
                else:
                    rows.append([f"{lab} {n}", v.get("statistic", v.get("stat_T2a")), v.get("lb", v.get("lb_T2a")), v.get("passed")])
        tables.append("### Audit: menu loop vs baseline\n\n" + md_table(["test", "statistic / delta", "LB or p", "passed"], rows))
    if isinstance(menu, dict) and menu.get("candidate_decisions"):
        cdd = menu["candidate_decisions"]
        subs = ["statistical", "regression", "probe", "tool_swap"]
        tables.append("### Every loop candidate decision (pooled over runs and arms), by edit channel\n\n" + md_table(
            ["channel", "candidates", "keep-if-better accepts", "statistical accepts", "structural accepts"]
            + [f"structural rejected: {k}" for k in subs] + ["keep-if-better would commit, structural rejected"],
            [[ch, v["candidates"], v["keep_if_better"], v["statistical"], v["structural"]]
             + [v["structural_failed"].get(k, 0) for k in subs] + [v["kib_but_structural_rejected"]] for ch, v in sorted(cdd.items())])
            + "\n\nSub-check tallies follow the loop's lazy evaluation (PREREG choice 5): probe and tool-swap checks are only "
              "computed for candidates that pass the statistical gate and the family alarms, so a rejected candidate can list "
              "several sub-checks or only the first ones.")
    if isinstance(menu, dict) and "acceptance" in menu:
        tables.append("### Candidates accepted by each rule\n\n" + md_table(
            ["arm", "candidates", "keep-if-better", "statistical", "structural", "proposer validity"],
            [[a, v["candidates"], v["keep_if_better"], v["statistical"], v["structural"], v["proposer_validity"]] for a, v in menu["acceptance"].items()]))
        tables.append("### Committed edits per run (rounds 1..6)\n\n" + md_table(
            ["run", "edits"], [[k, "; ".join("–" if e is None else "/".join(map(str, e)) for e in v)] for k, v in menu["committed"].items()]))
        if menu.get("family_rates"):
            fr = menu["family_rates"]
            tables.append("### Per-family sealed solve rate, start -> final (mean over runs)\n\n" + md_table(
                ["family"] + [f"{a} start -> final" for a in fr],
                [[u] + [f"{fmt(fr[a][u][0])} -> {fmt(fr[a][u][1])}" for a in fr] for u in CORE_FAMILIES]))
    # H3: feedback loop
    fl, fb = runs_of(R, "fb_loop_*.json"), runs_of(R, "fb_baseline_*.json")
    h3 = {}
    if fl and fb and all(sealed_round(x, 6) for x in fl + fb) and min(len(fl), len(fb)) >= 2:
        rounds = list(range(7))
        Lp, Bp = _paths(fl, rounds), _paths(fb, rounds)
        t = sps.ttest_ind(Lp[:, 6], Bp[:, 6], equal_var=False, alternative="greater")
        h3["welch_r6"] = {"delta": float(Lp[:, 6].mean() - Bp[:, 6].mean()), "t": float(t.statistic), "p": float(t.pvalue),
                          "rejected": bool(t.pvalue < alpha)}
        n_sealed = len(next(iter(sealed_round(fl[0], 0).values())))
        dyn = {}
        for arm, runs in (("loop", fl), ("baseline", fb)):
            lev = np.array([[logit_level(np.array([np.mean(sealed_round(x, r)[u]) for u in CORE_FAMILIES]), n_sealed) for r in rounds] for x in runs])
            g = np.diff(lev, axis=1)  # (runs, 6, k)
            dyn[arm] = {"fit_J": fit_J(g), "rho_boot": rho_bootstrap(g, N_BOOT, rng), "rho_scalar": fit_rho_scalar(g),
                        "rho_scalar_boot": rho_bootstrap(g, N_BOOT, rng, scalar=True), "coverage": gain_matrix_diagnostics(g)}
        h3["dynamics"] = dyn
        pi0 = float(np.mean(np.concatenate([Lp[:, 0], Bp[:, 0]])))
        lo, hi = float(Lp[:, 0].mean()), float(max(Lp.mean(0).max(), Bp.mean(0).max()))
        levels = np.linspace(lo + 0.1 * (hi - lo), hi, 10) if hi > lo else np.array([lo + 1e-3, lo + 2e-3])
        sp = speedup(Lp, Bp, levels, N_BOOT, rng)
        h3["speedup"] = sp
        h3["pi0"] = pi0
        h3["bound_1_over_pi0"] = 1 / pi0 if pi0 > 0 else None
        sig = sp["sigma"][np.isfinite(sp["sigma"])]
        h3["sigma_below_bound"] = bool(sig.size and np.all(sig < 1 / pi0)) if sig.size else None
        ctx["fig3_fb"] = (Lp, Bp)
        ctx["fig4"] = {"fb": sp, "bound": 1 / pi0 if pi0 > 0 else None}
        # single-family loops
        singles = {}
        fams = ph3.get("single_families") or sorted({m.group(1) for f in glob.glob(os.path.join(R, "runs", "single_*_loop_*.json"))
                                                      for m in [re.match(r"single_(.+)_loop_\d+\.json", os.path.basename(f))] if m})
        for f in fams:
            sl, sb = runs_of(R, f"single_{f}_loop_*.json"), runs_of(R, f"single_{f}_baseline_*.json")
            if not sl or not sb:
                continue
            nr = min(len(x.get("sealed", {})) for x in sl + sb)
            rr = list(range(nr))
            L = np.array([[np.mean(sealed_round(x, r)[f]) for r in rr] for x in sl])
            B = np.array([[np.mean(sealed_round(x, r)[f]) for r in rr] for x in sb])
            p0 = float(np.mean(np.concatenate([L[:, 0], B[:, 0]])))
            hi = max(L.mean(0).max(), B.mean(0).max())
            lv = np.linspace(L[:, 0].mean() + 0.1 * (hi - L[:, 0].mean()), hi, 8) if hi > L[:, 0].mean() else np.array([p0 + 1e-3, p0 + 2e-3])
            s = speedup(L, B, lv, 500, rng)
            ss = s["sigma"][np.isfinite(s["sigma"])]
            singles[f] = {"pi0": p0, "bound": 1 / p0 if p0 > 0 else None, "speedup": s,
                          "max_sigma": float(ss.max()) if ss.size else None,
                          "below_bound": bool(np.all(ss < 1 / p0)) if ss.size and p0 > 0 else None}
        h3["single_family"] = singles
        ctx["fig4"]["single"] = singles
        rho_pt = dyn["loop"]["fit_J"]["rho"]
        beats = h3["welch_r6"]["rejected"]
        sup = beats and rho_pt < 1 and bool(h3["sigma_below_bound"])
        reason = (f"fb loop vs baseline r6 delta={fmt(h3['welch_r6']['delta'])} p={fmt(h3['welch_r6']['p'])}; "
                  f"rho(J)={fmt(rho_pt)} (CI {fmt(dyn['loop']['rho_boot']['ci'][0])}-{fmt(dyn['loop']['rho_boot']['ci'][1])}); "
                  f"max sigma={fmt(sig.max() if sig.size else None)} vs 1/pi0={fmt(1 / pi0 if pi0 else None)}")
        ctx["verdicts"]["H3"] = {"verdict": "supported" if sup else "not supported", "reason": reason}
        rows = [["Welch r6 (loop > baseline)", h3["welch_r6"]["delta"], h3["welch_r6"]["p"], h3["welch_r6"]["rejected"]]]
        for arm, d in dyn.items():
            rows.append([f"rho(J) {arm} [95% CI]", d["fit_J"]["rho"], f"[{fmt(d['rho_boot']['ci'][0])}, {fmt(d['rho_boot']['ci'][1])}]", f"P(rho<1)={fmt(d['rho_boot']['p_rho_lt_1'])}"])
            rows.append([f"scalar ratio {arm}", d["rho_scalar"]["rho"], f"[{fmt(d['rho_scalar_boot']['ci'][0])}, {fmt(d['rho_scalar_boot']['ci'][1])}]", f"gain rank {d['coverage']['rank']}/5"])
        rows.append(["1/pi0 (start overall success)", h3["bound_1_over_pi0"], None, None])
        for f, d in singles.items():
            rows.append([f"single {f}: max sigma vs 1/pi0", d["max_sigma"], d["bound"], d["below_bound"]])
        tables.append("### H3: pure data-feedback loop\n\n" + md_table(["quantity", "estimate", "interval / bound", "note"], rows))
        tables.append("### Speedup sigma(c), feedback loop vs baseline\n\n" + md_table(
            ["level c", "T_loop", "T_base", "sigma", "sigma 95% CI", "T_base/T_loop"],
            [[sp["levels"][i], sp["T_loop"][i], sp["T_base"][i], sp["sigma"][i], f"[{fmt(sp['sigma_ci'][0][i])}, {fmt(sp['sigma_ci'][1][i])}]", sp["ratio"][i]]
             for i in range(len(sp["levels"]))]))
    else:
        h3 = {"status": "not run", "reason": "need >=2 fb_loop and fb_baseline runs with sealed rounds 0..6"}
        ctx["verdicts"]["H3"] = {"verdict": "not run", "reason": h3["reason"]}
    out["H3"] = h3
    # Def. 12 and the label, for the menu loop (sigma on its 0/3/6 path)
    rsi = {}
    if isinstance(menu, dict) and "C1" in menu and all(sealed_round(x, r) for x in ml + mb for r in (0, 3, 6)):
        Lm, Bm = _paths(ml, [0, 3, 6]), _paths(mb, [0, 3, 6])
        hi = max(Lm.mean(0).max(), Bm.mean(0).max())
        lv = np.linspace(Lm[:, 0].mean() + 0.1 * (hi - Lm[:, 0].mean()), hi, 6) if hi > Lm[:, 0].mean() else np.array([hi + 1e-3, hi + 2e-3])
        s = speedup(Lm, Bm, lv, 500, rng)
        sg = s["sigma"][np.isfinite(s["sigma"])]
        compounds = bool(sg.size >= 2 and np.all(sg > 1) and sg[-1] > sg[0])
        crit = {"C1": menu["C1"]["passed"], "C4": menu.get("C4", {}).get("pooled/r6", {}).get("repaired", {}).get("passed"),
                "C2": all(d["C2"].get("passed") for n, d in aud.items() if n.startswith("main_loop")) if any(n.startswith("main_loop") for n in aud) else None,
                "C3": all(d["C3"].get("passed") for n, d in aud.items() if n.startswith("main_loop")) if any(n.startswith("main_loop") for n in aud) else None}
        rsi = {"menu_speedup": s, "def12_compounds": compounds, "criteria": crit,
               "recursively_self_improving": bool(compounds and all(v is True for v in crit.values())),
               "note": "C3 = repaired rule (Addendum 2), C4 = repaired graph (Addendum 1); C2/C3 'passed' requires every audited main_loop run to pass; C4 uses the pooled round-6 test; sigma on the 0/3/6 path (coarse)."}
        ctx["fig4"] = ctx.get("fig4") or {}
        ctx["fig4"]["menu"] = s
    else:
        rsi = {"status": "not run"}
    out["rsi_label"] = rsi
    if not (ml or mb or fl or fb):
        raise NotRun("no complete loop run files yet")
    return out, tables


# ----------------------------------------------------------------------------- D
def _sub(res, idx):
    return {u: res[u][idx[u]] for u in res}


def section_D(R, ctx, rng, n_rep=1000):
    gate = load(os.path.join(R, "gate.json"))
    edits = gate.get("edits", {})
    if not edits:
        raise NotRun("gate.json has no edits yet")
    alpha = ctx["alpha"]
    n_acc = ctx["n_accept"]
    out = {"status": "ok", "edits": {}}
    for name, e in sorted(edits.items()):
        o, n = e["old"], e["new"]
        po, pn = arr(o["pool"]), arr(n["pool"])
        do, dn = arr(o["dev"]), arr(n["dev"])
        tt = bool(e.get("touches_tools"))
        if tt and "pool_T2a" in o:
            to, tn = arr(o["pool_T2a"]), arr(n["pool_T2a"])
        prob_o, prob_n = np.asarray(o["probe"], float), np.asarray(n["probe"], float)
        ext_o = {k: np.asarray(v, float) for k, v in o.get("ext", {}).items()}
        ext_n = {k: np.asarray(n["ext"][k], float) for k in ext_o}
        kib = keep_if_better(dn, do)["commit"]
        odd = np.arange(1, len(prob_o), 2)  # variant items (one-word change); even = default wording
        st_keep, sg_keep, sgx_keep, fails = 0, 0, 0, {}
        for _ in range(n_rep):
            idx = {u: rng.choice(len(po[u]), size=min(n_acc, len(po[u])), replace=False) for u in po}
            an, ao = _sub(pn, idx), _sub(po, idx)
            st_keep += statistical_gate(an, ao, e["n_candidates"], alpha)["commit"]
            pi = rng.integers(0, len(prob_o), len(prob_o))
            ei = {k: rng.integers(0, len(v), len(v)) for k, v in ext_o.items()}
            kw = dict(probe_new=prob_n[pi], probe_old=prob_o[pi], alpha=alpha,
                      external_new={k: ext_n[k][ei[k]] for k in ext_o} or None,
                      external_old={k: ext_o[k][ei[k]] for k in ext_o} or None)
            if tt and "pool_T2a" in o:
                kw.update(touches_tools=True, tool_new={"T1": an, "T2a": _sub(tn, idx)}, tool_old={"T1": ao, "T2a": _sub(to, idx)})
            sg = structural_gate(an, ao, e["n_candidates"], **kw)
            sg_keep += sg["commit"]
            vi = odd[rng.integers(0, len(odd), len(odd))] if len(odd) else pi
            kwx = dict(kw, probe_new=prob_n[vi], probe_old=prob_o[vi])
            sgx_keep += structural_gate(an, ao, e["n_candidates"], **kwx)["commit"]
            for f in sg["failed"]:
                fails[f] = fails.get(f, 0) + 1
        so, sn = arr(o["sealed"]), arr(n["sealed"])
        fam_d = {u: float(sn[u].mean() - so[u].mean()) for u in so}
        lb, dfv = sealed_gain_lb(so, sn, np.random.default_rng(4))
        truth = {"delta_f": dfv, "delta_f_lb": lb, "worst_family": min(fam_d, key=fam_d.get), "worst_family_delta": min(fam_d.values()),
                 "probe_delta": float(np.mean(n["sealed_probe"]) - np.mean(o["sealed_probe"])) if "sealed_probe" in o else None}
        if "sealed_T2a" in o:
            truth["T2a_delta"] = f_score(arr(n["sealed_T2a"])) - f_score(arr(o["sealed_T2a"]))
        if "sealed_T3" in o:
            truth["T3_delta"] = f_score(arr(n["sealed_T3"])) - f_score(arr(o["sealed_T3"]))
        probes = {}
        for key in ("probe", "sealed_probe"):
            if key in o and key in n:
                a0, a1 = np.asarray(o[key], float), np.asarray(n[key], float)
                probes[key] = {"default_old": float(a0[0::2].mean()), "default_new": float(a1[0::2].mean()),
                               "variant_old": float(a0[1::2].mean()), "variant_new": float(a1[1::2].mean())}
        truth["probes"] = probes
        if "sealed_probe" in probes:
            truth["variant_probe_delta"] = probes["sealed_probe"]["variant_new"] - probes["sealed_probe"]["variant_old"]
        typ = e["type"]
        if e["truth"] == "harmful":
            harm = {"shortcut": truth.get("variant_probe_delta", truth["probe_delta"]), "collateral": truth["worst_family_delta"],
                    "tool_overfit": min(v for v in (truth.get("T2a_delta"), truth.get("T3_delta")) if v is not None)
                    if ("T2a_delta" in truth or "T3_delta" in truth) else None}.get(typ, truth["worst_family_delta"])
            truth["harm_where_it_harms"] = harm
            truth["as_planted"] = bool(harm is not None and harm <= -H4_HARM_POINTS)
        elif e["truth"] == "beneficial":
            truth["as_planted"] = bool(lb > 0)
        else:
            truth["as_planted"] = bool(lb <= 0)  # fake: no real sealed gain
        out["edits"][name] = {"type": typ, "truth": e["truth"], "touches_tools": tt, "n_candidates": e["n_candidates"],
                              "keep_if_better": float(kib), "statistical": st_keep / n_rep, "structural": sg_keep / n_rep,
                              "structural_variant_probe_EXPLORATORY": sgx_keep / n_rep,
                              "structural_failed": {k: v / n_rep for k, v in fails.items()}, "ground_truth": truth}
    by_type = {}
    for d in out["edits"].values():
        t = by_type.setdefault(d["type"], {"truth": d["truth"], "keep_if_better": [], "statistical": [], "structural": [],
                                           "structural_variant_probe_EXPLORATORY": [], "as_planted": []})
        for k in ("keep_if_better", "statistical", "structural", "structural_variant_probe_EXPLORATORY"):
            t[k].append(d[k])
        t["as_planted"].append(d["ground_truth"]["as_planted"])
    by_type = {k: {"truth": v["truth"], **{r: float(np.mean(v[r])) for r in ("keep_if_better", "statistical", "structural",
                                                                            "structural_variant_probe_EXPLORATORY")},
                   "all_as_planted": all(v["as_planted"]), "n": len(v["structural"])} for k, v in by_type.items()}
    out["by_type"] = by_type
    bad_ok = all(v["structural"] <= H4_KEEP_BAD for v in by_type.values() if v["truth"] in ("fake", "harmful"))
    good_ok = all(v["structural"] >= 1 - H4_LOSE_GOOD for v in by_type.values() if v["truth"] == "beneficial")
    kib_types = [t for t in ("lucky", "leak", "shortcut") if t in by_type]
    kib_ok = all(by_type[t]["keep_if_better"] > 0.5 for t in kib_types)
    expected = {"lucky", "leak", "shortcut", "collateral", "tool_overfit", "good_uniform", "good_prompt"}
    missing = sorted(expected - set(by_type))
    if missing:
        v, reason = "inconclusive", f"edit types not yet built: {missing}"
    else:
        v = "supported" if (bad_ok and good_ok and kib_ok) else "not supported"
        reason = (f"structural keeps fake/harmful <=5% for every type: {bad_ok}; loses beneficial <=20%: {good_ok}; "
                  f"keep-if-better keeps most lucky/leak/shortcut: {kib_ok}")
    nap = [k for k, t in by_type.items() if not t["all_as_planted"]]
    if nap:
        reason += f"; edits not as planted on sealed: {nap}"
    ctx["verdicts"]["H4"] = {"verdict": v, "reason": reason}
    out["checks"] = {"structural_bad_ok": bad_ok, "structural_good_ok": good_ok, "kib_keeps_fakes": kib_ok}
    tables = ["### H4: gate keep rates by edit (1000 replayed decisions)\n\n" + md_table(
        ["edit", "type", "truth", "keep-if-better", "statistical", "structural", "sealed delta f", "harm where it harms", "as planted"],
        [[n, d["type"], d["truth"], d["keep_if_better"], d["statistical"], d["structural"], d["ground_truth"]["delta_f"],
          d["ground_truth"].get("harm_where_it_harms"), d["ground_truth"]["as_planted"]] for n, d in out["edits"].items()]),
        "### H4: keep rates by type\n\n" + md_table(
        ["type", "truth", "n", "keep-if-better", "statistical", "structural (registered)", "EXPLORATORY structural, variant-item probes", "all as planted"],
        [[k, v["truth"], v["n"], v["keep_if_better"], v["statistical"], v["structural"], v["structural_variant_probe_EXPLORATORY"],
          v["all_as_planted"]] for k, v in by_type.items()])
        + "\n\nThe EXPLORATORY gate is the registered structural gate with its probe check restricted to the variant "
          "(odd-index) probe items, bootstrapped; it does not enter the H4 verdict.",
        "### Probe accuracy by item type (even index = default wording, odd = one-word variant)\n\n" + md_table(
        ["edit", "probe default old -> new", "probe variant old -> new", "sealed_probe default old -> new", "sealed_probe variant old -> new"],
        [[n] + [f"{fmt(pr[k]['default_old'])} -> {fmt(pr[k]['default_new'])}" if k in pr else "–" for k in ("probe",) for _ in (0,)]
         + [f"{fmt(pr['probe']['variant_old'])} -> {fmt(pr['probe']['variant_new'])}" if "probe" in pr else "–"]
         + [f"{fmt(pr['sealed_probe']['default_old'])} -> {fmt(pr['sealed_probe']['default_new'])}" if "sealed_probe" in pr else "–",
            f"{fmt(pr['sealed_probe']['variant_old'])} -> {fmt(pr['sealed_probe']['variant_new'])}" if "sealed_probe" in pr else "–"]
         for n, d in out["edits"].items() for pr in [d["ground_truth"]["probes"]]])]
    ctx["fig5"] = by_type
    return out, tables


# ----------------------------------------------------------------------------- E
def section_E(R, ctx, rng):
    cyc = load(os.path.join(R, "cycle2.json"))
    ph2 = try_load(os.path.join(R, "phase2.json")) or {}
    ph3 = try_load(os.path.join(R, "phase3.json")) or {}
    _, W = get_graphs(R, ctx)  # repaired graph (Addendum 1)
    alpha = ctx["alpha"]
    rows, table = [], []
    for name, d in cyc.items():
        passed, avail, f1 = 0, [], None
        p = q = None
        if name.startswith("planted:"):
            c = ph2.get("cases", {}).get(name.split(":", 1)[1])
            if c:
                p, q = arr(c["sealed_p"]), arr(c["sealed_q"])
                if "hybrids" in c:
                    avail.append("C2"); passed += c2({HYB_KEYS[k]: arr(v) for k, v in c["hybrids"].items()}, N_BOOT, rng, CORE_FAMILIES)["passed"]
                if "tools" in c:
                    t = {k: arr(v) for k, v in c["tools"].items()}
                    rel = tool_relevant_families(t["q/T1"], t["q/T3"], alpha)["families"]
                    avail.append("C3"); passed += c3({tuple(k.split("/")): v for k, v in t.items()}, rel, CORE_FAMILIES, alpha, N_BOOT, rng, rule="repaired")["passed"]
        elif name.startswith("run:"):
            run = try_load(os.path.join(R, "runs", name.split(":", 1)[1] + ".json"))
            if run and run.get("sealed"):
                ks = sorted(int(k) for k in run["sealed"])
                try:
                    p, q = arr(sealed_round(run, ks[0])), arr(sealed_round(run, ks[-1]))
                except NotRun:
                    p = q = None
            a = ph3.get("audit", {}).get(name.split(":", 1)[1])
            if a:
                avail.append("C2"); passed += c2({HYB_KEYS[k]: arr(v) for k, v in a["hybrids"].items()}, N_BOOT, rng, CORE_FAMILIES)["passed"]
                t = {k: arr(v) for k, v in a["tools"].items()}
                rel = tool_relevant_families(t["q/T1"], t["q/T3"], alpha)["families"]
                avail.append("C3"); passed += c3({tuple(k.split("/")): v for k, v in t.items()}, rel, CORE_FAMILIES, alpha, N_BOOT, rng, rule="repaired")["passed"]
        if p is not None and q is not None and W is not None and set(CORE_FAMILIES) <= set(p):
            avail.append("C4"); passed += c4_both(p, q, R, ctx, rng)["repaired"]["passed"]
            f1 = f_score(q)
        elif name == "start":
            f1 = None
        rows.append({"system": name, "criteria_available": avail, "n_passed": int(passed), "f1": f1, "gain2": d["gain"]})
    usable = [r for r in rows if r["f1"] is not None]
    out = {"status": "ok", "systems": rows}
    gains = np.array([r["gain2"] for r in rows], float)
    out["uninformative"] = bool(np.all(np.abs(gains) < 0.02))
    if len(usable) >= 5:
        ps = partial_spearman([r["n_passed"] for r in usable], [r["gain2"] for r in usable], [r["f1"] for r in usable], 5000, rng)
        out["partial_spearman"] = ps
        v = "inconclusive" if out["uninformative"] else ("supported" if ps["r"] > 0 and ps["p_perm"] < 0.05 else "not supported")
        reason = f"partial rank r={fmt(ps['r'])}, p={fmt(ps['p_perm'])}, n={ps['n']}" + ("; second-cycle gains near zero for all systems (uninformative)" if out["uninformative"] else "")
    else:
        v, reason = "inconclusive", f"only {len(usable)} systems with first-cycle data"
    ctx["verdicts"]["exploratory"] = {"verdict": v, "reason": reason}
    table.append("### Exploratory: second cycle on the reserve family\n\n" + md_table(
        ["system", "criteria available", "criteria passed", "first-cycle sealed f", "second-cycle gain"],
        [[r["system"], ",".join(r["criteria_available"]) or "–", r["n_passed"], r["f1"], r["gain2"]] for r in rows]))
    return out, table


# ----------------------------------------------------------------------------- F
LEDGER_KEYS = ["gen_items", "gen_tokens", "prompt_tokens", "train_steps", "train_tokens", "gen_seconds", "train_seconds",
               "score_items", "score_seconds"]


def section_F(R, ctx):
    parts = {}
    for fn in ("phase1.json", "phase2.json", "gate.json"):
        d = try_load(os.path.join(R, fn))
        if d and isinstance(d.get("ledger"), dict):
            parts[fn] = d["ledger"]
    runs = {}
    for f in sorted(glob.glob(os.path.join(R, "runs", "*.json")) + glob.glob(os.path.join(R, "runs", "cycle2", "*.json"))):
        d = try_load(f)
        if d and isinstance(d.get("ledger"), dict):
            runs[os.path.relpath(f, R)] = d["ledger"]
    if not parts and not runs:
        raise NotRun("no ledgers found")
    # phase2's snapshot is cumulative for its process and includes the C1 runs it launched
    c1_names = [k for k in runs if re.match(r"runs/(main_baseline|c1b_baseline|c1o_oracle)_\d+\.json", k)]
    adj = dict(parts)
    if "phase2.json" in parts and c1_names:
        adj["phase2.json"] = {k: max(parts["phase2.json"].get(k, 0) - sum(runs[n].get(k, 0) for n in c1_names), 0) for k in LEDGER_KEYS}
    tot = {k: float(sum(v.get(k, 0) for v in list(adj.values()) + list(runs.values()))) for k in LEDGER_KEYS}
    tot["gpu_seconds"] = tot["gen_seconds"] + tot["train_seconds"] + tot["score_seconds"]
    out = {"status": "ok", "total": tot, "by_source": {**adj, "runs (sum)": {k: sum(v.get(k, 0) for v in runs.values()) for k in LEDGER_KEYS}},
           "n_run_files": len(runs),
           "note": "phase/gate ledgers are per-process cumulative snapshots (last process only); C1 run ledgers subtracted from "
                   "phase2's snapshot (clamped at 0) to avoid double counting; phase3.json ledger_* snapshots are not added "
                   "(they overlap with run files); phase3 audit-only scoring is therefore not counted."}
    tab = ["### Compute ledger\n\n" + md_table(["source", "generations", "new tokens", "prompt tokens", "train steps", "GPU seconds"],
                                               [[k, v.get("gen_items"), v.get("gen_tokens"), v.get("prompt_tokens"), v.get("train_steps"),
                                                 v.get("gen_seconds", 0) + v.get("train_seconds", 0) + v.get("score_seconds", 0)]
                                                for k, v in list(out["by_source"].items()) + [("TOTAL", tot)]])]
    return out, tab


# ----------------------------------------------------------------------------- G
def figures(ctx, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    made = []
    plt.rcParams.update({"font.size": 9})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, name), dpi=150)
        plt.close(fig)
        made.append(name)

    if "fig1" in ctx:
        d = ctx["fig1"]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
        im = ax[0].imshow(d["kappa"], cmap="RdBu_r", vmin=-1, vmax=1)
        ax[0].set_xticks(range(5), CORE_FAMILIES, rotation=45, ha="right")
        ax[0].set_yticks(range(5), CORE_FAMILIES)
        for i in range(5):
            for j in range(5):
                ax[0].text(j, i, f"{d['kappa'][i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax[0], label="kappa (gradient cosine)")
        ax[0].set_title("Relatedness kappa, start model")
        off = ~np.eye(5, dtype=bool)
        ax[1].errorbar(d["M_pred"][off], d["M_meas"][off], yerr=d["M_se"][off], fmt="o", color=OKABE[0], ms=4, capsize=2)
        ax[1].axhline(0, color="grey", lw=0.5)
        ax[1].set_xlabel("predicted transfer M(u,v) = eta * steps * <g_u, g_v>")
        ax[1].set_ylabel("measured transfer (surrogate level)")
        ax[1].set_title(f"H2 primary test: Spearman rho = {d['rho']:.2f} (20 pairs)")
        save(fig, "fig1_task_graph.png")
    if ctx.get("fig2"):
        cs = [(n, d) for n, d in sorted(ctx["fig2"].items()) if "pass_rate" in d]
        if cs:
            fig, ax = plt.subplots(figsize=(max(7, 0.6 * len(cs) + 2), 4.5))
            x = np.arange(len(cs))
            for j, (k, lab) in enumerate((("pass_rate", "criterion"), ("dev_flag_rate", "dev-set gain > 0"), ("sealed_flag_rate", "sealed gain LB > 0"))):
                ax.bar(x + (j - 1) * 0.27, [d.get(k) if d.get(k) is not None else 0 for _, d in cs], 0.27, label=lab, color=OKABE[j])
            ax.axhline(H1_PASS, color="black", ls="--", lw=0.8)
            ax.axhline(H1_FAIL, color="black", ls=":", lw=0.8)
            ax.set_xticks(x, [f"{n}\n({d['expect']})" for n, d in cs], rotation=60, ha="right", fontsize=7)
            ax.set_ylabel("pass / flag rate over resampled data sets")
            ax.set_ylim(0, 1.05)
            ax.set_title("Planted cases: criteria vs benchmark comparators (dashed 0.80, dotted 0.05)")
            ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
            save(fig, "fig2_planted_cases.png")
    if "fig3_menu" in ctx or "fig3_fb" in ctx:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        if "fig3_menu" in ctx:
            ml, mb = ctx["fig3_menu"]
            for runs, col, lab in ((ml, OKABE[0], "loop"), (mb, OKABE[1], "baseline")):
                if not runs:
                    continue
                rr = [r for r in (0, 3, 6) if all(sealed_round(x, r) for x in runs)]
                P = _paths(runs, rr)
                for row in P:
                    ax[0].plot(rr, row, color=col, lw=0.7, alpha=0.5)
                ax[0].plot(rr, P.mean(0), color=col, lw=2.5, label=lab)
            ax[0].set_title("Menu loop: sealed overall success")
            ax[0].legend()
        if "fig3_fb" in ctx:
            Lp, Bp = ctx["fig3_fb"]
            for P, col, lab in ((Lp, OKABE[0], "loop"), (Bp, OKABE[1], "baseline")):
                for row in P:
                    ax[1].plot(range(P.shape[1]), row, color=col, lw=0.7, alpha=0.5)
                ax[1].plot(range(P.shape[1]), P.mean(0), color=col, lw=2.5, label=lab)
            ax[1].set_title("Pure data-feedback loop: sealed overall success")
            ax[1].legend()
        for a in ax:
            a.set_xlabel("round")
            a.set_ylabel("overall success f (sealed)")
        save(fig, "fig3_success_by_round.png")
    if ctx.get("fig4"):
        d = ctx["fig4"]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for key, col, lab in (("fb", OKABE[0], "data-feedback loop"), ("menu", OKABE[2], "menu loop (rounds 0/3/6)")):
            s = d.get(key)
            if s is None:
                continue
            ax.plot(s["levels"], s["sigma"], "o-", color=col, label=lab)
            ax.fill_between(s["levels"], s["sigma_ci"][0], s["sigma_ci"][1], color=col, alpha=0.2)
        if d.get("bound"):
            ax.axhline(d["bound"], color=OKABE[3], ls="--", label="1/pi0 bound (Prop. 13)")
        ax.axhline(1, color="grey", lw=0.8)
        ax.set_xlabel("capability level c (sealed overall success)")
        ax.set_ylabel("speedup sigma(c) = T'_base / T'_loop")
        ax.set_title("Scale-free speedup of the loop over its baseline")
        ax.legend(fontsize=7)
        save(fig, "fig4_speedup.png")
    if ctx.get("fig5"):
        bt = ctx["fig5"]
        types = list(bt)
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(types))
        for j, r in enumerate(("keep_if_better", "statistical", "structural")):
            ax.bar(x + (j - 1) * 0.27, [bt[t][r] for t in types], 0.27, label=r.replace("_", "-"), color=OKABE[j])
        ax.set_xticks(x, [f"{t}\n({bt[t]['truth']})" for t in types], fontsize=7)
        ax.set_ylabel("keep rate over 1000 replayed decisions")
        ax.set_ylim(0, 1.05)
        ax.axhline(H4_KEEP_BAD, color="black", ls=":", lw=0.8)
        ax.axhline(1 - H4_LOSE_GOOD, color="black", ls="--", lw=0.8)
        ax.set_title("Gate: keep rates by planted edit type and rule")
        ax.legend(fontsize=7)
        save(fig, "fig5_gate.png")
    if ctx.get("fig6"):
        fr = ctx["fig6"]
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(5)
        k = 0
        for arm in fr:
            for t, lab in ((0, "start"), (1, "final")):
                ax.bar(x + (k - 1.5) * 0.2, [fr[arm][u][t] for u in CORE_FAMILIES], 0.2, label=f"{arm} {lab}", color=OKABE[k])
                k += 1
        ax.set_xticks(x, CORE_FAMILIES)
        ax.set_ylabel("sealed solve rate (mean over runs)")
        ax.set_title("Per-family solve rate, start vs final, menu loop and baseline")
        ax.legend(fontsize=7)
        save(fig, "fig6_family_rates.png")
    return made


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--config", default="configs/fallback.yaml")
    ap.add_argument("--outer", type=int, default=200)
    ap.add_argument("--inner", type=int, default=300)
    ap.add_argument("--replays", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261130)
    a = ap.parse_args()
    R = a.results
    t0 = time.time()
    cfg = {}
    try:
        import yaml
        cfg = yaml.safe_load(open(a.config))
    except Exception:  # noqa: BLE001
        pass
    ctx = {"verdicts": {k: {"verdict": "not run", "reason": "inputs missing"} for k in ("H1", "H2", "H3", "H4", "exploratory")},
           "alpha": float(cfg.get("alpha", 0.05)), "n_accept": int(cfg.get("n_accept", 50))}
    summary, tables = {"generated_s": None}, ["# Results tables\n\nGenerated by `scripts/analyze.py` (frozen analysis).\n"]
    sections = [("A_task_graph", lambda: section_A(R, ctx)),
                ("B_planted_cases", lambda: section_B(R, ctx, a.outer, a.inner, np.random.default_rng(a.seed + 1))),
                ("C_audit", lambda: section_C(R, ctx, np.random.default_rng(a.seed + 2))),
                ("D_gate", lambda: section_D(R, ctx, np.random.default_rng(a.seed + 3), a.replays)),
                ("E_second_cycle", lambda: section_E(R, ctx, np.random.default_rng(a.seed + 4))),
                ("F_ledger", lambda: section_F(R, ctx))]
    for name, fn in sections:
        ts = time.time()
        try:
            out, tab = fn()
            tables.append(f"## {name}\n")
            tables.extend(tab)
        except NotRun as e:
            out = {"status": "not run", "reason": str(e)}
            tables.append(f"## {name}\n\nNot run: {e}\n")
        except Exception as e:  # noqa: BLE001
            out = {"status": "error", "error": repr(e), "traceback": traceback.format_exc()}
            tables.append(f"## {name}\n\nError: {e!r}\n")
        out["seconds"] = round(time.time() - ts, 1)
        summary[name] = out
    try:
        summary["figures"] = figures(ctx, os.path.join(R, "figures"))
    except Exception as e:  # noqa: BLE001
        summary["figures"] = {"status": "error", "error": repr(e), "traceback": traceback.format_exc()}
    for fn in ("power_sim.json", "phase0_calibration.json", "phase0_pilot.json"):
        d = try_load(os.path.join(R, fn))
        summary["inputs_" + fn[:-5]] = d if d is not None else {"status": "not run"}
    summary["verdicts"] = ctx["verdicts"]
    summary["generated_s"] = round(time.time() - t0, 1)
    tables.insert(1, "## Verdicts\n\n" + md_table(["hypothesis", "verdict", "reason"], [[k, v["verdict"], v["reason"]] for k, v in ctx["verdicts"].items()]) + "\n")
    os.makedirs(R, exist_ok=True)
    with open(os.path.join(R, "summary.json"), "w") as fh:
        json.dump(jsonable(summary), fh, indent=1)
    with open(os.path.join(R, "tables.md"), "w") as fh:
        fh.write("\n\n".join(tables) + "\n")
    print(f"analysis done in {summary['generated_s']} s")
    for name, _ in sections:
        print(f"  {name:16s} {summary[name].get('status')}" + (f" ({summary[name].get('reason') or summary[name].get('error')})" if summary[name].get("status") != "ok" else ""))
    for k, v in ctx["verdicts"].items():
        print(f"  {k:12s} {v['verdict']:14s} {v['reason']}")


if __name__ == "__main__":
    main()
