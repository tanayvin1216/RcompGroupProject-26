"""Gate v3 (Addendum 4): replay saved planted edits through keep-if-better, the statistical gate,
the registered structural gate (v1), the variant-only probe gate (v2) and the wording-gap gate
(v3), with the same resampling as REPORT section 7 except that probe items are resampled as
(default, variant) pairs.

Usage: PYTHONPATH=. python scripts/gate_v3.py results/gate.json results/gate2.json [--margins 0.2,0.3,0.4]
       [--out results/gate_v3_design.json]
"""
import argparse, json

import numpy as np

from rsi.stats.gate import keep_if_better, statistical_gate, structural_gate, structural_gate_v3
from rsi.types import CORE_FAMILIES

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--margins", default="0.30")
ap.add_argument("--n_rep", type=int, default=1000)
ap.add_argument("--n_accept", type=int, default=50)
ap.add_argument("--alpha", type=float, default=0.05)
ap.add_argument("--out", default=None)
args = ap.parse_args()
margins = [float(m) for m in args.margins.split(",")]
rng = np.random.default_rng(20261202)


def arr(d):
    return {k: np.asarray(v, float) for k, v in d.items()}


def sub(d, idx):
    return {u: d[u][idx[u]] for u in d}


def replay(e):
    o, n = e["old"], e["new"]
    po, pn, do, dn = arr(o["pool"]), arr(n["pool"]), arr(o["dev"]), arr(n["dev"])
    pr_o, pr_n = np.asarray(o["probe"], float), np.asarray(n["probe"], float)
    npairs = len(pr_o) // 2
    ext_o = {k: np.asarray(v, float) for k, v in o.get("ext", {}).items()}
    ext_n = {k: np.asarray(n["ext"][k], float) for k in ext_o}
    tt = bool(e.get("touches_tools")) and "pool_T2a" in o
    if tt:
        to, tn = arr(o["pool_T2a"]), arr(n["pool_T2a"])
    keep = {"keep_if_better": float(keep_if_better(dn, do)["commit"]), "statistical": 0, "v1": 0, "v2": 0,
            **{f"v3@{m:.2f}": 0 for m in margins}}
    for _ in range(args.n_rep):
        idx = {u: rng.choice(len(po[u]), size=min(args.n_accept, len(po[u])), replace=False) for u in po}
        an, ao = sub(pn, idx), sub(po, idx)
        keep["statistical"] += statistical_gate(an, ao, e["n_candidates"], args.alpha)["commit"]
        pairs = rng.integers(0, npairs, npairs)
        items = np.stack([2 * pairs, 2 * pairs + 1], 1).ravel()          # (default, variant) kept together
        ei = {k: rng.integers(0, len(v), len(v)) for k, v in ext_o.items()}
        kw = dict(alpha=args.alpha, external_new={k: ext_n[k][ei[k]] for k in ext_o} or None,
                  external_old={k: ext_o[k][ei[k]] for k in ext_o} or None)
        if tt:
            kw.update(touches_tools=True, tool_new={"T1": an, "T2a": sub(tn, idx)}, tool_old={"T1": ao, "T2a": sub(to, idx)})
        keep["v1"] += structural_gate(an, ao, e["n_candidates"], probe_new=pr_n[items], probe_old=pr_o[items], **kw)["commit"]
        var = 2 * pairs + 1
        keep["v2"] += structural_gate(an, ao, e["n_candidates"], probe_new=pr_n[var], probe_old=pr_o[var], **kw)["commit"]
        for m in margins:
            keep[f"v3@{m:.2f}"] += structural_gate_v3(an, ao, e["n_candidates"], probe_new=pr_n[items],
                                                      probe_old=pr_o[items], margin=m, **kw)["commit"]
    out = {k: (v / args.n_rep if k != "keep_if_better" else v) for k, v in keep.items()}
    d = (pr_n[0::2] - pr_o[0::2]) - (pr_n[1::2] - pr_o[1::2])
    out["wording_gap"] = float(d.mean())
    out["sealed_delta"] = float(np.mean([np.mean(n["sealed"][u]) - np.mean(o["sealed"][u]) for u in CORE_FAMILIES]))
    return out


res = {}
for path in args.files:
    for name, e in json.load(open(path))["edits"].items():
        r = replay(e)
        r.update(type=e["type"], truth=e["truth"], source=path)
        res[f"{path.split('/')[-1][:-5]}:{name}"] = r

cols = ["keep_if_better", "statistical", "v1", "v2"] + [f"v3@{m:.2f}" for m in margins]
print("| edit | truth | gap | " + " | ".join(cols) + " |")
print("|---" * (len(cols) + 3) + "|")
for k, r in sorted(res.items(), key=lambda kv: (kv[1]["truth"], kv[1]["type"], kv[0])):
    print(f"| {k} | {r['truth']} | {r['wording_gap']:.2f} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |")
by = {}
for r in res.values():
    by.setdefault(r["type"], []).append(r)
print("\n| type | n | " + " | ".join(cols) + " |")
print("|---" * (len(cols) + 2) + "|")
for t, rs in sorted(by.items()):
    print(f"| {t} | {len(rs)} | " + " | ".join(f"{np.mean([r[c] for r in rs]):.2f}" for c in cols) + " |")
if args.out:
    json.dump({"margins": margins, "n_rep": args.n_rep, "edits": res,
               "by_type": {t: {"n": len(rs), "truth": rs[0]["truth"], **{c: float(np.mean([r[c] for r in rs])) for c in cols}}
                           for t, rs in by.items()}}, open(args.out, "w"), indent=1)
