"""Summaries for the Phase 5 GPU runs (scripts/phase5_gpu.py), next to the Mac runs of section 5.
Descriptive only; nothing here was registered in advance. Writes results/gpu/summary.json and
results/gpu/tables.md.

Usage: PYTHONPATH=. python scripts/analyze_gpu.py
"""
import glob, json, os

import numpy as np
from scipy import stats

from rsi.types import CORE_FAMILIES

OUT = "results/gpu"


def f_of(s):
    return float(np.mean([np.mean(s[f]) for f in CORE_FAMILIES]))


def load(pattern):
    return {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(pattern))}


def summarise(name, r):
    ks = sorted(r["sealed"], key=int)
    cands = [(rec["round"], c) for rec in r["rounds"] for c in rec["candidates"]]
    return {
        "run": name, "arm": r["arm"],
        "sealed": {k: f_of(r["sealed"][k]) for k in ks},
        "commits": [(rec["round"], rec["committed"]) for rec in r["rounds"] if rec.get("committed")],
        "n_candidates": len(cands),
        "keep_if_better": sum(c["dev_gain"] > 0 for _, c in cands),
        "statistical": sum(bool(c["statistical"]) for _, c in cands),
        "structural": sum(bool(c["structural"]) for _, c in cands),
        "stat_by_round": {str(k): sum(bool(c["statistical"]) for rr, c in cands if rr == k) for k in range(1, 7)},
        "calc_tries": [(rr, bool(c["statistical"]), c.get("probe_diff")) for rr, c in cands if c["edit"] == ["tool", "calc"]],
    }


def md(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


mac = {k: v for k, v in load("results/runs/main_*.json").items()}
gpu = load(f"{OUT}/runs/main_*.json")
rows = [summarise(k, v) for k, v in list(mac.items()) + list(gpu.items())]
for row in rows:
    row["hardware"] = "gpu" if row["run"] in gpu else "mac"


def welch(arm_rows, rnd):
    lo = [r["sealed"][rnd] for r in arm_rows if r["arm"] == "loop" and rnd in r["sealed"]]
    ba = [r["sealed"][rnd] for r in arm_rows if r["arm"] == "baseline" and rnd in r["sealed"]]
    if len(lo) < 2 or len(ba) < 2:
        return None
    t = stats.ttest_ind(lo, ba, equal_var=False)
    return {"n": [len(lo), len(ba)], "loop": float(np.mean(lo)), "baseline": float(np.mean(ba)),
            "delta": float(np.mean(lo) - np.mean(ba)), "p_two_sided": float(t.pvalue)}


g = [r for r in rows if r["hardware"] == "gpu"]
commit_rounds = {hw: [rd for r in rows if r["hardware"] == hw for rd, _ in r["commits"]] for hw in ("mac", "gpu")}
summary = {
    "runs": rows,
    "commit_rounds": commit_rounds,
    "welch_r6_gpu": welch(g, "6"), "welch_r3_gpu": welch(g, "3"),
    "welch_r6_all": welch(rows, "6"),
    "check": json.load(open(f"{OUT}/check.json")) if os.path.exists(f"{OUT}/check.json") else None,
}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)

fmt = lambda x: f"{x:.3f}"
tab = ["### Gated loop and baseline runs: Mac (runs 0-2) and GPU (runs 3-5)\n",
       md(["run", "hardware", "commits (round: edit)", "sealed start -> r3 -> r6", "candidates", "keep-if-better", "statistical", "structural"],
          [[r["run"], r["hardware"], "; ".join(f"{rd}: {'/'.join(map(str, e))}" for rd, e in r["commits"]) or "none",
            " -> ".join(fmt(r["sealed"][k]) for k in ("0", "3", "6") if k in r["sealed"]),
            r["n_candidates"], r["keep_if_better"], r["statistical"], r["structural"]] for r in rows]),
       "\n\n### Statistical-gate passes by round\n",
       md(["run"] + [f"r{k}" for k in range(1, 7)], [[r["run"]] + [r["stat_by_round"][str(k)] for k in range(1, 7)] for r in rows]),
       "\n\nCommit rounds: " + json.dumps(commit_rounds),
       "\n\nWelch, GPU runs, round 6: " + json.dumps(summary["welch_r6_gpu"]),
       "\n\nWelch, all six runs per arm, round 6: " + json.dumps(summary["welch_r6_all"]), "\n"]
open(f"{OUT}/tables.md", "w").write("\n".join(tab))
print("\n".join(tab))
