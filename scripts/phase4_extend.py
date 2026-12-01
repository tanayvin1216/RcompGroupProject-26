"""Follow-up runs of Addendum 3: E1 (replication of the feedback loop against its baseline, run
ids 3-9, and 12-round runs 10-12) and E2 (probe accuracy by wording, every round)."""
import json, os, sys, time
from dataclasses import replace
import numpy as np
from rsi.loop import load_cfg, make_lab, start_agent, run_feedback, agent_from
from rsi.types import CORE_FAMILIES

cfg = load_cfg(); lab = make_lab(cfg)
start = start_agent(lab, cfg)
PROBES = [it for s0 in (0, 5000) for f in CORE_FAMILIES for it in lab.items(f, "probe", cfg["n_probe_pairs"], s0)]
stages = sys.argv[1:] or ["rep", "old", "long"]
t0 = time.time()

def probes(agent):
    sc = lab.score(agent, PROBES)
    return {"probe_default": float(sc[0::2].mean()), "probe_variant": float(sc[1::2].mean()), "probe_items": [int(x) for x in sc]}

def pair(r, rounds=None, prefix="fbx"):
    for arm in ("loop", "baseline"):
        run_feedback(lab, cfg, arm, r, f"results/runs/{prefix}_{arm}_{r}.json", rounds=rounds, on_round=probes)

if "rep" in stages:
    for r in range(3, 10):
        pair(r)
if "rep_rev" in stages:
    for r in reversed(range(3, 10)):
        pair(r)
if "old" in stages:
    out = {"start": probes(start)}
    for name in [f"fb_{a}_{r}" for a in ("loop", "baseline") for r in range(3)]:
        out[name] = probes(agent_from(lab, json.load(open(f"results/runs/{name}.json"))["final"]))
    json.dump(out, open("results/ext_probes_old.json", "w"))
    print("old probes", {k: (round(v["probe_default"], 3), round(v["probe_variant"], 3)) for k, v in out.items()}, flush=True)
if "long" in stages:
    for r in range(10, 13):
        pair(r, rounds=12, prefix="fbl")
print("phase4 done", stages, time.time() - t0)
