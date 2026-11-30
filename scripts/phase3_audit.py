"""Phase 3: audit. Full-menu loop vs non-recursive baseline, C2/C3 systems at round 6, the pure
data-feedback loop in both arms, and single-family loops for the 1/pi0 bound."""
import json, os, sys, time
from dataclasses import replace
import numpy as np
from rsi.agent import Agent
from rsi.loop import load_cfg, make_lab, start_agent, run_loop, run_feedback, agent_from, tolist
from rsi.types import CORE_FAMILIES, TOOL_KINDS, ToolSpec

cfg = load_cfg(); lab = make_lab(cfg)
start = start_agent(lab, cfg)
os.makedirs("results/runs", exist_ok=True)
OUT = "results/phase3.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {"audit": {}}
ALLT = frozenset(TOOL_KINDS)
stages = sys.argv[1:] or ["menu", "feedback", "audit", "single"]
t0 = time.time()

def sealed(agent):
    return tolist(lab.score_split(agent, "sealed", cfg["n_sealed"]))

if "menu" in stages:
    for r in range(cfg["runs"]):
        run_loop(lab, cfg, "loop", r, f"results/runs/main_loop_{r}.json")
        run_loop(lab, cfg, "baseline", r, f"results/runs/main_baseline_{r}.json")

if "feedback" in stages:
    for r in range(cfg["runs"]):
        run_feedback(lab, cfg, "loop", r, f"results/runs/fb_loop_{r}.json")
        run_feedback(lab, cfg, "baseline", r, f"results/runs/fb_baseline_{r}.json")

if "feedback_rev" in stages:      # same runs, last first, for a second process working toward the main chain
    for r in reversed(range(cfg["runs"])):
        run_feedback(lab, cfg, "baseline", r, f"results/runs/fb_baseline_{r}.json")
        run_feedback(lab, cfg, "loop", r, f"results/runs/fb_loop_{r}.json")

if "audit" in stages:
    # C2 (eight hybrids) and C3 (four toolkits) for the final agent of every loop run, menu and feedback
    for name in [f"main_loop_{r}" for r in range(cfg["runs"])] + [f"fb_loop_{r}" for r in range(cfg["runs"])]:
        if name in res["audit"] or not os.path.exists(f"results/runs/{name}.json"):
            continue
        q = agent_from(lab, json.load(open(f"results/runs/{name}.json"))["final"]); p = start
        a = {"hybrids": {}, "tools": {}}
        for S in ["", "B", "P", "K", "BP", "BK", "PK", "BPK"]:
            a["hybrids"][S] = sealed(Agent(q.brain if "B" in S else p.brain, q.procedure if "P" in S else p.procedure,
                                           q.tools if "K" in S else p.tools))
        for v, ag in (("p", p), ("q", q)):
            for T in ("T1", "T2a", "T2b", "T3"):
                a["tools"][f"{v}/{T}"] = sealed(replace(ag, tools=ToolSpec(T, ALLT if T != "T3" else frozenset())))
        res["audit"][name] = a
        json.dump(res, open(OUT, "w"))
        print(f"[audit {name}] t={time.time()-t0:.0f}s", flush=True)

if "single" in stages:
    pi0 = {f: float(np.mean(v)) for f, v in sealed(start).items()}
    order = sorted(pi0, key=pi0.get)
    fams = [order[0], order[-1]]
    res["single_families"] = fams
    c1 = dict(cfg); c1["n_practice"] = 3 * cfg["n_practice"]
    for f in fams:
        for r in range(cfg["runs"]):
            run_feedback(lab, c1, "loop", r, f"results/runs/single_{f}_loop_{r}.json", families=[f], tag="single")
            run_feedback(lab, c1, "baseline", r, f"results/runs/single_{f}_baseline_{r}.json", families=[f], tag="single")
if os.path.exists(OUT):
    disk = json.load(open(OUT))
    disk["audit"].update(res["audit"])
    for k, v in res.items():
        if k != "audit":
            disk[k] = v
    res = disk
res["ledger_" + "_".join(stages)] = lab.e.ledger.snapshot()
json.dump(res, open(OUT, "w"))
print("phase3 done", stages, time.time() - t0)
