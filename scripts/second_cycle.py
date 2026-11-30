"""Exploratory: every system built so far gets a three-round data-feedback cycle on the reserve
family (bin packing). Records the reserve-family solve rate before and after."""
import glob, json, os, time
import numpy as np
from rsi.loop import load_cfg, make_lab, run_feedback, agent_from, start_agent

cfg = load_cfg(); lab = make_lab(cfg)
c2 = dict(cfg); c2["n_practice"] = 3 * cfg["n_practice"]
os.makedirs("results/runs/cycle2", exist_ok=True)
systems = {"start": None}
ph2 = json.load(open("results/phase2.json"))
for p in sorted(glob.glob("results/runs/main_loop_*.json") + glob.glob("results/runs/fb_loop_*.json")):   # loop arms only, to fit the night
    systems["run:" + os.path.basename(p)[:-5]] = json.load(open(p))["final"]
for name, c in ph2["cases"].items():
    systems["planted:" + name] = c["q"]
out, t0 = {}, time.time()
for name, final in systems.items():
    start = start_agent(lab, cfg) if final is None else agent_from(lab, final)
    r = run_feedback(lab, c2, "loop", 0, f"results/runs/cycle2/{name.replace(':', '_')}.json", families=["binpacking"],
                     eval_families=["binpacking"], rounds=cfg["cycle2"]["rounds"], start=start, tag="cycle2",
                     n_sealed=cfg["cycle2"]["n_sealed"])
    pis = [float(np.mean(r["sealed"][str(k)]["binpacking"])) if str(k) in r["sealed"] else float(np.mean(r["sealed"][k]["binpacking"])) for k in range(cfg["cycle2"]["rounds"] + 1)]
    out[name] = {"pi": pis, "gain": pis[-1] - pis[0], "final": final}
    print(f"[cycle2 {name}] {pis} t={time.time()-t0:.0f}s", flush=True)
    json.dump(out, open("results/cycle2.json", "w"), indent=1)
print("cycle2 done", time.time() - t0)
