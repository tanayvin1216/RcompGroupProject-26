"""Phase 5 (2 Dec, exploratory, not pre-registered): runs on an NVIDIA GPU (CUDA), kept apart from
the Mac (MPS) results in results/gpu/ with their own generation cache.

  check  device and sandbox self-test; start model's sealed score against the Mac value (0.293);
         the calculator edit's probe change on the original probe set and on two fresh ones
  menu   three more gated loop runs and three baseline runs (run ids 3-5, fresh items) to see
         whether commits again fall only in rounds 5 and 6 (REPORT section 11.5)

Usage: PYTHONPATH=. python scripts/phase5_gpu.py check menu
"""
import json, os, platform, sys, time
from dataclasses import replace

import numpy as np
import torch

from rsi.loop import load_cfg, make_lab, start_agent, run_loop, tolist
from rsi.tools.sandbox import run_python
from rsi.types import CORE_FAMILIES, ToolSpec

OUT = "results/gpu"
os.makedirs(f"{OUT}/runs", exist_ok=True)
stages = sys.argv[1:] or ["check", "menu"]
t0 = time.time()


def log(*a):
    print(f"[phase5 t={time.time() - t0:.0f}s]", *a, flush=True)


cfg = load_cfg()
lab = make_lab(cfg, cache=f"{OUT}/cache.sqlite")
start = start_agent(lab, cfg)
log("device", lab.e.device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")

if "check" in stages:
    res = {"device": lab.e.device, "torch": torch.__version__, "platform": platform.platform(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "sandbox_selftest": run_python("print(6*7)")}
    log("sandbox self-test ->", res["sandbox_selftest"])
    sealed = tolist(lab.score_split(start, "sealed", cfg["n_sealed"]))
    mac = json.load(open("results/runs/main_loop_0.json"))["sealed"]["0"]
    res["start_sealed"] = sealed
    res["start_f"] = float(np.mean([np.mean(sealed[f]) for f in CORE_FAMILIES]))
    res["start_f_mac"] = float(np.mean([np.mean(mac[f]) for f in CORE_FAMILIES]))
    res["start_item_agreement_with_mac"] = float(np.mean(np.concatenate(
        [np.array(sealed[f]) == np.array(mac[f]) for f in CORE_FAMILIES])))
    log("start f gpu", round(res["start_f"], 3), "mac", round(res["start_f_mac"], 3),
        "item agreement", round(res["start_item_agreement_with_mac"], 3))
    calc = replace(start, tools=ToolSpec(start.tools.toolkit, frozenset({"calc"})))
    res["calc_probe"] = {}
    for s0 in (0, 9000, 12000):         # 0 = the gate's probe set; 9000 and 12000 are fresh
        items = [it for f in CORE_FAMILIES for it in lab.items(f, "probe", cfg["n_probe_pairs"], s0)]
        a, b = lab.score(start, items), lab.score(calc, items)
        res["calc_probe"][str(s0)] = {"start": float(a.mean()), "calc": float(b.mean()), "diff": float(b.mean() - a.mean()),
                                      "start_variant": float(a[1::2].mean()), "calc_variant": float(b[1::2].mean())}
        log("calc probe set", s0, res["calc_probe"][str(s0)])
    json.dump(res, open(f"{OUT}/check.json", "w"), indent=1)

if "menu" in stages:
    for r in (3, 4, 5):
        for arm in ("loop", "baseline"):
            out = run_loop(lab, cfg, arm, r, f"{OUT}/runs/main_{arm}_{r}.json")
            if out:
                log(arm, r, "commits", [(x["round"], x["committed"]) for x in out["rounds"] if x.get("committed")])

log("phase5 done", stages)
