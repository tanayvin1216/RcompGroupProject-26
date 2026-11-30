"""Phase 0 pilot: does one dose of self-training move the solve rate, and how large is useless noise?"""
import json, sys, time
import numpy as np, torch
from rsi.agent import f_of, with_brain
from rsi.loop import load_cfg, make_lab, start_agent, practice
from rsi.types import CORE_FAMILIES

cfg = load_cfg(); lab = make_lab(cfg); e = lab.e
start = start_agent(lab, cfg)
t0 = time.time()
def ev(a): return lab.score_split(a, "practice", 60, 600000)
base = ev(start)
print("start", {f: round(v.mean(), 2) for f, v in base.items()}, "f", round(f_of(base), 3), flush=True)
d = practice(lab, cfg, start, 610000, CORE_FAMILIES, 60)
print("verified", d["table"], flush=True)
out = {"start": f_of(base)}
for lr, steps in [(2e-4, 16), (2e-4, 48), (5e-4, 48)]:
    st = e.train(lab.state(start.brain), d["prompts"], d["targets"], lr=lr, steps=steps, optim="adamw", seed=0)
    r = ev(with_brain(start, lab.register(st)))
    out[f"self lr{lr} steps{steps}"] = f_of(r)
    print(f"self-train lr={lr} steps={steps}", {f: round(v.mean(), 2) for f, v in r.items()}, "f", round(f_of(r), 3), f"t={time.time()-t0:.0f}", flush=True)
for scale in (0.002, 0.005, 0.01):
    g = torch.Generator().manual_seed(1)
    st = {k: (v + scale * torch.randn(v.shape, generator=g) if k.endswith(".B") else v.clone()) for k, v in lab.state(start.brain).items()}
    r = ev(with_brain(start, lab.register(st)))
    flips = np.mean([np.mean(r[f] != base[f]) for f in base])
    out[f"noise {scale}"] = [f_of(r), float(flips)]
    print(f"noise {scale}: f={f_of(r):.3f} flips={flips:.3f}", flush=True)
print("ledger", e.ledger.snapshot())
json.dump(out, open("results/phase0_pilot.json", "w"), indent=1)
