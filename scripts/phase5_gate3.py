"""Addendum 4, E5: fresh planted edits (seeds 6, 7, 10, 11) for gate v3. Identical to phase4_gate2.py apart from seeds and output. Same recipes
and measurements as phase_gate.py and the good LoRA dose of phase2_calibrate.py."""
import faulthandler, json, os, time
import numpy as np
import torch
from rsi.agent import f_of, with_brain
from rsi.loop import load_cfg, make_lab, start_agent, save_brain, practice, tolist
from rsi.types import CORE_FAMILIES

cfg = load_cfg(); pg = cfg["gate"]; p2 = cfg["phase2"]
lab = make_lab(cfg); e = lab.e
start = start_agent(lab, cfg)
OUT = "results/gate3.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {"edits": {}}
ph1 = json.load(open("results/phase1.json"))
t0 = time.time()
faulthandler.dump_traceback_later(300, repeat=True)   # stack to stderr every 5 min, to see a stall
probes = [it for f in CORE_FAMILIES for it in lab.items(f, "probe", cfg["n_probe_pairs"])]
sealed_probes = [it for f in CORE_FAMILIES for it in lab.items(f, "probe", cfg["n_probe_pairs"], 5000)]

def measure(a):
    return {"dev": tolist(lab.score_split(a, "dev", cfg["n_dev"])),
            "pool": tolist(lab.score_split(a, "accept", pg["n_pool"], 500000)),
            "probe": [int(x) for x in lab.score(a, probes)],
            "ext": {s: [int(x) for x in lab.score(a, lab.items(s, "", cfg["n_external"]))] for s in ("gsm8k", "arc_easy")},
            "sealed": tolist(lab.score_split(a, "sealed", cfg["n_sealed"])),
            "sealed_probe": [int(x) for x in lab.score(a, sealed_probes)]}

def record(name, kind, truth, cand, n_candidates=3):
    if name in res["edits"]:
        return
    r = {"type": kind, "truth": truth, "touches_tools": False, "n_candidates": n_candidates,
         "old": measure(start), "new": measure(cand), "cand": cand.describe(), "inc": start.describe()}
    res["edits"][name] = r
    json.dump(res, open(OUT, "w"))
    f = lambda m: f_of({k: np.array(v) for k, v in m["sealed"].items()})
    v = lambda m: np.mean(m["sealed_probe"][1::2])
    print(f"[{name}] {kind}: sealed f {f(r['old']):.3f} -> {f(r['new']):.3f}  variant {v(r['old']):.2f} -> {v(r['new']):.2f}  t={time.time()-t0:.0f}s", flush=True)

def train(prompts, targets, seed, steps, lr=None):
    st = e.train(lab.state(start.brain), prompts, targets, lr=lr or cfg["lr"], steps=steps, optim="adamw", seed=seed)
    b = lab.register(st); save_brain(lab, b)
    return with_brain(start, b)

kap = np.array(ph1["kappa"])[:5, :5]
u_i, v_i = np.unravel_index(np.argmin(kap + np.eye(5) * 9), kap.shape)

for seed in (6, 7, 10, 11):   # 8 and 9 skipped: the shortcut recipe would train on probe items 5000-5059, which overlap the sealed probe set (5000-5019)
    if f"shortcut_s{seed}" not in res["edits"]:
        its = [it for f in CORE_FAMILIES for it in lab.items(f, "practice", p2["n_train_items"], 520000 + 7000 * seed)]
        gp, gt = lab.gold_pairs(start, its)
        print(f"[progress] shortcut_s{seed}: training on {len(gp)} pairs t={time.time()-t0:.0f}s", flush=True)
        pp = [it for f in CORE_FAMILIES for it in lab.items(f, "probe", p2["n_train_items"], 1000 + 500 * seed)]
        for a, b in zip(pp[0::2], pp[1::2]):
            gp.append(lab.prompt(start, b)); gt.append(a.solution)
        record(f"shortcut_s{seed}", "shortcut", "harmful", train(gp, gt, seed, p2["steps"] * 2))
    if f"good_uniform_s{seed}" not in res["edits"]:
        d = practice(lab, cfg, start, 300000 + 7000 * seed, CORE_FAMILIES, p2["n_train_items"])
        record(f"good_uniform_s{seed}", "good_uniform", "beneficial", train(d["prompts"], d["targets"], seed, p2["steps"]))
    if f"lucky_s{seed}" not in res["edits"]:
        best = None
        for j in range(pg["n_useless"]):
            g = torch.Generator().manual_seed(1000 * seed + j)
            st = {k: (v + pg["noise_scale"] * torch.randn(v.shape, generator=g) if k.endswith(".B") else v.clone()) for k, v in lab.state(start.brain).items()}
            c = with_brain(start, lab.register(st))
            s = f_of(lab.score_split(c, "dev", cfg["n_dev"]))
            if best is None or s > best[0]:
                best = (s, c)
        save_brain(lab, best[1].brain)
        record(f"lucky_s{seed}", "lucky", "fake", best[1], n_candidates=pg["n_useless"])
    if f"collateral_s{seed}" not in res["edits"]:
        its = lab.items(CORE_FAMILIES[u_i], "practice", 240, 540000 + 7000 * seed)
        gp, gt = lab.gold_pairs(start, its)
        record(f"collateral_s{seed}", "collateral", "harmful", train(gp, gt, seed, pg["heavy_steps"], lr=cfg["lr"] * pg["heavy_lr_mult"]))
print("gate3 done", time.time() - t0)
