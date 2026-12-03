"""Addendum 4: feasibility of the full-scale run (1.5B model) on the current GPU. Measures peak
memory and throughput for generation and LoRA training with the engine exactly as the study uses
it (float32), backing off the batch size on out-of-memory. Writes results/gpu/fullscale_probe.json.
It does not run any part of the study.

Usage: PYTHONPATH=. python scripts/phase5_fullscale_probe.py [model]
"""
import json, os, sys, time

import torch

from rsi.agent import Lab
from rsi.engine import Engine
from rsi.loop import load_cfg, start_agent, practice
from rsi.types import CORE_FAMILIES

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct"
OUT = "results/gpu/fullscale_probe.json"
os.makedirs("results/gpu", exist_ok=True)
cfg = load_cfg()
res = {"model": MODEL, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       "gpu_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else None,
       "trials": []}


def save():
    json.dump(res, open(OUT, "w"), indent=1)


for gen_batch, train_batch in ((96, 16), (48, 8), (24, 4), (12, 2)):
    trial = {"gen_batch": gen_batch, "train_batch": train_batch}
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        e = Engine(MODEL, r=cfg["lora_r"], alpha=cfg["lora_alpha"], seed=0, gen_batch=gen_batch, train_batch=train_batch)
        lab = Lab(e, cache_path=f"results/gpu/fullscale_cache_{gen_batch}.sqlite", base_seed=cfg["base_seed"])
        trial["weights_gb"] = torch.cuda.memory_allocated() / 2**30
        start = start_agent(lab, cfg)
        items = [it for f in CORE_FAMILIES for it in lab.items(f, "sealed", 40, 0)]
        t0 = time.time(); sc = lab.score(start, items); trial["gen_seconds_per_item"] = (time.time() - t0) / len(items)
        trial["start_f_on_200"] = float(sc.mean())
        data = practice(lab, cfg, start, 9_000_000, CORE_FAMILIES, 20)
        n = len(data["prompts"]); trial["n_verified"] = n
        if n:
            t0 = time.time()
            e.train(lab.state(start.brain), data["prompts"], data["targets"], lr=cfg["lr"], steps=4, optim="adamw", seed=0)
            trial["train_seconds_per_step"] = (time.time() - t0) / 4
        trial["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        trial["ok"] = True
    except Exception as err:  # noqa: BLE001
        trial.update(ok=False, error=f"{type(err).__name__}: {str(err)[:300]}",
                     peak_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None)
    res["trials"].append(trial); save()
    print(trial, flush=True)
    try:
        del lab, e
    except NameError:
        pass
    torch.cuda.empty_cache()
    if trial.get("ok"):
        break
save()
