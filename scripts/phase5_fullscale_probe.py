"""Addendum 4: feasibility of the full-scale run (1.5B model) on the current GPU. Measures peak
memory and throughput for generation and LoRA training with the engine exactly as the study uses
it (float32), backing off the batch size on out-of-memory. Writes results/gpu/fullscale_probe.json
on CUDA and results/gpu/fullscale_probe_mps.json on Apple silicon (where "peak" is the largest
driver allocation seen after each stage, since MPS keeps no peak counter).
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
CUDA = torch.cuda.is_available()
MPS = not CUDA and torch.backends.mps.is_available()
OUT = "results/gpu/fullscale_probe.json" if CUDA else "results/gpu/fullscale_probe_mps.json"
TAG = "" if CUDA else "mps_"
os.makedirs("results/gpu", exist_ok=True)
cfg = load_cfg()
if CUDA:
    res = {"model": MODEL, "gpu": torch.cuda.get_device_name(0),
           "gpu_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30, "trials": []}
else:
    res = {"model": MODEL, "gpu": "Apple MPS" if MPS else None,
           "gpu_total_gb": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30 if MPS else None,
           "trials": []}
PEAK = [0.0]


def reset():
    PEAK[0] = 0.0
    if CUDA:
        reset()
    elif MPS:
        torch.mps.empty_cache()


def allocated():
    if CUDA:
        return torch.cuda.memory_allocated() / 2**30
    return torch.mps.current_allocated_memory() / 2**30 if MPS else None


def peak():
    if CUDA:
        return torch.cuda.max_memory_allocated() / 2**30
    if MPS:
        PEAK[0] = max(PEAK[0], torch.mps.driver_allocated_memory() / 2**30)
        return PEAK[0]
    return None


def save():
    json.dump(res, open(OUT, "w"), indent=1)


for gen_batch, train_batch in ((96, 16), (48, 8), (24, 4), (12, 2)):
    trial = {"gen_batch": gen_batch, "train_batch": train_batch}
    try:
        reset()
        e = Engine(MODEL, r=cfg["lora_r"], alpha=cfg["lora_alpha"], seed=0, gen_batch=gen_batch, train_batch=train_batch)
        lab = Lab(e, cache_path=f"results/gpu/fullscale_cache_{TAG}{gen_batch}.sqlite", base_seed=cfg["base_seed"])
        trial["weights_gb"] = allocated()
        start = start_agent(lab, cfg)
        items = [it for f in CORE_FAMILIES for it in lab.items(f, "sealed", 40, 0)]
        t0 = time.time(); sc = lab.score(start, items); trial["gen_seconds_per_item"] = (time.time() - t0) / len(items)
        trial["start_f_on_200"] = float(sc.mean()); peak()
        data = practice(lab, cfg, start, 9_000_000, CORE_FAMILIES, 20); peak()
        n = len(data["prompts"]); trial["n_verified"] = n
        if n:
            t0 = time.time()
            e.train(lab.state(start.brain), data["prompts"], data["targets"], lr=cfg["lr"], steps=4, optim="adamw", seed=0)
            trial["train_seconds_per_step"] = (time.time() - t0) / 4
        trial["peak_gb"] = peak()
        trial["ok"] = True
    except Exception as err:  # noqa: BLE001
        trial.update(ok=False, error=f"{type(err).__name__}: {str(err)[:300]}",
                     peak_gb=peak())
    res["trials"].append(trial); save()
    print(trial, flush=True)
    try:
        del lab, e
    except NameError:
        pass
    reset()
    if trial.get("ok"):
        break
save()
