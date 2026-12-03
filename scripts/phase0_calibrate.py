"""Phase 0: throughput and difficulty calibration of the start model (calibration items are drawn
with a separate base seed and never appear in any experiment split).

Usage: PYTHONPATH=. python scripts/phase0_calibrate.py [n_per_cell] [model]
With a model name the result goes to results/phase0_calibration_<model size>.json."""
import json, sys, time
from rsi.engine import Engine
from rsi.agent import Agent, Lab
from rsi.tasks.splits import make_items
from rsi.types import ALL_FAMILIES, Procedure, ToolSpec

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
MODEL = sys.argv[2] if len(sys.argv) > 2 else None
OUT = "results/phase0_calibration.json" if MODEL is None else f"results/phase0_calibration_{MODEL.split('-')[-2]}.json"
e = Engine(MODEL) if MODEL else Engine(); lab = Lab(e, cache_path=":memory:")
variants = {
    "plain1-T3": Agent(lab.start_brain, Procedure("plain", 1), ToolSpec("T3")),
    "steps2-T3": Agent(lab.start_brain, Procedure("steps", 2), ToolSpec("T3")),
    "plain1-T1": Agent(lab.start_brain, Procedure("plain", 1), ToolSpec("T1", frozenset(["calc", "python", "check"]))),
}
out = {}
t0 = time.time()
for vn, ag in variants.items():
    for fam in ALL_FAMILIES:
        for d in range(1, 7):
            its = make_items(fam, "dev", N, difficulty=d, base_seed=991)
            out[f"{vn}/{fam}/{d}"] = float(lab.score(ag, its).mean())
    print(vn, {fam: [round(out[f"{vn}/{fam}/{d}"], 2) for d in range(1, 7)] for fam in ALL_FAMILIES}, f"t={time.time()-t0:.0f}s", flush=True)
led = e.ledger.snapshot()
print("items/s", led["gen_items"] / led["gen_seconds"], "mean new tokens", led["gen_tokens"] / led["gen_items"])
json.dump({"model": e.model.config.name_or_path, "n_per_cell": N, "solve_rates": out, "ledger": led}, open(OUT, "w"), indent=1)
