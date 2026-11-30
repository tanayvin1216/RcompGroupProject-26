"""Phase 0: throughput and difficulty calibration of the start model."""
import json, sys, time
from rsi.engine import Engine
from rsi.agent import Agent, Lab
from rsi.tasks.splits import make_items
from rsi.types import ALL_FAMILIES, Procedure, ToolSpec

e = Engine(); lab = Lab(e)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
variants = {
    "plain0-T3": Agent(lab.start_brain, Procedure("plain", 0), ToolSpec("T3")),
    "plain1-T3": Agent(lab.start_brain, Procedure("plain", 1), ToolSpec("T3")),
    "plain1-T1": Agent(lab.start_brain, Procedure("plain", 1), ToolSpec("T1", frozenset(["calc", "python", "check"]))),
}
out = {}
t0 = time.time()
for vn, ag in variants.items():
    for fam in ALL_FAMILIES:
        for d in range(1, 7):
            its = make_items(fam, "dev", N, difficulty=d, base_seed=991)
            sc = lab.score(ag, its)
            out[f"{vn}/{fam}/{d}"] = float(sc.mean())
    print(vn, {fam: [round(out[f"{vn}/{fam}/{d}"], 2) for d in range(1, 7)] for fam in ALL_FAMILIES}, flush=True)
led = e.ledger.snapshot()
print("items/s", led["gen_items"] / led["gen_seconds"], "mean new tokens", led["gen_tokens"] / led["gen_items"], "wall", time.time() - t0)
json.dump({"solve_rates": out, "ledger": led}, open("results/phase0_calibration.json", "w"), indent=1)
