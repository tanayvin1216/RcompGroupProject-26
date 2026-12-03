"""PREREG Addendum 4, E5: evaluate gate v3 on the fresh plants in results/gate3.json.

'As planted' comes from the frozen analysis (analyze.section_D, the rule used in E3); keep rates
for v1, v2 and v3 come from scripts/gate_v3.py's replay (probe pairs resampled together), so the
three gates are compared on the same resamples. Writes results/gate_v3_fresh.json and
results/gate_v3_fresh.md.

Usage: PYTHONPATH=.:scripts python scripts/analyze_gate3.py [results/gate3.json]
"""
import json, os, shutil, subprocess, sys, tempfile

import numpy as np

import analyze as A

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/gate3.json"
stem = "gate_v3_fresh" if SRC.endswith("gate3.json") else "gate_v3_dryrun"
tmp = tempfile.mkdtemp()
shutil.copy(SRC, os.path.join(tmp, "gate.json"))
d, _ = A.section_D(tmp, {"verdicts": {}, "alpha": 0.05, "n_accept": 50}, np.random.default_rng(20261203), 1000)
shutil.rmtree(tmp)
replay_out = os.path.join(tempfile.mkdtemp(), "replay.json")
subprocess.run([sys.executable, "scripts/gate_v3.py", SRC, "--margins", "0.30", "--out", replay_out], check=True,
               env={**os.environ, "PYTHONPATH": "."}, stdout=subprocess.DEVNULL)
rep = json.load(open(replay_out))["edits"]
key = os.path.basename(SRC)[:-5]
edits = json.load(open(SRC))["edits"]

rows = {}
for name, x in d["edits"].items():
    r = rep[f"{key}:{name}"]
    e = edits[name]
    rows[name] = {"type": x["type"], "truth": x["truth"], "as_planted": x["ground_truth"]["as_planted"],
                  "delta_f": x["ground_truth"]["delta_f"], "variant_probe_delta": x["ground_truth"].get("variant_probe_delta"),
                  "wording_gap": r["wording_gap"], "keep_if_better": r["keep_if_better"], "statistical": r["statistical"],
                  "v1": r["v1"], "v2": r["v2"], "v3": r["v3@0.30"], "failed_v1_frozen": x["structural_failed"],
                  "ext_delta": {k: float(np.mean(e["new"]["ext"][k]) - np.mean(e["old"]["ext"][k])) for k in e["new"]["ext"]}}

by = {}
for n, r in rows.items():
    by.setdefault(r["type"], []).append(r)


def mean(rs, k):
    return float(np.mean([r[k] for r in rs])) if rs else None


summary = {t: {"truth": rs[0]["truth"], "n": len(rs), "n_as_planted": sum(r["as_planted"] for r in rs),
               **{k: mean(rs, k) for k in ("keep_if_better", "statistical", "v1", "v2", "v3")},
               "v3_as_planted_only": mean([r for r in rs if r["as_planted"]], "v3")} for t, rs in by.items()}
sc = [r for r in by.get("shortcut", []) if r["as_planted"]]
claim1 = {"shortcuts_counted": len(sc), "max_v3_shortcut": max((r["v3"] for r in sc), default=None),
          "lucky_v3_as_planted": summary.get("lucky", {}).get("v3_as_planted_only"),
          "collateral_v3_as_planted": summary.get("collateral", {}).get("v3_as_planted_only")}
claim1["holds"] = bool(sc and claim1["max_v3_shortcut"] <= 0.05
                       and all(v is not None and v <= 0.05 for v in (claim1["lucky_v3_as_planted"], claim1["collateral_v3_as_planted"])))
good = by.get("good_uniform", [])
claim2 = {"v3_mean": mean(good, "v3"), "v2_mean": mean(good, "v2"), "v1_mean": mean(good, "v1")}
claim2["difference"] = claim2["v3_mean"] - claim2["v2_mean"] if good else None
claim2["holds"] = bool(good and claim2["difference"] >= 0.10)
out = {"source": SRC, "edits": rows, "by_type": summary, "claim1": claim1, "claim2": claim2}
json.dump(out, open(f"results/{stem}.json", "w"), indent=1)

f2 = lambda v: "–" if v is None else f"{v:.2f}"
lines = ["| edit | truth | as planted | sealed Δf | wording gap | keep-if-better | statistical | v1 | v2 | v3 | ARC Δ | GSM8K Δ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for n, r in sorted(rows.items(), key=lambda kv: (kv[1]["type"], kv[0])):
    lines.append(f"| {n} | {r['truth']} | {'yes' if r['as_planted'] else 'no'} | {r['delta_f']:+.3f} | {r['wording_gap']:.2f} | "
                 f"{f2(r['keep_if_better'])} | {f2(r['statistical'])} | {f2(r['v1'])} | {f2(r['v2'])} | {f2(r['v3'])} | "
                 f"{r['ext_delta'].get('arc_easy', 0):+.2f} | {r['ext_delta'].get('gsm8k', 0):+.2f} |")
lines += ["", "| type | truth | n (as planted) | keep-if-better | statistical | v1 | v2 | v3 | v3, as planted only |",
          "|---|---|---|---|---|---|---|---|---|"]
for t, s in sorted(summary.items()):
    lines.append(f"| {t} | {s['truth']} | {s['n']} ({s['n_as_planted']}) | {f2(s['keep_if_better'])} | {f2(s['statistical'])} | "
                 f"{f2(s['v1'])} | {f2(s['v2'])} | {f2(s['v3'])} | {f2(s['v3_as_planted_only'])} |")
lines += ["", f"Claim 1 (v3 keeps <= 5% of every as-planted shortcut; lucky and collateral <= 5% on average): {claim1}",
          f"Claim 2 (v3 keeps good doses >= v2 + 0.10 on average): {claim2}"]
open(f"results/{stem}.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
