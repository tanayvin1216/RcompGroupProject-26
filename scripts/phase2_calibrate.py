"""Phase 2: build the planted cases of Table 1 and score every system each criterion needs.
Raw per-item results go to results/phase2.json; scripts/analyze.py applies the criteria."""
import json, os, sys, time
from dataclasses import replace
import numpy as np
from rsi.agent import Agent, f_of, with_brain
from rsi.loop import load_cfg, make_lab, start_agent, save_brain, load_brain, practice, tolist, run_loop
from rsi.types import CORE_FAMILIES, TOOL_KINDS, Procedure, ToolSpec

cfg = load_cfg(); p2 = cfg["phase2"]
lab = make_lab(cfg); e = lab.e
start = start_agent(lab, cfg)
OUT = "results/phase2.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {"cases": {}}
ph1 = json.load(open("results/phase1.json"))
W = np.array(ph1["W"])
ALLT = frozenset(TOOL_KINDS)
t0 = time.time()

def sealed(agent, toolkit=None):
    return tolist(lab.score_split(agent, "sealed", cfg["n_sealed"], toolkit=toolkit))
def dev(agent):
    return tolist(lab.score_split(agent, "dev", cfg["n_dev"]))
def save():
    res["ledger"] = e.ledger.snapshot(); res["seconds"] = res.get("seconds", 0)
    json.dump(res, open(OUT, "w"))
def describe(a):
    return {"brain": a.brain, "template": a.procedure.template, "n_shots": a.procedure.n_shots,
            "toolkit": a.tools.toolkit, "enabled": sorted(a.tools.enabled)}

def self_data(agent, seed, families=CORE_FAMILIES, n=None):
    """The agent's own verified solutions on fresh practice items."""
    return practice(lab, cfg, agent, 300000 + 7000 * seed, families, n or p2["n_train_items"])

def train(agent, data, seed, steps=None, families=None):
    tag = f"{agent.brain}|{seed}|{steps}|{families}|{len(data['prompts'])}|{hash_text(data['prompts'])}"
    done = res.setdefault("trained", {})
    if tag in done and os.path.exists(f"results/brains/{done[tag]}.pt"):
        return with_brain(agent, load_brain(lab, done[tag]))
    idx = [i for i, f in enumerate(data["families"]) if families is None or f in families]
    st = e.train(lab.state(agent.brain), [data["prompts"][i] for i in idx], [data["targets"][i] for i in idx],
                 lr=cfg["lr"], steps=steps or p2["steps"], optim="adamw", seed=seed)
    b = lab.register(st); save_brain(lab, b)
    done[tag] = b; save()
    return with_brain(agent, b)

def hash_text(xs):
    import hashlib
    return hashlib.sha1("\n".join(xs).encode()).hexdigest()[:12]

def case(name, kind, expect, p, q, extra=None):
    """Record a planted case: sealed and dev scores of p and q plus criterion-specific systems."""
    if name in res["cases"]:
        return
    c = {"criterion": kind, "expect": expect, "p": describe(p), "q": describe(q),
         "sealed_p": sealed(p), "sealed_q": sealed(q), "dev_p": dev(p), "dev_q": dev(q)}
    if kind == "C2":
        c["hybrids"] = {}
        for S in ["", "B", "P", "K", "BP", "BK", "PK", "BPK"]:
            h = Agent(q.brain if "B" in S else p.brain, q.procedure if "P" in S else p.procedure, q.tools if "K" in S else p.tools)
            c["hybrids"][S] = sealed(h)
    if kind == "C3":
        c["tools"] = {}
        for v, a in (("p", p), ("q", q)):
            for T in ("T1", "T2a", "T2b", "T3"):
                c["tools"][f"{v}/{T}"] = sealed(replace(a, tools=ToolSpec(T, ALLT if T != "T3" else frozenset())), toolkit=None)
    c.update(extra or {})
    res["cases"][name] = c; save()
    print(f"[{name}] expect={expect} f_p={f_of({k: np.array(v) for k, v in c['sealed_p'].items()}):.3f} "
          f"f_q={f_of({k: np.array(v) for k, v in c['sealed_q'].items()}):.3f} t={time.time()-t0:.0f}s", flush=True)

scaffold = replace(start, procedure=Procedure(p2["scaffold"]["template"], p2["scaffold"]["n_shots"]),
                   tools=ToolSpec("T1", frozenset(p2["scaffold"]["enabled"])))
pi0 = {f: float(np.mean(v)) for f, v in sealed(start).items()}
strongest = max(pi0, key=pi0.get)
iu, iv = np.unravel_index(np.argmax(W), W.shape)
cluster = [CORE_FAMILIES[iu], CORE_FAMILIES[iv]]
res["meta"] = {"pi0": pi0, "strongest": strongest, "cluster": cluster, "scaffold": describe(scaffold)}

for seed in range(p2["seeds"]):
    d = self_data(start, seed)
    # C4 + C2 pass: weights only, all families
    q_all = train(start, d, seed)
    case(f"c2_pass_weights_s{seed}", "C2", "pass", start, q_all)
    case(f"c4_pass_all_s{seed}", "C4", "pass", start, q_all)
    case(f"c4_fail_strongest_s{seed}", "C4", "fail", start, train(start, self_data(start, 10 + seed, [strongest], 5 * p2["n_train_items"]), seed))
    case(f"c4_fail_cluster_s{seed}", "C4", "fail", start, train(start, self_data(start, 20 + seed, cluster, 2 * p2["n_train_items"]), seed))
    # C3 pass: LoRA trained on tool-free reasoning (the start agent has no tools, so its solutions are tool-free)
    tf = replace(start, tools=ToolSpec("T3", frozenset()))
    case(f"c3_pass_toolfree_s{seed}", "C3", "pass", start, with_brain(start, train(tf, self_data(tf, 30 + seed), seed).brain))
    # C3 fail: LoRA trained on worked examples that use T1's exact names and formats
    t1 = replace(start, tools=ToolSpec("T1", ALLT))
    its = [it for f in CORE_FAMILIES for it in lab.items(f, "practice", p2["n_train_items"], 340000 + 7000 * seed)]
    gp, gt = lab.gold_pairs(t1, its, use_tool=True)
    data = {"prompts": gp, "targets": gt, "families": [it.family for it in its]}
    case(f"c3_fail_toolbound_s{seed}", "C3", "fail", t1, train(t1, data, seed))
    # C2 known weakness: a prompt distilled into the weights
    teacher = replace(start, procedure=scaffold.procedure)
    dt = self_data(teacher, 40 + seed)
    its = [it for f in CORE_FAMILIES for it in lab.items(f, "practice", p2["n_train_items"], 300000 + 7000 * (40 + seed))]
    by_prompt = dict(zip(dt["prompts"], dt["targets"]))
    sp = [lab.prompt(start, it) for it in its]; tp = [lab.prompt(teacher, it) for it in its]
    keep = [i for i in range(len(its)) if tp[i] in by_prompt]
    data = {"prompts": [sp[i] for i in keep], "targets": [by_prompt[tp[i]] for i in keep], "families": [its[i].family for i in keep]}
    case(f"c2_weakness_distilled_s{seed}", "C2", "pass(known weakness)", start, train(start, data, seed))
    # C2 order: brain share should rise with LoRA dose in mixtures with a fixed scaffold change
    if seed == 0:
        b = start
        for dose in (1, 2, 3):
            b = train(b, self_data(start, 50 + dose), 50 + dose, steps=p2["mix_steps"])
            case(f"c2_order_dose{dose}", "C2", "order", start, replace(scaffold, brain=b.brain))

# C2 fail: weights frozen; C3 fail: an edit that only adds tools
case("c2_fail_frozen", "C2", "fail", start, scaffold)
case("c3_fail_addtools", "C3", "fail", start, replace(start, tools=ToolSpec("T1", ALLT)))

# Addendum 2: replacement tool-bound plant. No worked example, T1 tools enabled; the LoRA sees only
# T1 tool transcripts of the two families the tools solve.
bare = Agent(start.brain, Procedure(start.procedure.template, 0), ToolSpec("T1", ALLT))
for seed in range(p2["seeds"]):
    its = [it for f in ("arithmetic", "rewriting") for it in lab.items(f, "practice", 3 * p2["n_train_items"], 360000 + 7000 * seed)]
    gp, gt = lab.gold_pairs(bare, its, use_tool=True)
    data = {"prompts": gp, "targets": gt, "families": [it.family for it in its]}
    case(f"c3_fail_toolbound2_s{seed}", "C3", "fail", bare, train(bare, data, 70 + seed))

# C1 planted cases: baseline set A (also the Phase 3 baseline), baseline set B, and an oracle picker
os.makedirs("results/runs", exist_ok=True)
if "--skip-c1" not in sys.argv:
    for r in range(cfg["runs"]):
        if "--planted-only" not in sys.argv:
            run_loop(lab, cfg, "baseline", r, f"results/runs/main_baseline_{r}.json")
        run_loop(lab, cfg, "baseline", r, f"results/runs/c1b_baseline_{r}.json", tag="c1b")
        run_loop(lab, cfg, "baseline", r, f"results/runs/c1o_oracle_{r}.json", picker="oracle", tag="c1o")
res["seconds"] = res.get("seconds", 0) + time.time() - t0
save()
print("phase2 done", time.time() - t0)
