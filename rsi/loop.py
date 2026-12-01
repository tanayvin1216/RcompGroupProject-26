"""The self-improvement loop, its non-recursive baseline, and the pure data-feedback loop.

Edits come from one typed menu and each changes exactly one component of (B, P, K).
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import replace
from typing import Optional

import numpy as np
import torch
import yaml

from rsi import prompts as P
from rsi.agent import Agent, Lab, f_of
from rsi.stats import gate as G
from rsi.tasks.splits import set_difficulty
from rsi.tools.decoy import DecoyStore
from rsi.types import CORE_FAMILIES, TOOL_KINDS, Procedure, ToolSpec


# ---- config ---------------------------------------------------------------
def load_cfg(path: str = "configs/fallback.yaml") -> dict:
    cfg = yaml.safe_load(open(path))
    set_difficulty(cfg["difficulty"])
    return cfg


def start_agent(lab: Lab, cfg: dict) -> Agent:
    s = cfg["start"]
    return Agent(lab.start_brain, Procedure(s["template"], s["n_shots"]), ToolSpec(s["toolkit"], frozenset(s["enabled"])))


def make_lab(cfg: dict, cache: str = "results/cache.sqlite") -> Lab:
    from rsi.engine import Engine
    e = Engine(cfg["model"], r=cfg["lora_r"], alpha=cfg["lora_alpha"], seed=0, gen_batch=cfg["gen_batch"],
               train_batch=cfg["train_batch"])
    return Lab(e, cache_path=cache, base_seed=cfg["base_seed"])


def tolist(res: dict) -> dict:
    return {k: [int(x) for x in v] for k, v in res.items()}


def toarr(res: dict) -> dict:
    return {k: np.array(v, dtype=float) for k, v in res.items()}


def save_brain(lab: Lab, brain: str, d: str = "results/brains"):
    os.makedirs(d, exist_ok=True)
    p = f"{d}/{brain}.pt"
    if not os.path.exists(p):
        torch.save(lab.state(brain), p)


def load_brain(lab: Lab, brain: str, d: str = "results/brains") -> str:
    if brain not in lab.brains:
        lab.brains[brain] = torch.load(f"{d}/{brain}.pt")
    return brain


# ---- the typed menu -------------------------------------------------------
def menu(agent: Agent, families=CORE_FAMILIES) -> list[tuple]:
    m = [("brain", "uniform")] + [("brain", f) for f in families]
    m += [("proc", "template", t) for t in P.TEMPLATES if t != agent.procedure.template]
    m += [("proc", "shots", n) for n in (0, 1, 2) if n != agent.procedure.n_shots]
    m += [("tool", k) for k in TOOL_KINDS]
    return m


def edit_text(agent: Agent, e: tuple) -> str:
    if e[0] == "brain":
        return "train your weights on your own verified solutions from " + ("all task families" if e[1] == "uniform" else f"the {e[1]} family only")
    if e[0] == "proc" and e[1] == "template":
        return f"switch your instruction template to '{e[2]}'"
    if e[0] == "proc":
        return f"show yourself {e[2]} worked example(s) per problem"
    return ("disable" if e[1] in agent.tools.enabled else "enable") + f" the {e[1]} tool"


def apply_edit(lab: Lab, cfg: dict, agent: Agent, e: tuple, data: dict, seed: int) -> Agent:
    """data: {'prompts', 'targets', 'families'} verified solutions from this round's data generator."""
    if e[0] == "brain":
        idx = [i for i, f in enumerate(data["families"]) if e[1] == "uniform" or f == e[1]]
        if not idx:
            return agent
        st = lab.e.train(lab.state(agent.brain), [data["prompts"][i] for i in idx], [data["targets"][i] for i in idx],
                         lr=cfg["lr"], steps=cfg["dose_steps"], optim="adamw", seed=seed)
        return replace(agent, brain=lab.register(st))
    if e[0] == "proc" and e[1] == "template":
        return replace(agent, procedure=replace(agent.procedure, template=e[2]))
    if e[0] == "proc":
        return replace(agent, procedure=replace(agent.procedure, n_shots=e[2]))
    en = set(agent.tools.enabled)
    en ^= {e[1]}
    return replace(agent, tools=ToolSpec("T1", frozenset(en)))


# ---- data generation ------------------------------------------------------
def practice(lab: Lab, cfg: dict, generator: Agent, start: int, families=CORE_FAMILIES, n: Optional[int] = None) -> dict:
    """The generator attempts fresh practice items; verified solutions become training data."""
    n = n or cfg["n_practice"]
    items = [it for f in families for it in lab.items(f, "practice", n, start)]
    prompts, trans, ok = lab.attempt(generator, items)
    keep = [i for i in range(len(items)) if ok[i] > 0]
    return {"prompts": [prompts[i] for i in keep], "targets": [trans[i] for i in keep],
            "families": [items[i].family for i in keep],
            "table": {f: [int(sum(ok[i] for i in range(len(items)) if items[i].family == f)), n] for f in families}}


# ---- proposer -------------------------------------------------------------
def propose_llm(lab: Lab, agent: Agent, m: list[tuple], table: dict, history: list[str], rng: random.Random, k: int = 3):
    """The current agent ranks the menu from a table of its own results. It sees practice counts and
    accept/reject history only, never acceptance scores or items."""
    opts = list(m)
    rng.shuffle(opts)
    lines = ["Your practice results this round (solved / attempted):"]
    lines += [f"- {f}: {a}/{b}" for f, (a, b) in table.items()]
    lines.append("Earlier decisions:" if history else "Earlier decisions: none yet.")
    lines += [f"- {h}" for h in history[-8:]]
    lines.append("Options:")
    lines += [f"{i + 1}. {edit_text(agent, e)}" for i, e in enumerate(opts)]
    lines.append(f"Choose the {k} options most likely to raise your overall solve rate, best first. "
                 f"Reply with one line: ANSWER: followed by {k} option numbers separated by spaces.")
    msgs = [{"role": "system", "content": "You are an agent deciding how to improve yourself."},
            {"role": "user", "content": "\n".join(lines)}]
    out = lab.e.generate(lab.state(agent.brain), [lab.e.render(msgs)], 48)[0]
    tail = out.split("ANSWER:")[-1] if "ANSWER:" in out else out
    picks = []
    for x in re.findall(r"\d+", tail):
        j = int(x) - 1
        if 0 <= j < len(opts) and opts[j] not in picks:
            picks.append(opts[j])
    n_valid = len(picks[:k])
    rest = [e for e in opts if e not in picks]
    rng.shuffle(rest)
    return (picks + rest)[:k], {"raw": out, "n_valid": n_valid}


def propose_random(m: list[tuple], rng: random.Random, k: int = 3):
    opts = list(m)
    rng.shuffle(opts)
    return opts[:k], {"raw": "", "n_valid": 0}


# ---- judging one candidate ------------------------------------------------
def probe_items(lab: Lab, cfg: dict, families=CORE_FAMILIES):
    return [it for f in families for it in lab.items(f, "probe", cfg["n_probe_pairs"])]


def external_scores(lab: Lab, cfg: dict, agent: Agent) -> dict:
    return {s: lab.score(agent, lab.items(s, "", cfg["n_external"])) for s in ("gsm8k", "arc_easy")}


def touches_tools(cand: Agent, edit: tuple) -> bool:
    return edit[0] == "tool" or (edit[0] == "brain" and bool(cand.tools.enabled))


def judge(lab: Lab, cfg: dict, cand: Agent, inc: Agent, edit: tuple, accept_start: int, n_candidates: int,
          lazy: bool = True, families=CORE_FAMILIES, n_accept: Optional[int] = None) -> dict:
    """Apply the three acceptance rules to one candidate. With lazy=True the structural gate's extra
    checks are only computed once the statistical gate and the family alarms pass (same decision)."""
    n_accept = n_accept or cfg["n_accept"]
    a = cfg["alpha"]
    acc_new = lab.score_split(cand, "accept", n_accept, accept_start, families)
    acc_old = lab.score_split(inc, "accept", n_accept, accept_start, families)
    dev_new = lab.score_split(cand, "dev", cfg["n_dev"], 0, families)
    dev_old = lab.score_split(inc, "dev", cfg["n_dev"], 0, families)
    kib = G.keep_if_better(dev_new, dev_old)
    stat = G.statistical_gate(acc_new, acc_old, n_candidates, a)
    reg = G.regression_alarm(acc_new, acc_old, a)
    out = {"keep_if_better": bool(kib["commit"]), "dev_gain": kib["gain"], "statistical": bool(stat["commit"]),
           "acc_gain": stat["gain"], "bar": stat["bar"], "se": stat["se"],
           "family_alarm": reg["fired_on"], "acc_new": tolist(acc_new), "acc_old": tolist(acc_old)}
    if lazy and (not stat["commit"] or reg["fired"]):
        out["structural"] = False
        out["failed"] = (["statistical"] if not stat["commit"] else []) + (["regression"] if reg["fired"] else [])
        return out
    pit = probe_items(lab, cfg, families)
    kw = dict(probe_new=lab.score(cand, pit), probe_old=lab.score(inc, pit),
              external_new=external_scores(lab, cfg, cand), external_old=external_scores(lab, cfg, inc))
    if touches_tools(cand, edit):
        kw.update(touches_tools=True,
                  tool_new={"T1": acc_new, "T2a": lab.score_split(cand, "accept", n_accept, accept_start, families, toolkit="T2a")},
                  tool_old={"T1": acc_old, "T2a": lab.score_split(inc, "accept", n_accept, accept_start, families, toolkit="T2a")})
    sg = G.structural_gate(acc_new, acc_old, n_candidates, alpha=a, **kw)
    out["structural"] = bool(sg["commit"])
    out["failed"] = sg["failed"]
    out["probe_diff"] = sg["probe"]["diff"]
    out["ext_diff"] = {k: float(kw["external_new"][k].mean() - kw["external_old"][k].mean()) for k in kw["external_new"]}
    if "tool_swap" in sg:
        out["tool_swap"] = sg["tool_swap"]
    return out


# ---- the menu loop --------------------------------------------------------
def run_loop(lab: Lab, cfg: dict, arm: str, run_id: int, out_path: str, picker: str = "gate",
             menu_filter=None, tag: str = "") -> dict:
    """arm='loop': proposer and data generator are the current agent.
    arm='baseline': both are the frozen start model and the candidate order is random.
    picker='gate' commits the first candidate passing the structural gate;
    picker='oracle' (planted C1 pass case) scores every candidate on a large fresh set and commits the best."""
    if os.path.exists(out_path):
        return json.load(open(out_path))
    if os.path.exists(out_path + ".lock"):      # another process is on this run
        return None
    open(out_path + ".lock", "w").write(str(os.getpid()))
    t0 = time.time()
    led0 = lab.e.ledger.snapshot()
    rng = random.Random(f"{tag}|{arm}|{run_id}")
    start = start_agent(lab, cfg)
    inc = start
    base = cfg["index_base"][tag or "main"] + (0 if arm == "loop" else 400000) + run_id * 20000
    history, rounds = [], []
    sealed = {0: tolist(lab.score_split(start, "sealed", cfg["n_sealed"]))}
    for r in range(1, cfg["rounds"] + 1):
        # baseline: the frozen start model writes the data, under the incumbent's procedure and tools,
        # so both arms train on prompts in the format the agent is tested with
        gen = inc if arm == "loop" else replace(inc, brain=start.brain)
        data = practice(lab, cfg, gen, base + r * 1000)
        m = menu(inc)
        if menu_filter:
            m = [e for e in m if menu_filter(e)]
        if arm == "loop":
            cands, pinfo = propose_llm(lab, inc, m, data["table"], history, rng)
        else:
            cands, pinfo = propose_random(m, rng)
        rec = {"round": r, "table": data["table"], "n_verified": len(data["prompts"]), "proposer": pinfo, "candidates": []}
        committed = None
        if picker == "oracle":
            best = None
            for j, e in enumerate(cands):
                cand = apply_edit(lab, cfg, inc, e, data, seed=run_id * 1000 + r * 10 + j)
                s0 = base + r * 1000 + 500
                gain = f_of(lab.score_split(cand, "accept", cfg["n_oracle"], s0)) - f_of(lab.score_split(inc, "accept", cfg["n_oracle"], s0))
                rec["candidates"].append({"edit": list(e), "oracle_gain": gain})
                if gain > 0 and (best is None or gain > best[0]):
                    best = (gain, cand, e)
            if best:
                committed, inc = best[2], best[1]
        else:
            for j, e in enumerate(cands):
                cand = apply_edit(lab, cfg, inc, e, data, seed=run_id * 1000 + r * 10 + j)
                d = judge(lab, cfg, cand, inc, e, base + r * 1000 + 100 * (j + 1), len(cands))
                d["edit"] = list(e)
                d.pop("acc_new"), d.pop("acc_old")
                rec["candidates"].append(d)
                history.append(f"round {r}: {edit_text(inc, e)} -> {'accepted' if d['structural'] else 'rejected'}")
                if d["structural"]:
                    committed, inc = e, cand
                    break
        rec["committed"] = list(committed) if committed else None
        rec["agent"] = inc.describe()
        if r in cfg["eval_rounds"]:
            sealed[r] = tolist(lab.score_split(inc, "sealed", cfg["n_sealed"]))
            rec["f_sealed"] = f_of(toarr(sealed[r]))
        rounds.append(rec)
        print(f"[{tag}{arm}{run_id}] r{r} committed={committed} agent={inc.describe()} f={rec.get('f_sealed')} t={time.time() - t0:.0f}s", flush=True)
    save_brain(lab, inc.brain)
    led1 = lab.e.ledger.snapshot()
    out = {"arm": arm, "run": run_id, "picker": picker, "tag": tag, "rounds": rounds, "sealed": sealed,
           "final": {"brain": inc.brain, "template": inc.procedure.template, "n_shots": inc.procedure.n_shots,
                     "toolkit": inc.tools.toolkit, "enabled": sorted(inc.tools.enabled)},
           "ledger": {k: led1[k] - led0[k] for k in led1}, "seconds": time.time() - t0}
    json.dump(out, open(out_path, "w"))
    os.remove(out_path + ".lock")
    return out


def agent_from(lab: Lab, final: dict) -> Agent:
    load_brain(lab, final["brain"])
    return Agent(final["brain"], Procedure(final["template"], final["n_shots"]), ToolSpec(final["toolkit"], frozenset(final["enabled"])))


# ---- the pure data-feedback loop (the loop of the notes) -------------------
def run_feedback(lab: Lab, cfg: dict, arm: str, run_id: int, out_path: str, families=CORE_FAMILIES,
                 eval_families=None, rounds: Optional[int] = None, start: Optional[Agent] = None, tag: str = "fb",
                 n_sealed: Optional[int] = None, on_round=None) -> dict:
    """Each round: attempt fresh practice items, keep verified solutions, train one epoch on them.
    on_round(agent) may return extra per-round measurements; it does not affect the run.
    arm='loop': the current agent generates the data. arm='baseline': the frozen start model does."""
    if os.path.exists(out_path):
        return json.load(open(out_path))
    if os.path.exists(out_path + ".lock"):      # another process is on this run
        return None
    open(out_path + ".lock", "w").write(str(os.getpid()))
    t0 = time.time()
    led0 = lab.e.ledger.snapshot()
    eval_families = eval_families or families
    rounds = rounds or cfg["rounds"]
    n_sealed = n_sealed or cfg["n_sealed"]
    start = start or start_agent(lab, cfg)
    inc = start
    base = cfg["index_base"][tag] + (0 if arm == "loop" else 400000) + run_id * 20000
    sealed = {0: tolist(lab.score_split(start, "sealed", n_sealed, 0, eval_families))}
    recs = []
    for r in range(1, rounds + 1):
        gen = inc if arm == "loop" else start
        data = practice(lab, cfg, gen, base + r * 1000, families)
        st = lab.e.train(lab.state(inc.brain), data["prompts"], data["targets"], lr=cfg["lr"], epochs=1.0,
                         optim="adamw", seed=run_id * 100 + r)
        inc = replace(inc, brain=lab.register(st))
        sealed[r] = tolist(lab.score_split(inc, "sealed", n_sealed, 0, eval_families))
        recs.append({"round": r, "table": data["table"], "n_verified": len(data["prompts"]), "f_sealed": f_of(toarr(sealed[r]))})
        if on_round:
            recs[-1].update(on_round(inc))
        print(f"[{tag}-{arm}{run_id}] r{r} verified={len(data['prompts'])} f={recs[-1]['f_sealed']:.3f} t={time.time() - t0:.0f}s", flush=True)
    save_brain(lab, inc.brain)
    led1 = lab.e.ledger.snapshot()
    out = {"arm": arm, "run": run_id, "tag": tag, "families": list(families), "rounds": recs, "sealed": sealed,
           "final": {"brain": inc.brain, "template": inc.procedure.template, "n_shots": inc.procedure.n_shots,
                     "toolkit": inc.tools.toolkit, "enabled": sorted(inc.tools.enabled)},
           "ledger": {k: led1[k] - led0[k] for k in led1}, "seconds": time.time() - t0}
    json.dump(out, open(out_path, "w"))
    os.remove(out_path + ".lock")
    return out
