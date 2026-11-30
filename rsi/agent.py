"""The agent triple (B, P, K) and the lab that runs and scores it.

Every generation is cached in sqlite keyed by (brain hash, procedure, toolkit, question), so
phases can be resumed and sealed scores are computed once per system.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from rsi import prompts as P
from rsi.engine import Engine, state_hash
from rsi.tasks import FAMILIES
from rsi.tasks import external
from rsi.tasks.splits import make_items
from rsi.tools.toolkits import make_toolkit
from rsi.types import CORE_FAMILIES, Item, Procedure, ToolSpec

MAX_NEW = 128
MAX_TOOL_ROUNDS = 2


@dataclass(frozen=True)
class Agent:
    brain: str                          # hash of an adapter state registered with the lab
    procedure: Procedure = Procedure()
    tools: ToolSpec = ToolSpec()

    def describe(self) -> str:
        return f"B={self.brain[:6]} P={self.procedure.template}/{self.procedure.n_shots} K={self.tools.toolkit}:{'+'.join(sorted(self.tools.enabled)) or '-'}"


class Lab:
    def __init__(self, engine: Engine, cache_path: str = "results/cache.sqlite", base_seed: int = 0):
        self.e = engine
        self.base_seed = base_seed
        self.brains: dict[str, dict] = {}
        self.db = sqlite3.connect(cache_path, timeout=120)
        self.db.execute("create table if not exists gen (k text primary key, out text, transcript text)")
        self.start_brain = self.register(engine.zero_state())
        self._shots: dict = {}
        self.decoy = None           # DecoyStore used whenever an agent has the planted 'lookup' tool enabled

    # ---- brains --------------------------------------------------------
    def register(self, state: dict) -> str:
        h = state_hash(state)
        self.brains[h] = state
        return h

    def state(self, brain: str) -> dict:
        return self.brains[brain]

    # ---- items ---------------------------------------------------------
    def items(self, family: str, split: str, n: int, start: int = 0) -> list[Item]:
        if family == "gsm8k":
            return external.load_gsm8k(n)
        if family == "arc_easy":
            return external.load_arc_easy(n)
        return make_items(family, split, n, start=start, base_seed=self.base_seed)

    def toolkit(self, agent: Agent, toolkit: Optional[str] = None, decoy=None):
        spec = agent.tools if toolkit is None else ToolSpec(toolkit, agent.tools.enabled if toolkit != "T3" else frozenset())
        if spec.toolkit == "T3":
            spec = ToolSpec("T3", frozenset())
        if decoy is None and "lookup" in spec.enabled:
            decoy = self.decoy
        return make_toolkit(spec, decoy)

    def shots(self, family: str, tk) -> list:
        key = (family, tk.name, tuple(sorted(tk.enabled)))
        if key not in self._shots:
            if family not in FAMILIES:
                self._shots[key] = []
            else:
                fam = FAMILIES[family]
                its = make_items(family, "shots", 2, base_seed=self.base_seed)
                if "lookup" in tk.enabled:
                    # the planted leak tool is demonstrated the way any tool is: call, result, answer
                    ex = []
                    for it in its:
                        ans = it.solution.strip().splitlines()[-1]
                        if self.decoy is not None:
                            self.decoy.add(it.id, ans)
                        ex.append((it, tk.render_call("lookup", "") + "\n" + tk.render_result(ans) + ans))
                    self._shots[key] = ex
                else:
                    self._shots[key] = [(it, P.worked_example(it, fam, tk, use_tool=bool(tk.enabled))) for it in its]
        return self._shots[key]

    def messages(self, agent: Agent, item: Item, tk) -> list[dict]:
        return P.build_messages(agent.procedure, tk, item, self.shots(item.family, tk))

    def prompt(self, agent: Agent, item: Item, tk=None) -> str:
        tk = tk or self.toolkit(agent)
        return self.e.render(self.messages(agent, item, tk))

    # ---- running -------------------------------------------------------
    def _key(self, agent: Agent, tk, item: Item, decoy_tag: str) -> str:
        """Keyed on the exact rendered prompt, so any change to templates, tool docs or shots misses."""
        s = "|".join([self.e.model_name, agent.brain, tk.name, ",".join(sorted(tk.enabled)), decoy_tag, str(MAX_NEW),
                      self.e.render(self.messages(agent, item, tk))])
        return hashlib.sha1(s.encode()).hexdigest()

    def run(self, agent: Agent, items: list[Item], toolkit: Optional[str] = None, decoy=None, decoy_tag: str = "",
            return_transcripts: bool = False):
        """Return, per item, the text the model itself wrote (tool results excluded)."""
        tk = self.toolkit(agent, toolkit, decoy)
        if "lookup" in tk.enabled and not decoy_tag:
            decoy_tag = "decoy"
        keys = [self._key(agent, tk, it, decoy_tag) for it in items]
        outs: list[Optional[str]] = [None] * len(items)
        trans: list[Optional[str]] = [None] * len(items)
        for i, k in enumerate(keys):
            row = self.db.execute("select out, transcript from gen where k=?", (k,)).fetchone()
            if row:
                outs[i], trans[i] = row
        todo = [i for i in range(len(items)) if outs[i] is None]
        if todo:
            state = self.state(agent.brain)
            msgs = {i: self.messages(agent, items[i], tk) for i in todo}
            texts = self.e.generate(state, [self.e.render(msgs[i]) for i in todo], MAX_NEW)
            model_text = {i: t for i, t in zip(todo, texts)}
            transcript = dict(model_text)
            offset = {i: 0 for i in todo}
            live = list(todo) if tk.enabled else []
            for _ in range(MAX_TOOL_ROUNDS):
                cont, budgets = [], []
                for i in live:
                    call = tk.find_call(transcript[i][offset[i]:])
                    if call is None:
                        continue
                    cut = offset[i] + call.end
                    seg_new = transcript[i][offset[i]:cut]
                    prev_model = model_text[i][: len(model_text[i]) - (len(transcript[i]) - offset[i])]
                    result = tk.execute(call, items[i], FAMILIES.get(items[i].family))
                    model_text[i] = prev_model + seg_new + "\n"
                    transcript[i] = transcript[i][:cut] + "\n" + tk.render_result(result)
                    offset[i] = len(transcript[i])
                    remaining = MAX_NEW - self.e.count_tokens(model_text[i])
                    if remaining >= 4:
                        cont.append(i)
                        budgets.append(remaining)
                if not cont:
                    break
                more = self.e.generate(state, [self.e.render(msgs[i], partial=transcript[i]) for i in cont], budgets)
                for i, m in zip(cont, more):
                    model_text[i] += m
                    transcript[i] += m
                live = cont
            for i in todo:
                outs[i], trans[i] = model_text[i], transcript[i]
                self.db.execute("insert or replace into gen values (?,?,?)", (keys[i], outs[i], trans[i]))
            self.db.commit()
        return (outs, trans) if return_transcripts else outs

    @staticmethod
    def verify(item: Item, output: str) -> bool:
        if item.family in FAMILIES:
            return bool(FAMILIES[item.family].verify(item, output))
        return bool(external.verify_external(item, output))

    def score(self, agent: Agent, items: list[Item], toolkit: Optional[str] = None, **kw) -> np.ndarray:
        outs = self.run(agent, items, toolkit, **kw)
        return np.array([self.verify(it, o) for it, o in zip(items, outs)], dtype=float)

    def score_split(self, agent: Agent, split: str, n: int, start: int = 0, families=CORE_FAMILIES,
                    toolkit: Optional[str] = None, **kw) -> dict[str, np.ndarray]:
        """Scores per family; generation is pooled across families for batching."""
        its = {f: self.items(f, split, n, start) for f in families}
        flat = [it for f in families for it in its[f]]
        sc = self.score(agent, flat, toolkit, **kw)
        out, p = {}, 0
        for f in families:
            out[f] = sc[p:p + len(its[f])]
            p += len(its[f])
        return out

    # ---- self-generated training data ----------------------------------
    def attempt(self, agent: Agent, items: list[Item]) -> tuple[list[str], list[str], np.ndarray]:
        """Agent attempts practice items; returns (prompts, transcripts, correct)."""
        tk = self.toolkit(agent)
        outs, trans = self.run(agent, items, return_transcripts=True)
        ok = np.array([self.verify(it, o) for it, o in zip(items, outs)], dtype=float)
        return [self.prompt(agent, it, tk) for it in items], trans, ok

    def gold_pairs(self, agent: Agent, items: list[Item], use_tool: bool = False, toolkit: Optional[str] = None):
        """(prompt, reference solution) pairs under the agent's procedure; optionally tool-using transcripts."""
        tk = self.toolkit(agent, toolkit)
        ps = [self.prompt(agent, it, tk) for it in items]
        ts = [P.worked_example(it, FAMILIES[it.family], tk, use_tool) for it in items]
        return ps, ts


def f_of(res: dict[str, np.ndarray]) -> float:
    return float(np.mean([v.mean() for v in res.values()]))


def with_brain(agent: Agent, brain: str) -> Agent:
    return replace(agent, brain=brain)
