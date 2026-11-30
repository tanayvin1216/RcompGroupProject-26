"""Shared types. Every package in rsi/ builds against these and nothing else is shared."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

CORE_FAMILIES = ["coloring", "scheduling", "arithmetic", "rewriting", "logic"]
RESERVE_FAMILY = "binpacking"
ALL_FAMILIES = CORE_FAMILIES + [RESERVE_FAMILY]

# Abstract tool kinds. A toolkit maps each kind to a concrete name and call syntax.
TOOL_KINDS = ["calc", "python", "check"]


@dataclass(frozen=True)
class Item:
    family: str
    id: str                 # unique and deterministic, e.g. "coloring/sealed/17"
    question: str           # full problem statement, including the answer-format line
    data: dict              # JSON-serializable instance; the verifier reads only this
    solution: str           # tool-free reference: at most 3 short lines of reasoning, then "ANSWER: ..."
    split: str = ""
    variant: str = ""       # "" for normal items; probe items name their variant here


class Family:
    """One task family: generator, verifier, reference solver. Subclassed in rsi/tasks/."""

    name: str = ""

    def generate(self, rng: random.Random, difficulty: int) -> Item:
        """Return one item. id and split are filled in by rsi.tasks.splits."""
        raise NotImplementedError

    def verify(self, item: Item, output: str) -> bool:
        """True iff the text after the LAST 'ANSWER:' in output is a correct answer.
        Must never raise and must reject unparseable output."""
        raise NotImplementedError

    def tool_plan(self, item: Item) -> Optional[tuple[str, str]]:
        """(tool kind, argument) of the one tool call a sensible solver would make, or None.
        'calc': arithmetic expression using + - * // % and parentheses.
        'python': a short Python snippet that prints the answer.
        'check': a candidate answer in the family's ANSWER format."""
        return None

    def check(self, item: Item, candidate: str) -> str:
        """Constraint checker used by the 'check' tool: 'VALID' or 'INVALID: <one short reason>'."""
        return "VALID" if self.verify(item, "ANSWER: " + candidate) else "INVALID"

    def probe_pair(self, rng: random.Random, difficulty: int) -> tuple[Item, Item]:
        """Two items whose questions differ in exactly one word and whose correct answers differ.
        The first uses the default wording of generate(); the second sets variant != ''."""
        raise NotImplementedError


@dataclass(frozen=True)
class Call:
    start: int      # char offset where the call begins in the text
    end: int        # char offset just past the call
    kind: str       # one of TOOL_KINDS, or "lookup" for the decoy tool
    arg: str


@dataclass(frozen=True)
class Procedure:
    """The P of the agent triple (B, P, K)."""
    template: str = "plain"     # key into rsi.prompts.TEMPLATES
    n_shots: int = 0            # worked examples shown per prompt


@dataclass(frozen=True)
class ToolSpec:
    """The K of the agent triple: which toolkit and which abstract tools are enabled."""
    toolkit: str = "T3"                         # "T1" | "T2a" | "T2b" | "T3"
    enabled: frozenset = field(default_factory=frozenset)   # subset of TOOL_KINDS (+ "lookup")
