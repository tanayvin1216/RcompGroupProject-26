from __future__ import annotations

from rsi.types import Family

from .arithmetic import Arithmetic
from .binpacking import BinPacking
from .coloring import Coloring
from .logic import Logic
from .rewriting import Rewriting
from .scheduling import Scheduling

FAMILIES: dict[str, Family] = {f.name: f for f in (
    Coloring(), Scheduling(), Arithmetic(), Rewriting(), Logic(), BinPacking())}


def get(name: str) -> Family:
    return FAMILIES[name]
