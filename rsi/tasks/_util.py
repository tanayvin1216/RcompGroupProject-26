"""Shared helpers for task families."""
from __future__ import annotations

import re

from rsi.types import Family, Item

_ANS = re.compile(r"answer\s*:", re.I)
_EDGE = " \t*`_"


def extract(output) -> str | None:
    """Text after the last 'ANSWER:' (first line only), cleaned of markdown/trailing period."""
    if not isinstance(output, str):
        return None
    ms = list(_ANS.finditer(output))
    if not ms:
        return None
    rest = output[ms[-1].end():]
    line = rest.split("\n", 1)[0].split("\r", 1)[0]
    line = line.strip(_EDGE)
    while True:
        new = line.rstrip(_EDGE).rstrip(".").rstrip(_EDGE)
        if new == line:
            break
        line = new
    return line


def parse_int(text: str) -> int | None:
    """Last integer on the line; None if none or the line has a decimal/exponent/fraction."""
    t = text.replace("\u2212", "-")
    if re.search(r"\d\.\d|\d[eE][+-]?\d|\d\s*/\s*\d", t):
        return None
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    nums = re.findall(r"(?<!\d)-?\d+", t)
    return int(nums[-1]) if nums else None


def make_item(family: str, body: str, fmt: str, data: dict, solution_lines: list[str],
              answer_text: str, variant: str = "") -> Item:
    question = body.rstrip() + "\nFinish with a line starting ANSWER: followed by " + fmt + "."
    solution = "\n".join(solution_lines + ["ANSWER: " + answer_text])
    return Item(family=family, id="", question=question, data=data, solution=solution,
                split="", variant=variant)


class BaseFamily(Family):
    def verify(self, item: Item, output: str) -> bool:
        try:
            a = extract(output)
            if not a:
                return False
            return bool(self._verify(item.data, a))
        except Exception:
            return False

    def _verify(self, data: dict, ans: str) -> bool:
        raise NotImplementedError

    def check(self, item: Item, candidate: str) -> str:
        cand = candidate
        m = _ANS.search(cand)
        if m:
            cand = cand[m.end():]
        return "VALID" if self.verify(item, "ANSWER: " + cand.strip()) else "INVALID: does not match the required answer"


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LOWER = "abcdefghijklmnopqrstuvwxyz"
