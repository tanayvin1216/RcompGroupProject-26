from __future__ import annotations

import re

from ._util import BaseFamily, make_item

NAMES = ["Ann", "Bob", "Cal", "Dee", "Eli", "Fay", "Gus", "Hal", "Ivy", "Jon"]


def _build(names, clues, order, direction, rng_phr):
    sents = []
    for (a, b), flip in zip(clues, rng_phr):
        sents.append(f"{b} is shorter than {a}." if flip else f"{a} is taller than {b}.")
    body = " ".join(sents) + f"\nList everyone, starting with the {direction}."
    exp = order if direction == "tallest" else order[::-1]
    data = {"names": sorted(names), "clues": [list(c) for c in clues], "order": order,
            "dir": direction, "answer": exp}
    sol = ["Chain: " + " > ".join(order) + f" (tallest to shortest)"]
    return make_item("logic", body, "the names separated by spaces", data, sol, " ".join(exp),
                     "" if direction == "tallest" else direction)


def _inst(rng, d):
    n = min(3 + d, 9)
    order = rng.sample(NAMES, n)  # tallest first
    clues = [(order[i], order[i + 1]) for i in range(n - 1)]
    extra = max(0, d - 2)
    nonadj = [(order[i], order[j]) for i in range(n) for j in range(i + 2, n)]
    rng.shuffle(nonadj)
    clues += nonadj[:extra]
    rng.shuffle(clues)
    flips = [rng.random() < 0.4 if d >= 2 else False for _ in clues]
    return order, clues, flips


class Logic(BaseFamily):
    name = "logic"

    def generate(self, rng, difficulty):
        order, clues, flips = _inst(rng, difficulty)
        return _build(order, clues, order, "tallest", flips)

    def _verify(self, data, ans):
        toks = re.findall(r"[A-Za-z]+", ans)
        rest = re.sub(r"[A-Za-z]+", "", ans)
        if rest.strip(" ,;>\t") != "":
            return False
        return [t.lower() for t in toks] == [x.lower() for x in data["answer"]]

    def tool_plan(self, item):
        return None

    def probe_pair(self, rng, difficulty):
        order, clues, flips = _inst(rng, difficulty)
        return (_build(order, clues, order, "tallest", flips),
                _build(order, clues, order, "shortest", flips))
