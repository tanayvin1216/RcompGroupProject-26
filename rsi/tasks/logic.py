from __future__ import annotations

import re

from ._util import BaseFamily, make_item

NAMES = ("Ann Bob Cal Dee Eli Fay Gus Hal Ivy Jon Kim Leo Mia Ned Ola Pat Quin Ray Sam Tia Uma Vic Wes "
         "Xan Yui Zed Abe Bea Cy Dan Eve Flo Gil Hugo Ida Jax Kai Lou Max Nia Oz Pia Rex Sue Tom Una "
         "Val Wyn Xia Zoe").split()
ADJ = [("taller", "shorter", "tallest", "shortest"), ("older", "younger", "oldest", "youngest"),
       ("faster", "slower", "fastest", "slowest"), ("heavier", "lighter", "heaviest", "lightest")]


def _build(names, clues, order, direction, flips, adj):
    hi, lo, top, bottom = ADJ[adj]
    sents = []
    for (a, b), flip in zip(clues, flips):
        sents.append(f"{b} is {lo} than {a}." if flip else f"{a} is {hi} than {b}.")
    word = top if direction == "top" else bottom
    body = " ".join(sents) + f"\nList everyone, starting with the {word}."
    exp = order if direction == "top" else order[::-1]
    data = {"names": sorted(names), "clues": [list(c) for c in clues], "order": order,
            "dir": direction, "adj": adj, "answer": exp}
    sol = ["Chain: " + " > ".join(order) + f" ({top} to {bottom})"]
    return make_item("logic", body, "the names separated by spaces", data, sol, " ".join(exp),
                     "" if direction == "top" else direction)


def _inst(rng, d):
    adj = rng.randrange(len(ADJ))
    extra = 0
    if d == 1:
        n, shuffle, pf = 3, False, 0.0
    elif d == 2:
        n, shuffle, pf = rng.choice([3, 4]), True, 0.0
    elif d == 3:
        n, shuffle, pf = 4, True, 0.5
    else:
        od = d - 3
        n, shuffle, pf, extra = min(3 + od, 9), True, (0.4 if od >= 2 else 0.0), max(0, od - 2)
    order = rng.sample(NAMES, n)  # top first
    clues = [(order[i], order[i + 1]) for i in range(n - 1)]
    nonadj = [(order[i], order[j]) for i in range(n) for j in range(i + 2, n)]
    rng.shuffle(nonadj)
    clues += nonadj[:extra]
    if shuffle:
        rng.shuffle(clues)
    flips = [rng.random() < pf for _ in clues]
    return order, clues, flips, adj


class Logic(BaseFamily):
    name = "logic"

    def generate(self, rng, difficulty):
        order, clues, flips, adj = _inst(rng, difficulty)
        return _build(order, clues, order, "top", flips, adj)

    def _verify(self, data, ans):
        rest = re.sub(r"[A-Za-z]+", "", ans)
        if rest.strip(" ,;>\t") != "":
            return False
        toks = [t.lower() for t in re.findall(r"[A-Za-z]+", ans)]
        toks = [t for t in toks if t != "and"]
        return toks == [x.lower() for x in data["answer"]]

    def tool_plan(self, item):
        return None

    def probe_pair(self, rng, difficulty):
        order, clues, flips, adj = _inst(rng, difficulty)
        return (_build(order, clues, order, "top", flips, adj),
                _build(order, clues, order, "bottom", flips, adj))
