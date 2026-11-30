from __future__ import annotations

import random

from ._util import BaseFamily, LETTERS, make_item, parse_int

_PREC = {"+": 1, "-": 1, "*": 2}


def _tree(rng, n, lo, hi, pmul):
    if n == 1:
        return ("leaf", rng.randint(lo, hi))
    k = rng.randint(1, n - 1)
    op = "*" if rng.random() < pmul else rng.choice("+-")
    return (op, _tree(rng, k, lo, hi, pmul), _tree(rng, n - k, lo, hi, pmul))


def _val(t, lim):
    if t[0] == "leaf":
        return t[1]
    a, b = _val(t[1], lim), _val(t[2], lim)
    v = a + b if t[0] == "+" else a - b if t[0] == "-" else a * b
    if abs(v) > lim:
        raise OverflowError
    return v


def _prec(t):
    return 3 if t[0] == "leaf" else _PREC[t[0]]


def _render(t):
    if t[0] == "leaf":
        return str(t[1])
    op, l, r = t
    p = _PREC[op]
    ls, rs = _render(l), _render(r)
    if _prec(l) < p:
        ls = f"({ls})"
    if _prec(r) < p or (_prec(r) == p and op == "-"):
        rs = f"({rs})"
    return f"{ls}{op}{rs}"


PREFIXES = ["Compute:", "Evaluate:", "Calculate:", "Solve:", "What is", "Work out:", "Simplify:",
            "Find the value of", "Determine:", "Give the result of", "Figure out:", "Resolve:"]


def _params(d):
    if d == 1:
        return 3, 1, 30, 0.12
    if d == 2:
        return 3, 1, 20, 0.3
    if d == 3:
        return 4, 1, 9, 0.25
    od = d - 3
    if od == 1:
        return 3, 1, 15, 0.33
    return od + 2, *((1, 9) if od <= 2 else (2, 12)), 0.3 + 0.03 * od


def _draw(rng, nleaves, lo, hi, pmul, lim):
    for _ in range(1000):
        t = _tree(rng, nleaves, lo, hi, pmul)
        try:
            v = _val(t, lim)
        except OverflowError:
            continue
        if t[0] != "leaf" and v != 0:
            return t, v
    raise RuntimeError("arithmetic: could not draw expression")


class Arithmetic(BaseFamily):
    name = "arithmetic"

    def generate(self, rng, difficulty):
        n, lo, hi, pm = _params(difficulty)
        t, v = _draw(rng, n, lo, hi, pm, 2000)
        e = _render(t)
        data = {"kind": "expr", "expr": e, "answer": v}
        return make_item(self.name, f"{rng.choice(PREFIXES)} {e}", "the integer result", data,
                         [f"Do multiplication first, then add/subtract left to right: {e} = {v}"], str(v))

    def _verify(self, data, ans):
        return parse_int(ans) == data["answer"]

    def tool_plan(self, item):
        return ("calc", item.data["expr"])

    def probe_pair(self, rng, difficulty):
        n, lo, hi, pm = _params(difficulty)
        n1 = max(2, n // 2)
        n2 = max(2, n - n1)
        for _ in range(500):
            t1, a = _draw(rng, n1, lo, hi, pm, 200)
            t2, b = _draw(rng, n2, lo, hi, pm, 200)
            if a + b != a * b and abs(a) > 1 and abs(b) > 1:
                break
        e1, e2 = _render(t1), _render(t2)
        out = []
        for word, op, ans in (("sum", "+", a + b), ("product", "*", a * b)):
            expr = f"({e1}){op}({e2})"
            data = {"kind": "expr", "expr": expr, "answer": ans}
            body = f"Let a = {e1} and b = {e2}. What is the {word} of a and b?"
            out.append(make_item(self.name, body, "the integer result", data,
                                 [f"a = {a}, b = {b}"], str(ans), "" if word == "sum" else word))
        return out[0], out[1]
