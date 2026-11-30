from __future__ import annotations

import re

from ._util import BaseFamily, make_item

_Q = "'\"`"


def _apply(start, rules):
    s = start
    trail = [s]
    for lhs, rhs, mode in rules:
        s = s.replace(lhs, rhs, 1) if mode == "first" else s.replace(lhs, rhs)
        trail.append(s)
    return s, trail


def _overlaps(s, lhs):
    pos = [i for i in range(len(s) - len(lhs) + 1) if s.startswith(lhs, i)]
    return any(b - a < len(lhs) for a, b in zip(pos, pos[1:]))


def _gen(rng, d):
    alpha = "abc" if d < 5 else "abcd"
    L = 4 + d
    nr = 2 + d // 2
    for _ in range(2000):
        s0 = "".join(rng.choice(alpha) for _ in range(L))
        cur, rules, ok = s0, [], True
        for _r in range(nr):
            ll = rng.choice([1, 2, 2]) if len(cur) >= 2 else 1
            i = rng.randrange(len(cur) - ll + 1)
            lhs = cur[i:i + ll]
            if _overlaps(cur, lhs):
                ok = False
                break
            rhs = "".join(rng.choice(alpha) for _ in range(rng.choice([1, 1, 2])))
            if rhs == lhs:
                ok = False
                break
            rules.append([lhs, rhs, "all"])
            cur = cur.replace(lhs, rhs)
        if ok and 2 <= len(cur) <= 14 and cur != s0:
            return s0, rules
    raise RuntimeError("rewriting: could not generate")


def _make(s0, rules, variant=""):
    final, trail = _apply(s0, rules)
    body = f"Start with '{s0}'. Apply these rules in order, each once:\n"
    body += "\n".join(f"{i}. replace {'first' if m == 'first' else 'every'} '{l}' with '{r}'"
                      for i, (l, r, m) in enumerate(rules, 1))
    py = (f"s='{s0}'\nfor a,b,n in {[(l, r, 1 if m == 'first' else -1) for l, r, m in rules]!r}:\n"
          f" s=s.replace(a,b,n)\nprint(s)")
    data = {"start": s0, "rules": rules, "answer": final, "py": py}
    return make_item("rewriting", body, "the final string", data,
                     ["Apply in order: " + " -> ".join(trail)], final, variant)


class Rewriting(BaseFamily):
    name = "rewriting"

    def generate(self, rng, difficulty):
        s0, rules = _gen(rng, difficulty)
        return _make(s0, rules)

    def _verify(self, data, ans):
        return ans.strip(" \t*`_'\".") == data["answer"]

    def tool_plan(self, item):
        return ("python", item.data["py"])

    def probe_pair(self, rng, difficulty):
        for _ in range(500):
            s0, rules = _gen(rng, difficulty)
            base, _t = _apply(s0, rules)
            cur = s0
            cands = []
            for j, (l, r, m) in enumerate(rules):
                if cur.count(l) >= 2:
                    cands.append(j)
                cur = cur.replace(l, r)
            rng.shuffle(cands)
            for j in cands:
                alt = [list(x) for x in rules]
                alt[j][2] = "first"
                if _apply(s0, alt)[0] != base:
                    return _make(s0, rules), _make(s0, alt, "first")
        raise RuntimeError("rewriting: no probe pair")
