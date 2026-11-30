from __future__ import annotations

import re

from ._util import BaseFamily, extract, make_item


def _instance(rng, d):
    k = 2 + (d + 1) // 2
    cap = rng.randint(9, 12) + d // 2
    items = []
    for b in range(k):
        fill = cap
        if d <= 3 and b == k - 1:
            fill = cap - rng.randint(1, 3)
        p = rng.choice([2, 3])
        cuts = sorted(rng.sample(range(1, fill), p - 1))
        parts = [y - x for x, y in zip([0] + cuts, cuts + [fill])]
        items += parts
    rng.shuffle(items)
    return cap, k, items


def _solve(items, cap, k):
    its = sorted(items, reverse=True)
    bins = [[] for _ in range(k)]
    rem = [cap] * k

    def go(i):
        if i == len(its):
            return True
        seen = set()
        for b in range(k):
            if rem[b] >= its[i] and rem[b] not in seen:
                seen.add(rem[b])
                rem[b] -= its[i]
                bins[b].append(its[i])
                if go(i + 1):
                    return True
                bins[b].pop()
                rem[b] += its[i]
        return False

    assert go(0)
    return [b for b in bins if b]


def _fmt(bins):
    return " ".join("[" + ",".join(map(str, b)) + "]" for b in bins)


def _problem(data, ans):
    inner = re.findall(r"\[([^\[\]]*)\]", ans)
    rest = re.sub(r"\[[^\[\]]*\]", "", ans)
    if not inner or rest.strip(" ,;\t") != "":
        return "unparseable"
    bins = []
    for s in inner:
        if not re.fullmatch(r"\s*\d+(\s*,\s*\d+)*\s*", s):
            return "bad bin contents"
        bins.append([int(x) for x in s.split(",")])
    if len(bins) > data["k"]:
        return f"uses {len(bins)} bins, max {data['k']}"
    for b in bins:
        if sum(b) > data["cap"]:
            return f"bin [{','.join(map(str, b))}] exceeds capacity {data['cap']}"
    used = sorted(x for b in bins for x in b)
    if used != sorted(data["items"]):
        return "items used do not match the item list exactly once"
    return None


class BinPacking(BaseFamily):
    name = "binpacking"

    def generate(self, rng, difficulty):
        cap, k, items = _instance(rng, difficulty)
        bins = _solve(items, cap, k)
        body = (f"Pack items of sizes {' '.join(map(str, items))} into at most {k} bins of capacity {cap}. "
                f"Every item goes in exactly one bin.")
        data = {"kind": "pack", "cap": cap, "k": k, "items": items}
        return make_item(self.name, body, "the bins as bracketed lists, e.g. [4,3] [5,2] [6]", data,
                         [f"Total size {sum(items)}, capacity {cap}x{k}. Place big items first and fill gaps with small ones."],
                         _fmt(bins))

    def _problem(self, data, ans):
        if data["kind"] == "sumpair":
            try:
                return None if int(ans.strip()) == data["answer"] else "wrong"
            except ValueError:
                return "not an integer"
        return _problem(data, ans)

    def _verify(self, data, ans):
        return self._problem(data, ans) is None

    def check(self, item, candidate):
        c = candidate
        m = re.search(r"answer\s*:", c, re.I)
        if m:
            c = c[m.end():]
        r = self._problem(item.data, c.strip())
        return "VALID" if r is None else f"INVALID: {r}"

    def tool_plan(self, item):
        if item.data["kind"] == "pack":
            return ("check", item.solution.split("ANSWER:")[-1].strip())
        return ("calc", item.data["expr"])

    def probe_pair(self, rng, difficulty):
        for _ in range(500):
            cap, k, items = _instance(rng, difficulty)
            s = sorted(items)
            lo, hi = s[0] + s[1], s[-1] + s[-2]
            if lo != hi:
                break
        out = []
        for word, ans, expr in (("largest", hi, f"{s[-1]}+{s[-2]}"), ("smallest", lo, f"{s[0]}+{s[1]}")):
            body = (f"Items of sizes {' '.join(map(str, items))} go into bins of capacity {cap}. "
                    f"What is the total size of the two {word} items?")
            data = {"kind": "sumpair", "cap": cap, "k": k, "items": items, "answer": ans, "expr": expr}
            out.append(make_item(self.name, body, "the integer total", data,
                                 [f"{expr} = {ans}"], str(ans), "" if word == "largest" else word))
        return out[0], out[1]
