from __future__ import annotations

import re

from ._util import BaseFamily, extract, make_item, parse_int


VERBS = ["Pack", "Fit", "Place", "Put"]


def _instance(rng, d):
    if d <= 3:
        k, n = {1: (2, rng.choice([3, 4])), 2: (2, rng.choice([4, 5])),
                3: (rng.choice([2, 3]), rng.choice([5, 6]))}[d]
        cap = rng.randint(10, 60)
        lo, hi = {1: (0.55, 0.75), 2: (0.65, 0.85), 3: (0.75, 0.95)}[d]
        counts = [1] * k
        for _ in range(n - k):
            counts[rng.randrange(k)] += 1
        items = []
        for m in counts:
            fill = max(m, int(cap * rng.uniform(lo, hi)))
            cuts = sorted(rng.sample(range(1, fill), m - 1))
            items += [y - x for x, y in zip([0] + cuts, cuts + [fill])]
        rng.shuffle(items)
        return cap, k, items
    d -= 3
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
    pat = r"[\[(]([^\[\]()]*)[\])]"
    inner = re.findall(pat, ans)
    rest = re.sub(r"\band\b", "", re.sub(pat, "", ans), flags=re.I)
    if not inner or rest.strip(" ,;\t") != "":
        return "unparseable"
    bins = []
    for s in inner:
        if not re.fullmatch(r"\s*\d+(\s*[,\s]\s*\d+)*\s*", s):
            return "bad bin contents"
        bins.append([int(x) for x in re.findall(r"\d+", s)])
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
        body = (f"{rng.choice(VERBS)} items of sizes {' '.join(map(str, items))} into at most {k} bins of capacity {cap}. "
                f"Every item goes in exactly one bin.")
        data = {"kind": "pack", "cap": cap, "k": k, "items": items}
        return make_item(self.name, body, "the bins as bracketed lists, e.g. [4,3] [5,2] [6]", data,
                         [f"Total size {sum(items)}, capacity {cap}x{k}. Place big items first and fill gaps with small ones."],
                         _fmt(bins))

    def _problem(self, data, ans):
        if data["kind"] == "sumpair":
            return None if parse_int(ans) == data["answer"] else "wrong"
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
