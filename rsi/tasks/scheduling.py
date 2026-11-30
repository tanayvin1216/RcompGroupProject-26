from __future__ import annotations

from ._util import BaseFamily, LETTERS, make_item, parse_int


def _solve(durs, edges, order):
    """durs: name->int; order: topological list. Returns (answer, critical path names)."""
    preds = {n: [] for n in order}
    for a, b in edges:
        preds[b].append(a)
    fin, back = {}, {}
    for n in order:
        best = 0
        bp = None
        for p in preds[n]:
            if fin[p] > best:
                best, bp = fin[p], p
        fin[n] = best + durs[n]
        back[n] = bp
    end = max(order, key=lambda n: (fin[n], n))
    path = []
    cur = end
    while cur is not None:
        path.append(cur)
        cur = back[cur]
    return fin[end], path[::-1]


def _instance(rng, d):
    if d <= 3:
        n, e, md = {1: (3, 1, 5), 2: (rng.choice([3, 4]), 2, 5), 3: (4, rng.choice([2, 3]), 7)}[d]
        names = rng.sample(LETTERS, n)
        durs = {x: rng.randint(1, md) for x in names}
        pairs = [(names[i], names[j]) for i in range(n) for j in range(i + 1, n)]
        return names, durs, sorted(rng.sample(pairs, e))
    n = min(3 + (d - 3), 9)
    names = rng.sample(LETTERS, n)  # topological order = this order
    durs = {x: rng.randint(1, 9) for x in names}
    edges = []
    for i in range(1, n):
        r = rng.random()
        k = 1 if r < 0.65 else (2 if r < 0.85 and i >= 2 else 0)
        for p in rng.sample(names[:i], min(k, i)):
            edges.append((p, names[i]))
    if not edges:
        edges.append((names[0], names[1]))
    edges.sort()
    return names, durs, edges


def _make(durs, edges, order, machines):
    total = sum(durs.values())
    ans, path = _solve(durs, edges, order)
    if machines == "one":
        ans = total
        expr = "+".join(str(durs[x]) for x in sorted(durs))
        sol = [f"One machine: total = {expr} = {ans}"]
    else:
        expr = "+".join(str(durs[x]) for x in path)
        sol = [f"Longest chain: {'>'.join(path)} = {expr} = {ans}"]
    tasks = " ".join(f"{x}={durs[x]}" for x in sorted(durs))
    rules = ", ".join(f"{a}>{b}" for a, b in edges)
    body = (f"Tasks (hours): {tasks}\n"
            f"X>Y means X must finish before Y starts: {rules}\n"
            f"Machines: {machines}. Each task starts as soon as allowed.\n"
            f"What is the earliest time all tasks are finished?")
    data = {"durs": durs, "edges": [list(e) for e in edges], "machines": machines,
            "answer": ans, "expr": expr}
    return make_item("scheduling", body, "the integer", data, sol, str(ans),
                     "" if machines == "unlimited" else machines)


class Scheduling(BaseFamily):
    name = "scheduling"

    def generate(self, rng, difficulty):
        names, durs, edges = _instance(rng, difficulty)
        return _make(durs, edges, names, "unlimited")

    def _verify(self, data, ans):
        return parse_int(ans) == data["answer"]

    def tool_plan(self, item):
        return ("calc", item.data["expr"])

    def probe_pair(self, rng, difficulty):
        for _ in range(500):
            names, durs, edges = _instance(rng, difficulty)
            a, _p = _solve(durs, edges, names)
            if a != sum(durs.values()):
                break
        return _make(durs, edges, names, "unlimited"), _make(durs, edges, names, "one")
