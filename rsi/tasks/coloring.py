from __future__ import annotations

import re

from ._util import BaseFamily, LETTERS, extract, make_item

COLORS = "RGB"
WORDS = {"RED": "R", "GREEN": "G", "BLUE": "B"}


def _labels(rng, n):
    if rng.random() < 0.1:
        return sorted(rng.sample(LETTERS, n))
    return sorted((str(x) for x in rng.sample(range(1, 200), n)), key=int)


def _instance(rng, d):
    if d <= 3:
        n, e = {1: (3, rng.choice([1, 2])), 2: (4, rng.choice([2, 3])), 3: (5, rng.choice([3, 4]))}[d]
        nodes = _labels(rng, n)
        pairs = [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:]]
        return nodes, sorted(rng.sample(pairs, e))
    d -= 3
    n = 4 + d
    nodes = _labels(rng, n)
    while True:
        col = {x: rng.choice(COLORS) for x in nodes}
        if len(set(col.values())) == 3:
            break
    cross = [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:] if col[a] != col[b]]
    m = min(len(cross), round(n * (1.0 + 0.12 * d)))
    edges = sorted(rng.sample(cross, m))
    return nodes, edges


def _solve(nodes, edges):
    adj = {x: set() for x in nodes}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    asg = {}

    def go(i):
        if i == len(nodes):
            return True
        x = nodes[i]
        for c in COLORS:
            if all(asg.get(y) != c for y in adj[x]):
                asg[x] = c
                if go(i + 1):
                    return True
                del asg[x]
        return False

    assert go(0)
    return asg


def _parse(text):
    pat = r"([A-Za-z0-9]+)\s*[=:]\s*([A-Za-z]+)"
    pairs = re.findall(pat, text)
    rest = re.sub(pat, "", text)
    rest = re.sub(r"\band\b", "", rest, flags=re.I)
    if rest.strip(" ,;&\t") != "":
        return None, "unparseable text"
    asg = {}
    for n, c in pairs:
        n, c = n.upper(), c.upper()
        c = WORDS.get(c, c)
        if c not in COLORS:
            return None, f"unknown color {c}"
        if n in asg and asg[n] != c:
            return None, f"{n} colored twice"
        asg[n] = c
    return asg, ""


def _degrees(nodes, edges):
    deg = {x: 0 for x in nodes}
    for a, b in edges:
        deg[a] += 1
        deg[b] += 1
    return deg


class Coloring(BaseFamily):
    name = "coloring"

    def generate(self, rng, difficulty):
        nodes, edges = _instance(rng, difficulty)
        asg = _solve(nodes, edges)
        ans = " ".join(f"{x}={asg[x]}" for x in nodes)
        body = (f"Color nodes {' '.join(nodes)} with R, G, B so that no two connected nodes share a color.\n"
                f"Edges: {' '.join(a + '-' + b for a, b in edges)}")
        data = {"kind": "color", "nodes": nodes, "edges": [list(e) for e in edges]}
        return make_item(self.name, body, "all nodes as node=color, e.g. A=R B=G", data,
                         ["Assign nodes in order, giving each the first color not used by an earlier neighbor, backtracking if stuck."],
                         ans)

    def _problem(self, data, ans):
        """Returns None if valid else a reason string."""
        if data["kind"] == "degree":
            return None if ans.strip().upper() == data["answer"] else "wrong node"
        asg, err = _parse(ans)
        if asg is None:
            return err
        for x in data["nodes"]:
            if x not in asg:
                return f"missing node {x}"
        for x in asg:
            if x not in data["nodes"]:
                return f"unknown node {x}"
        for a, b in data["edges"]:
            if asg[a] == asg[b]:
                return f"{a} and {b} share {asg[a]}"
        return None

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
        if item.data["kind"] != "color":
            return None
        return ("check", item.solution.split("ANSWER:")[-1].strip())

    def probe_pair(self, rng, difficulty):
        for _ in range(500):
            nodes, edges = _instance(rng, difficulty)
            deg = _degrees(nodes, edges)
            most = min(nodes, key=lambda x: (-deg[x], x))
            few = min(nodes, key=lambda x: (deg[x], x))
            if most != few:
                break
        out = []
        for word, ans in (("most", most), ("fewest", few)):
            body = (f"Graph on nodes {' '.join(nodes)} with edges: {' '.join(a + '-' + b for a, b in edges)}\n"
                    f"Which node has the {word} neighbors? If tied, give the alphabetically first.")
            data = {"kind": "degree", "nodes": nodes, "edges": [list(e) for e in edges],
                    "answer": ans, "word": word}
            out.append(make_item(self.name, body, "a single node letter", data,
                                 ["Count the edges touching each node."], ans, "" if word == "most" else word))
        return out[0], out[1]
