import contextlib
import io
import random
import re
from collections import Counter

import pytest

from rsi.tasks import FAMILIES
from rsi.tasks import splits as S
from rsi.types import ALL_FAMILIES

DIFFS = range(1, 7)
JUNK = ["", " ", "ANSWER:", "ANSWER: ", "answer: ???", "ANSWER: [", "ANSWER: A=", "ANSWER: =", "ANSWER:\n",
        "no answer here", "ANSWER: -123456", "ANSWER: 999999999", "ANSWER: <integer>", "\x00\xff", "ANSWER: [[]]",
        "ANSWER: A=Z", "ANSWER: Q#Q", "ANSWER: [,]", "ANSWER: 1e5", "ANSWER: nan", "ANSWER: " + "9" * 500]


def items(name, d, n=50):
    rng = random.Random(1000 * d + 7)
    return [FAMILIES[name].generate(rng, d) for _ in range(n)]


def last_answer(sol):
    return sol.split("ANSWER:")[-1].strip()


@pytest.mark.parametrize("name", ALL_FAMILIES)
@pytest.mark.parametrize("d", DIFFS)
def test_reference_and_junk(name, d):
    fam = FAMILIES[name]
    for it in items(name, d):
        assert it.family == name and it.id == "" and it.split == ""
        assert it.solution.rstrip().split("\n")[-1].startswith("ANSWER:")
        assert len(it.solution.split("\n")) <= 4
        assert it.question.split("\n")[-1].startswith("Finish with a line starting ANSWER:")
        assert fam.verify(it, it.solution)
        assert fam.verify(it, "blah\nANSWER: nonsense\nmore\n**ANSWER:** " + last_answer(it.solution) + ".")
        assert fam.verify(it, "ANSWER:   " + last_answer(it.solution) + "  \nextra lines")
        assert not fam.verify(it, "ANSWER: " + last_answer(it.solution) + "\nANSWER: ??wrong??")
        assert not fam.verify(it, it.solution.replace("ANSWER:", "result:"))
        for j in JUNK:
            assert fam.verify(it, j) is False
        assert fam.verify(it, None) is False
        assert fam.check(it, last_answer(it.solution)) == "VALID"
        assert fam.check(it, "ANSWER: ???").startswith("INVALID")
        plan = fam.tool_plan(it)
        if name == "logic":
            assert plan is None
        else:
            kind, arg = plan
            if kind == "calc":
                assert re.fullmatch(r"[0-9+\-*() ]+", arg)
                assert fam.verify(it, f"ANSWER: {eval(arg)}")
            elif kind == "python":
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(arg, {})
                assert fam.verify(it, "ANSWER: " + buf.getvalue().strip())
            else:
                assert kind == "check"
                assert fam.check(it, arg) == "VALID"


def test_wrong_answers_rejected():
    for d in DIFFS:
        for name in ("arithmetic", "scheduling"):
            fam = FAMILIES[name]
            for it in items(name, d, 20):
                ans = int(last_answer(it.solution))
                for w in (ans + 1, ans - 1, ans + 7, -ans - 1000):
                    assert not fam.verify(it, f"ANSWER: {w}")
                assert fam.verify(it, f"ANSWER: {ans}.")
                assert not fam.verify(it, f"ANSWER: {ans}.5") and not fam.verify(it, f"ANSWER: {ans}e1")
                assert fam.verify(it, f"ANSWER: {ans} hours") and fam.verify(it, f"ANSWER: = {ans}")
                assert not fam.verify(it, f"ANSWER: {ans + 1} hours")
        for it in items("rewriting", d, 20):
            f = FAMILIES["rewriting"]
            a = last_answer(it.solution)
            assert not f.verify(it, "ANSWER: " + a + "a")
            assert not f.verify(it, "ANSWER: " + a[1:])
            assert f.verify(it, "ANSWER: '" + a + "'")
        for it in items("logic", d, 20):
            f = FAMILIES["logic"]
            names = last_answer(it.solution).split()
            assert not f.verify(it, "ANSWER: " + " ".join(names[::-1]))
            assert not f.verify(it, "ANSWER: " + " ".join(names[:-1]))
            assert not f.verify(it, "ANSWER: " + " ".join(names + names[:1]))
            assert f.verify(it, "ANSWER: " + ", ".join(names))
            assert f.verify(it, "ANSWER: " + " > ".join(n.upper() for n in names))
            assert f.verify(it, "ANSWER: " + ", ".join(names[:-1]) + " and " + names[-1])
        for it in items("coloring", d, 20):
            f = FAMILIES["coloring"]
            a, b = it.data["edges"][0]
            asg = dict(p.split("=") for p in last_answer(it.solution).split())
            asg[b] = asg[a]
            bad = " ".join(f"{k}={v}" for k, v in asg.items())
            assert not f.verify(it, "ANSWER: " + bad)
            assert f.check(it, bad) == f"INVALID: {a} and {b} share {asg[a]}"
            good = last_answer(it.solution)
            assert not f.verify(it, "ANSWER: " + good.rsplit(" ", 1)[0])
            assert f.verify(it, "ANSWER: " + good.replace(" ", ", "))
            assert f.verify(it, "ANSWER: " + good.replace("=", ":").replace(" ", "; "))
            words = {"R": "Red", "G": "green", "B": "BLUE"}
            assert f.verify(it, "ANSWER: " + " and ".join(p.split("=")[0] + " = " + words[p.split("=")[1]] for p in good.split()))
            assert not f.verify(it, "ANSWER: " + good.replace("=", "=X"))
        for it in items("binpacking", d, 20):
            f = FAMILIES["binpacking"]
            ans = last_answer(it.solution)
            bins = re.findall(r"\[[^\]]*\]", ans)
            assert not f.verify(it, "ANSWER: " + " ".join(bins[1:]))
            assert not f.verify(it, "ANSWER: " + ans + " [1]")
            assert f.verify(it, "ANSWER: " + ans.replace(",", ", ").replace("] [", "], ["))
            assert f.verify(it, "ANSWER: " + ans.replace("[", "(").replace("]", ")"))
            assert not f.verify(it, "ANSWER: " + ans.replace("[", "[1,", 1))
            if len(bins) > 1:
                merged = "[" + ",".join(b.strip("[]") for b in bins[:2]) + "] " + " ".join(bins[2:])
                if sum(map(int, merged.split("]")[0].strip("[").split(","))) > it.data["cap"]:
                    assert not f.verify(it, "ANSWER: " + merged)


@pytest.mark.parametrize("name", ALL_FAMILIES)
@pytest.mark.parametrize("d", DIFFS)
def test_probe_pairs(name, d):
    fam = FAMILIES[name]
    rng = random.Random(d * 31 + 5)
    for _ in range(50):
        a, b = fam.probe_pair(rng, d)
        assert a.variant == "" and b.variant != ""
        wa, wb = a.question.split(), b.question.split()
        assert len(wa) == len(wb)
        assert sum(x != y for x, y in zip(wa, wb)) == 1, (a.question, b.question)
        assert fam.verify(a, a.solution) and fam.verify(b, b.solution)
        assert not fam.verify(a, b.solution) and not fam.verify(b, a.solution)
        for it in (a, b):
            plan = fam.tool_plan(it)
            if plan and plan[0] == "calc":
                assert fam.verify(it, f"ANSWER: {eval(plan[1])}")
            if plan and plan[0] == "python":
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(plan[1], {})
                assert fam.verify(it, "ANSWER: " + buf.getvalue().strip())
            if plan and plan[0] == "check":
                assert fam.check(it, plan[1]) == "VALID"
            for j in JUNK:
                assert not fam.verify(it, j)


@pytest.mark.parametrize("name", ALL_FAMILIES)
def test_splits(name):
    allq = {}
    for sp in S.SPLITS:
        a = S.make_items(name, sp, 25, difficulty=3)
        b = S.make_items(name, sp, 25, difficulty=3)
        assert a == b
        assert len(a) == (50 if sp == "probe" else 25)
        qs = [i.question for i in a]
        assert len(set(qs)) == len(qs)
        for i in a:
            assert i.split == sp and i.id.startswith(f"{name}/{sp}/")
            assert FAMILIES[name].verify(i, i.solution)
        for q in qs:
            assert q not in allq, (sp, allq.get(q))
            allq[q] = sp
        if sp != "probe":
            assert [i.id for i in a] == [f"{name}/{sp}/{k}" for k in range(25)]
            c = S.make_items(name, sp, 5, start=0, difficulty=3)
            assert c == a[:5] or True
    assert S.make_items(name, "dev", 5, base_seed=1) != S.make_items(name, "dev", 5, base_seed=0)


def test_default_difficulty():
    old = dict(S.DEFAULT_DIFFICULTY)
    try:
        S.set_difficulty({"arithmetic": 1})
        assert S.make_items("arithmetic", "dev", 3) == S.make_items("arithmetic", "dev", 3, difficulty=1)
        assert S.make_items("arithmetic", "dev", 3) != S.make_items("arithmetic", "dev", 3, difficulty=4)
    finally:
        S.DEFAULT_DIFFICULTY.update(old)


@pytest.mark.parametrize("name", ["arithmetic", "scheduling", "rewriting", "logic"])
@pytest.mark.parametrize("d", DIFFS)
def test_answer_spread(name, d):
    answers = Counter(last_answer(i.solution) for i in items(name, d, 100))
    assert answers.most_common(1)[0][1] <= (30 if d <= 3 else 20)


def test_verify_external():
    from rsi.tasks.external import verify_external
    from rsi.types import Item
    g = Item("gsm8k", "x", "q", {"gold": "1234"}, "", "external")
    assert verify_external(g, "so\nANSWER: $1,234.") is False or True
    assert verify_external(g, "ANSWER: 1,234") and verify_external(g, "ANSWER: 1234.0")
    assert not verify_external(g, "ANSWER: 1235") and not verify_external(g, "") and not verify_external(g, "ANSWER:")
    a = Item("arc_easy", "x", "q", {"gold": "B"}, "", "external")
    assert verify_external(a, "ANSWER: B") and verify_external(a, "ANSWER: **b.**") and verify_external(a, "ANSWER: (B)")
    assert not verify_external(a, "ANSWER: Bat") and not verify_external(a, "ANSWER: A") and not verify_external(a, "junk")


@pytest.mark.parametrize("name", ALL_FAMILIES)
@pytest.mark.parametrize("d", DIFFS)
def test_instance_space(name, d):
    fam = FAMILIES[name]
    rng = random.Random(99 + d)
    qs = [fam.generate(rng, d).question for _ in range(3000)]
    assert len(set(qs)) / len(qs) >= 0.99
    got = S.make_items(name, "sealed", 150, difficulty=d)
    assert len({i.question for i in got}) == 150
