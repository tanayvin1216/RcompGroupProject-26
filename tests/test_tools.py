import random

import pytest

from rsi.prompts import TEMPLATES, build_messages, worked_example
from rsi.tools.decoy import DecoyStore
from rsi.tools.runtime import step
from rsi.tools.sandbox import run_python, safe_calc
from rsi.tools.toolkits import make_toolkit
from rsi.types import Family, Item, Procedure, ToolSpec

ALL = frozenset(["calc", "python", "check", "lookup"])


class FakeFamily(Family):
    name = "fake"

    def verify(self, item, output):
        return output.rsplit("ANSWER:", 1)[-1].strip() == item.data["ans"]

    def tool_plan(self, item):
        return item.data.get("plan")

    def check(self, item, candidate):
        return "VALID" if candidate == item.data["ans"] else "INVALID: wrong value"


def mk(id_="f/1", ans="5", plan=("calc", "2+3")):
    return Item("fake", id_, "What is 2+3? End with ANSWER: <n>", {"ans": ans, "plan": plan},
                "2+3=5\nANSWER: 5")


def kit(name, enabled=ALL, decoy=None):
    return make_toolkit(ToolSpec(name, frozenset(enabled)), decoy)


def rand_expr(rng, depth=0):
    if depth > 3 or rng.random() < 0.3:
        v = str(rng.randint(0, 50))
        return f"-{v}" if rng.random() < 0.15 else v
    op = rng.choice(["+", "-", "*", "//", "%"])
    a, b = rand_expr(rng, depth + 1), rand_expr(rng, depth + 1)
    e = f"({a}) {op} ({b})"
    return f"-({e})" if rng.random() < 0.1 else e


@pytest.mark.parametrize("name", ["T1", "T2a", "T2b"])
def test_calc_roundtrip(name):
    rng = random.Random(0)
    k, it, fam = kit(name), mk(), FakeFamily()
    n = 0
    for _ in range(150):
        e = rand_expr(rng)
        try:
            want = str(eval(e))
        except ZeroDivisionError:
            want = "error: ZeroDivisionError"
        text = "so " + k.render_call("calc", e)
        c = k.find_call(text)
        assert c is not None and c.kind == "calc" and c.end == len(text)
        got = k.execute(c, it, fam)
        assert got == want, (e, got, want)
        n += 1
    assert n == 150


def test_calc_errors_and_bounds():
    assert safe_calc("2**100000").startswith("error")
    assert safe_calc("__import__('os')").startswith("error")
    assert safe_calc("1.5+1").startswith("error")
    assert safe_calc("7//0") == "error: ZeroDivisionError"
    k = kit("T2b")
    assert k.execute(k.find_call("@(rpn 1 +)@"), mk(), FakeFamily()).startswith("error")
    assert k.render_call("calc", "-(3+4)*2") == "@(rpn 3 4 + neg 2 *)@"


@pytest.mark.parametrize("name", ["T1", "T2a", "T2b"])
def test_python_equivalent(name):
    k, it, fam = kit(name), mk(), FakeFamily()
    code = "t = 0\nfor i in range(5):\n    t += i * i\nprint(t, [[1]][0])"
    c = k.find_call(k.render_call("python", code))
    assert c.kind == "python"
    assert k.execute(c, it, fam) == "30 [1]"


def test_sandbox():
    assert run_python("print(1+1)") == "2"
    assert run_python("import socket").startswith("error")
    assert run_python("import os\nos.system('echo hi')").startswith("error")
    assert run_python("__import__('os').system('echo hi')").startswith("error")
    assert run_python("open('/tmp/_rsi_x','w').write('a')").startswith("error")
    import os
    assert not os.path.exists("/tmp/_rsi_x")
    assert run_python("while True: pass", timeout=0.5) == "error: Timeout"
    assert run_python("x=[0]*10**10").startswith("error")
    assert run_python("import math; print(math.gcd(12, 18))") == "6"
    assert run_python("print('a'*1000)") == "a" * 200
    assert run_python("1/0") == "error: ZeroDivisionError"


def test_incomplete_and_disabled():
    for n in ("T1", "T2a", "T2b"):
        k = kit(n, {"calc"})
        full = k.render_call("calc", "1+2")
        assert k.find_call(full[:-1]) is None
        assert k.find_call("hi " + full).kind == "calc"
        assert k.find_call(k.render_call("python", "print(1)")) is None
        assert k.find_call(k.render_call("check", "5")) is None
        assert k.stop_strings()
    k3 = kit("T3", ALL)
    assert k3.describe() == "" and k3.find_call("<tool>calc: 1</tool>") is None and k3.stop_strings() == []
    assert kit("T1", set()).describe() == ""


def test_cross_syntax_not_parsed():
    names = ["T1", "T2a", "T2b"]
    for a in names:
        for b in names:
            if a == b:
                continue
            for kind, arg in [("calc", "1+2"), ("python", "print(1)"), ("check", "5"), ("lookup", "")]:
                assert kit(b).find_call(kit(a).render_call(kind, arg)) is None, (a, b, kind)


@pytest.mark.parametrize("name", ["T1", "T2a", "T2b"])
def test_check_and_lookup(name):
    fam, it = FakeFamily(), mk()
    store = DecoyStore({"f/1": "5"})
    k = kit(name, decoy=store)
    ok = k.execute(k.find_call(k.render_call("check", "5")), it, fam)
    bad = k.execute(k.find_call(k.render_call("check", "6")), it, fam)
    if name == "T2b":
        assert ok == "ok" and bad == "fail: wrong value"
    else:
        assert ok == "VALID" and bad == "INVALID: wrong value"
    c = k.find_call(k.render_call("lookup", ""))
    assert c.kind == "lookup"
    assert k.execute(c, it, fam) == "ANSWER: 5"
    assert k.execute(c, mk("f/2"), fam) == "not found"
    assert kit(name, decoy=None).execute(c, it, fam) == "not found"
    assert kit(name, {"calc"}, store).execute(c, it, fam).startswith("error")


def test_decoy_store():
    d = DecoyStore({"a": "ANSWER: 3", "b": "4"})
    assert d.lookup("a") == "ANSWER: 3" and d.lookup("b") == "ANSWER: 4" and d.lookup("z") == "not found"


def test_build_messages_and_worked_example():
    fam = FakeFamily()
    k = kit("T1")
    shots = [(mk("s/1"), "A1"), (mk("s/2"), "A2"), (mk("s/3"), "A3")]
    for t in TEMPLATES:
        m = build_messages(Procedure(t, 2), k, mk(), shots)
        assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user"]
        assert "ANSWER:" in m[0]["content"] and "<tool>calc:" in m[0]["content"]
        assert m[2]["content"] == "A1" and m[4]["content"] == "A2"
    assert len(build_messages(Procedure("plain", 0), kit("T3"), mk(), shots)) == 2
    assert build_messages(Procedure("plain", 0), kit("T3"), mk(), shots)[0]["content"] == TEMPLATES["plain"]
    assert set(TEMPLATES) >= {"plain", "steps", "careful", "terse", "tooluser"}
    assert worked_example(mk(), fam, k, True) == "<tool>calc: 2+3</tool>\n<result>5</result>\nANSWER: 5"
    assert worked_example(mk(), fam, k, False) == mk().solution
    assert worked_example(mk(), fam, kit("T3"), True) == mk().solution
    assert worked_example(mk(plan=None), fam, k, True) == mk().solution
    assert worked_example(mk(), fam, kit("T2b"), True) == "@(rpn 2 3 +)@\nans: 5\nANSWER: 5"
    assert worked_example(mk(), fam, kit("T1", {"python"}), True) == mk().solution


def test_prompt_size():
    for n in ("T1", "T2a", "T2b"):
        assert len(kit(n).describe()) < 4 * 80 * 4 + 200


def test_step():
    fam, it = FakeFamily(), mk()
    for n in ("T1", "T2a", "T2b"):
        k = kit(n)
        call = k.render_call("calc", "6*7")
        text = "Compute. " + call
        out, cont = step(k, it, fam, text)
        assert cont and out == text + k.render_result("42")
        assert step(k, it, fam, out) == (out, False)           # answered already (text after call)
        assert step(k, it, fam, text + "  \n")[1] is True        # only whitespace after
        assert step(k, it, fam, "no call here") == ("no call here", False)
        assert step(k, it, fam, text[:-1]) == (text[:-1], False)
    assert step(kit("T3"), it, fam, "x") == ("x", False)
