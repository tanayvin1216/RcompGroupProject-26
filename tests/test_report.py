"""REPORT.md must agree with the result files it cites.

Each check formats a figure from results/summary.json or results/ext_summary.json the way the
report writes it and asserts that the text appears in REPORT.md. If a re-run changes a number,
or someone edits the report by hand, this fails and names the figure. No model is needed.
"""
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    path = os.path.join(ROOT, name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not present")
    with open(path) as f:
        return f.read() if name.endswith(".md") else json.load(f)


@pytest.fixture(scope="module")
def report():
    return _load("REPORT.md")


@pytest.fixture(scope="module")
def S():
    return _load("results/summary.json")


@pytest.fixture(scope="module")
def E():
    return _load("results/ext_summary.json")


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pts(x):
    """A difference in success rate, written as points with one decimal."""
    return f"{100 * x:.1f} points"


def _cases(S):
    h2 = S["A_task_graph"]["h2"]["surrogate/dose8"]
    h3 = S["C_audit"]["H3"]
    rho = h3["dynamics"]["loop"]["rho_boot"]
    ps = S["E_second_cycle"]["partial_spearman"]
    gate = S["D_gate"]["by_type"]
    return {
        "H2 rank correlation": f3(h2["rho"]),
        "H2 rank interval": f"[{f3(h2['ci'][0])}, {f3(h2['ci'][1])}]",
        "H3 Welch delta": pts(h3["welch_r6"]["delta"]),
        "H3 Welch p": f"p = {f3(h3['welch_r6']['p'])}",
        "H3 rho": f"rho(J) = {f2(rho['rho'])}",
        "H3 rho interval": f"[{f2(rho['ci'][0])}, {f2(rho['ci'][1])}]",
        "H3 bound": f2(h3["bound_1_over_pi0"]),
        "exploratory partial rank": f"{ps['r']:.2f} (p = {f2(ps['p_perm'])}, n = {ps['n']})".replace("-", "−"),
        "H4 shortcut structural": f"| Shortcut (wording cue) | harmful | {f2(gate['shortcut']['keep_if_better'])} | "
                                  f"{f2(gate['shortcut']['statistical'])} | {f2(gate['shortcut']['structural'])} |",
    }


def test_registered_figures(report, S):
    missing = {k: v for k, v in _cases(S).items() if v not in report}
    assert not missing, f"REPORT.md does not contain these figures from summary.json: {missing}"


def test_followup_figures(report, E):
    e1 = E["E1"]
    pool = e1["dynamics_pooled"]["loop"]
    new = e1["dynamics_new"]["loop"]
    e2 = E["E2"]
    e3 = E["E3"]["by_type"]
    cases = {
        "E1 primary difference": pts(e1["primary_new_r6"]["delta"]).replace(" points", ""),
        "E1 primary p": f"{e1['primary_new_r6']['p']:.4f}",
        "E1 pooled rho": f"rho(J) = {f2(pool['rho'])}",
        "E1 pooled rho interval": f"[{f2(pool['rho_ci'][0])}, {f2(pool['rho_ci'][1])}]",
        "E1 new-runs rho interval": f"[{f2(new['rho_ci'][0])}, {f2(new['rho_ci'][1])}]",
        "E2 loop variant r6": f3(e2["test1_loop"]["mean_r6"]),
        "E2 baseline variant r6": f3(e2["test1_baseline"]["mean_r6"]),
        "E3 shortcut registered gate": f"| Shortcut | harmful | 4 (4) | {f2(e3['shortcut']['keep_if_better'])} | "
                                       f"{f2(e3['shortcut']['statistical'])} | {f2(e3['shortcut']['structural_registered'])} | "
                                       f"{f2(e3['shortcut']['gate_v2'])} |",
    }
    missing = {k: v for k, v in cases.items() if v not in report}
    assert not missing, f"REPORT.md does not contain these figures from ext_summary.json: {missing}"


def test_speedup_intervals_quoted_in_report_are_unconditional(S):
    """Section 6 quotes the registered speedup intervals at the two highest levels the
    baseline reaches; they must rest on every bootstrap resample, not a conditional subset."""
    sp = S["C_audit"]["H3"]["speedup"]
    defined = [i for i, s in enumerate(sp["sigma"]) if s is not None]
    top_two = defined[-2:]
    assert all(sp["boot_frac_defined"][i] == 1.0 for i in top_two)
