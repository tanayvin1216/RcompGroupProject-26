"""Unit tests for rsi.stats on synthetic data with known answers."""
import itertools

import numpy as np
import pytest
from scipy import stats as sps

from rsi.stats.core import f_score, paired_bootstrap, paired_gain_se, selection_bar, f_from_pi
from rsi.stats.criteria import (ALL_COALITIONS, c1, c2, c3, c4, cheeger, criteria_pass_rate,
                                shapley_brain, tool_relevant_families)
from rsi.stats.graph import (W_graph, check_prop2, h2_test, kappa, learning_matrix, spillover,
                             transfer_length)
from rsi.stats.dynamics import (fit_J, fit_rho_scalar, gain_matrix_diagnostics, logit_level,
                                partial_spearman, rho_bootstrap, speedup)
from rsi.stats.gate import keep_if_better, regression_alarm, statistical_gate, structural_gate

FAMS = ["f0", "f1", "f2", "f3", "f4"]


def make_system(U, rates):
    """Comonotone coupling: item i solved iff U[u][i] < rate(u). Shared U => paired data."""
    return {u: (U[u] < rates[u]).astype(float) for u in rates}


def uniforms(rng, n=300, fams=FAMS):
    return {u: rng.random(n) for u in fams}


# ----------------------------------------------------------------------------- core
def test_f_score_and_bar():
    res = {"a": np.array([1, 0, 1, 1.0]), "b": np.array([0, 0, 0, 1.0])}
    assert f_score(res) == pytest.approx((0.75 + 0.25) / 2)
    assert selection_bar(0.02, 3, 0.05) == pytest.approx(0.02 * np.sqrt(2 * np.log(60)))
    assert selection_bar(1.0, 1, 0.05) == pytest.approx(np.sqrt(2 * np.log(20)))


def test_paired_gain_se():
    rng = np.random.default_rng(0)
    new = {u: rng.integers(0, 2, 100).astype(float) for u in FAMS[:2]}
    old = {u: rng.integers(0, 2, 100).astype(float) for u in FAMS[:2]}
    d = [new[u] - old[u] for u in new]
    expect = np.sqrt(sum(x.var(ddof=1) / 100 for x in d)) / 2
    assert paired_gain_se(new, old) == pytest.approx(expect)


def test_paired_bootstrap_matches_se():
    rng = np.random.default_rng(1)
    U = uniforms(rng, 300)
    old = make_system(U, {u: 0.4 for u in FAMS})
    new = {u: np.where(rng.random(300) < 0.3, 1 - old[u], old[u]) for u in FAMS}
    reps = paired_bootstrap(lambda p: f_from_pi(p[0]) - f_from_pi(p[1]), [new, old], 2000, rng)
    assert reps.std() == pytest.approx(paired_gain_se(new, old), rel=0.1)
    assert reps.mean() == pytest.approx(f_score(new) - f_score(old), abs=0.005)


# ----------------------------------------------------------------------------- C1
def test_c1_iut():
    rng = np.random.default_rng(2)
    base = {3: rng.normal(0.40, 0.01, 5), 6: rng.normal(0.42, 0.01, 5)}
    loop = {3: rng.normal(0.45, 0.01, 5), 6: rng.normal(0.50, 0.01, 5)}
    r = c1(loop, base)
    assert r["passed"]
    p3 = sps.ttest_ind(loop[3], base[3], equal_var=False, alternative="greater").pvalue
    assert r["rounds"][3]["p"] == pytest.approx(p3)
    loop_bad = {3: base[3] + 0.0, 6: loop[6]}
    assert not c1(loop_bad, base)["passed"]  # fails at round 3 -> IUT fails


# ----------------------------------------------------------------------------- C2
def test_shapley_efficiency_and_formula():
    rng = np.random.default_rng(3)
    v = {c: rng.random() for c in ALL_COALITIONS}
    phi = shapley_brain(v)
    F = frozenset
    assert phi["B"] + phi["P"] + phi["K"] == pytest.approx(v[F("BPK")] - v[F()])
    phiB = (v[F("B")] - v[F()]) / 3 + (v[F("BP")] - v[F("P")]) / 6 + \
        (v[F("BK")] - v[F("K")]) / 6 + (v[F("BPK")] - v[F("PK")]) / 3
    assert phi["B"] == pytest.approx(phiB)


def _hybrids(rng, share, gain=0.2, base=0.4, n=300):
    U = uniforms(rng, n)
    out = {}
    for c in ALL_COALITIONS:
        val = base + gain * (share * ("B" in c) + (1 - share) / 2 * (("P" in c) + ("K" in c)))
        out[c] = make_system(U, {u: val for u in FAMS})
    return out


def test_c2_pass_fail():
    rng = np.random.default_rng(4)
    r = c2(_hybrids(rng, 1.0), n_boot=500, rng=rng)
    assert r["passed"] and r["brain_share"] == pytest.approx(1.0, abs=0.05)
    r = c2(_hybrids(rng, 0.0), n_boot=500, rng=rng)
    assert not r["passed"] and abs(r["brain_share"]) < 0.05


# ----------------------------------------------------------------------------- C3
def _c3_data(rng, gains):
    U = uniforms(rng)
    res = {}
    for t in ("T1", "T2a", "T2b", "T3"):
        res[("p", t)] = make_system(U, {u: 0.4 for u in FAMS})
        res[("q", t)] = make_system(U, {u: 0.4 + gains[t] for u in FAMS})
    return res


def test_c3_pass_fail_and_reduced():
    rng = np.random.default_rng(5)
    good = _c3_data(rng, {"T1": 0.2, "T2a": 0.2, "T2b": 0.2, "T3": 0.2})
    assert c3(good, ["f0", "f1"], FAMS, n_boot=500, rng=rng)["passed"]
    bad = _c3_data(rng, {"T1": 0.2, "T2a": 0.0, "T2b": 0.0, "T3": 0.0})
    r = c3(bad, ["f0", "f1"], FAMS, n_boot=500, rng=rng)
    assert not r["passed"] and not r["t2a_passed"]
    half = _c3_data(rng, {"T1": 0.2, "T2a": 0.05, "T2b": 0.2, "T3": 0.2})
    assert not c3(half, ["f0", "f1"], FAMS, n_boot=500, rng=rng)["passed"]
    red = c3(good, [], FAMS, n_boot=500, rng=rng)
    assert red["reduced"] and red["passed"]


def test_c3_repaired():
    rng = np.random.default_rng(15)
    # tool ceiling: tiny gain under tools, real gain without tools -> registered fails, repaired passes
    ceil = _c3_data(rng, {"T1": 0.0, "T2a": 0.0, "T2b": 0.0, "T3": 0.2})
    assert not c3(ceil, ["f0", "f1"], FAMS, n_boot=500, rng=rng)["passed"]
    r = c3(ceil, ["f0", "f1"], FAMS, n_boot=500, rng=rng, rule="repaired")
    assert r["passed"] and r["gain_on"] == "T3"
    # tool-bound: gain under T1 only -> significant swap loss, no tool-free gain -> fails
    bound = _c3_data(rng, {"T1": 0.3, "T2a": 0.0, "T2b": 0.0, "T3": 0.0})
    assert not c3(bound, ["f0", "f1"], FAMS, n_boot=500, rng=rng, rule="repaired")["passed"]
    # tool-free gain but lost under T2b -> fails (ii)
    lost = _c3_data(rng, {"T1": 0.3, "T2a": 0.3, "T2b": 0.0, "T3": 0.2})
    r = c3(lost, ["f0", "f1"], FAMS, n_boot=500, rng=rng, rule="repaired")
    assert r["t2a_passed"] and not r["t2b_passed"] and not r["passed"]
    red = c3(ceil, [], FAMS, n_boot=500, rng=rng, rule="repaired")
    assert red["reduced"] and red["passed"]


def test_tool_relevant_families():
    rng = np.random.default_rng(6)
    U = uniforms(rng)
    t1 = make_system(U, {"f0": 0.7, "f1": 0.4, "f2": 0.4, "f3": 0.4, "f4": 0.6})
    t3 = make_system(U, {u: 0.4 for u in FAMS})
    assert tool_relevant_families(t1, t3)["families"] == ["f0", "f4"]


# ----------------------------------------------------------------------------- C4
def test_cheeger_hand_example():
    fams = ["a", "b", "c", "d"]
    W = np.zeros((4, 4))
    for (i, j, w) in [(0, 1, 1.0), (1, 2, 0.5), (2, 3, 1.0)]:
        W[i, j] = W[j, i] = w
    pi = {"a": 0.2, "b": 0.4, "c": 0.6, "d": 0.8}
    # {a}: .2; {b}: .4; {c}: .8; {d}: .6; {a,b}: .2/2=.1; {c,d}: .1; others larger
    r = cheeger(pi, W, fams)
    assert r["h"] == pytest.approx(0.1)
    assert sorted(r["argmin"]) in (["a", "b"], ["c", "d"])


def test_c4_pass_fail():
    rng = np.random.default_rng(7)
    W = np.full((5, 5), 0.1)
    W[np.ix_([0, 1, 2], [0, 1, 2])] = 0.6
    W[np.ix_([3, 4], [3, 4])] = 0.6
    np.fill_diagonal(W, 0)
    base = dict(zip(FAMS, [0.30, 0.35, 0.40, 0.45, 0.50]))
    U = uniforms(rng)
    p = make_system(U, base)
    gen = make_system(U, {u: base[u] + 0.12 for u in FAMS})
    spec = make_system(U, {u: base[u] + (0.4 if u == "f4" else 0.0) for u in FAMS})
    assert c4(p, gen, W, FAMS, n_boot=500, rng=rng)["passed"]
    assert not c4(p, spec, W, FAMS, n_boot=500, rng=rng)["passed"]


def test_criteria_pass_rate_fast():
    import time
    rng = np.random.default_rng(8)
    W = np.ones((5, 5)) - np.eye(5)
    U = uniforms(rng, 150)
    p = make_system(U, {u: 0.4 for u in FAMS})
    q = {u: np.where(rng.random(150) < 0.2, 1.0, p[u]) for u in FAMS}
    t0 = time.time()
    r = criteria_pass_rate(c4, {"res_p": p, "res_q": q, "W": W, "families": FAMS},
                           n_outer=200, n_inner=300, rng=rng)
    assert time.time() - t0 < 8
    assert r["pass_rate"] > 0.8
    r1 = criteria_pass_rate(c1, {"loop_f": {3: rng.normal(1, .1, 5), 6: rng.normal(1, .1, 5)},
                                 "base_f": {3: rng.normal(0, .1, 5), 6: rng.normal(0, .1, 5)}},
                            n_outer=50, rng=rng)
    assert r1["pass_rate"] > 0.9


# ----------------------------------------------------------------------------- graph
def test_graph_basics_and_prop2():
    rng = np.random.default_rng(9)
    G = rng.normal(size=(5, 40))
    M = learning_matrix(G, 0.1, is_gradients=True)
    assert np.allclose(M, 0.1 * G @ G.T)
    k = kappa(M)
    w = spillover(M)
    assert np.allclose(w * w.T, k ** 2)
    chk = check_prop2(M)
    assert chk["triangle_violations"] == 0 and chk["sym_max_abs"] < 1e-12
    assert chk["triangle_triples"] == 60
    Wg = W_graph(k)
    assert np.all(Wg >= 0) and np.all(np.diag(Wg) == 0)


def test_h2():
    rng = np.random.default_rng(10)
    G = rng.normal(size=(5, 40))
    M = G @ G.T
    se = np.full((5, 5), 0.05 * np.abs(M).mean())
    Mm = M + rng.normal(size=M.shape) * se
    r = h2_test(M, Mm, se, n_boot=300, n_perm=1000, rng=rng)
    assert r["n_pairs"] == 20 and r["rho"] > 0.9 and r["rank_passed"]
    assert r["sym_df"] == 10 and r["symmetric_within_noise"]
    asym = Mm.copy()
    asym[0, 1] += 50 * se[0, 1]
    assert not h2_test(M, asym, se, n_boot=100, n_perm=200, rng=rng)["symmetric_within_noise"]


def test_transfer_length_prop5():
    w_row = {"a": 1.0, "b": 0.5, "c": 0.2, "d": 0.05}
    delta = {f: 0.3 * w for f, w in w_row.items()}
    assert transfer_length(delta, w_row, "a") == pytest.approx(1.0)
    delta2 = {f: 0.3 * w ** 0.5 for f, w in w_row.items()}  # spreads further: lambda = 2
    assert transfer_length(delta2, w_row, "a") == pytest.approx(2.0)
    assert np.isnan(transfer_length({"a": 0.3, "b": -0.1}, w_row, "a"))


# ----------------------------------------------------------------------------- dynamics
@pytest.mark.parametrize("rho", [0.6, 1.2])
def test_fit_J_recovery(rho):
    rng = np.random.default_rng(11)
    Q = rng.normal(size=(3, 3))
    J = Q @ np.diag([rho, 0.5 * rho, 0.2]) @ np.linalg.inv(Q)
    runs, rounds = 5, 8
    g = np.zeros((runs, rounds, 3))
    for r in range(runs):
        g[r, 0] = rng.normal(size=3)
        for t in range(rounds - 1):
            g[r, t + 1] = J.T @ g[r, t] + rng.normal(scale=1e-4, size=3)
    fit = fit_J(g)
    assert fit["rho"] == pytest.approx(rho, rel=0.02)
    assert np.allclose(fit["J"], J, atol=0.02)
    bs = rho_bootstrap(g, n_boot=200, rng=rng)
    assert (bs["p_rho_lt_1"] > 0.95) == (rho < 1)
    assert gain_matrix_diagnostics(g)["rank"] == 3
    # scalar fit on gains along an eigen-direction
    v = np.linalg.eig(J.T)
    i = np.argmax(np.abs(v[0]))
    d = np.real(v[1][:, i])
    g1 = np.stack([[d * rho ** t for t in range(6)]])
    assert fit_rho_scalar(g1)["rho"] == pytest.approx(rho)


def test_speedup_linear_and_invariance():
    t = np.arange(0, 201) / 20.0  # fine grid of rounds, 10 time units
    loop = np.stack([2 * t, 2 * t])  # slope 2
    base = np.stack([t, t])          # slope 1
    levels = np.linspace(1, 9, 9)
    r = speedup(loop, base, levels, n_boot=20, rng=np.random.default_rng(0))
    assert np.allclose(r["sigma"], 2.0)
    assert np.allclose(r["ratio"], 2.0)
    # Prop. 12: monotone rescaling phi(c) = exp(c/3) leaves sigma unchanged
    phi = lambda c: np.exp(c / 3)
    r2 = speedup(phi(loop), phi(base), phi(levels), n_boot=20, rng=np.random.default_rng(0))
    assert np.allclose(r2["sigma"], 2.0, rtol=0.02)
    r3 = speedup(loop, base, [5, 15, 25], n_boot=5, rng=np.random.default_rng(0))
    assert r3["unreached_base"] == [15.0, 25.0] and r3["unreached_loop"] == [25.0]


def test_logit_and_partial_spearman():
    assert logit_level(0.5, 100) == pytest.approx(0.0)
    assert np.isfinite(logit_level(0.0, 50)) and np.isfinite(logit_level(1.0, 50))
    rng = np.random.default_rng(12)
    z = rng.normal(size=40)
    x = z + rng.normal(size=40)
    y = z + rng.normal(size=40)  # x, y related only through z
    r = partial_spearman(x, y, z, n_perm=999, rng=rng)
    assert abs(r["r"]) < 0.35
    y2 = x + 0.1 * rng.normal(size=40)
    assert partial_spearman(x, y2, z, n_perm=999, rng=rng)["p_perm"] < 0.01


# ----------------------------------------------------------------------------- gate
def test_gates():
    rng = np.random.default_rng(13)
    U = uniforms(rng, 100)
    old = make_system(U, {u: 0.4 for u in FAMS})
    better = make_system(U, {u: 0.55 for u in FAMS})
    assert keep_if_better(better, old)["commit"]
    assert not keep_if_better(old, old)["commit"]
    assert statistical_gate(better, old, 3)["commit"]
    assert not statistical_gate(old, old, 3)["commit"]
    drop = dict(better)
    drop["f2"] = make_system(U, {"f2": 0.2})["f2"]
    ra = regression_alarm(drop, old)
    assert ra["fired"] and ra["fired_on"] == ["f2"]
    probes = (U["f0"] < 0.6).astype(float)
    sg = structural_gate(better, old, 3, probe_new=probes, probe_old=probes)
    assert sg["commit"] and sg["failed"] == []
    sg = structural_gate(drop, old, 3, probe_new=probes * 0, probe_old=probes)
    assert not sg["commit"] and "regression" in sg["failed"] and "probe" in sg["failed"]
    sg = structural_gate(better, old, 3, probe_new=probes, probe_old=probes, touches_tools=True,
                         tool_new={"T1": better, "T2a": old}, tool_old={"T1": old, "T2a": old})
    assert sg["failed"] == ["tool_swap"]
