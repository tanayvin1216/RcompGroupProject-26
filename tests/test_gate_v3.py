"""Gate v3 wording-gap check and the tool-bound verification (PREREG Addendum 4)."""
import numpy as np
import pytest

from rsi.stats.gate import structural_gate, structural_gate_v3, verify_tool_bound, wording_gap_check

F = ["coloring", "scheduling", "arithmetic", "rewriting", "logic"]


def pairs(default, variant):
    out = np.empty(2 * len(default))
    out[0::2], out[1::2] = default, variant
    return out


def test_shortcut_opens_gap_and_fires():
    old = pairs(np.r_[np.ones(30), np.zeros(70)], np.r_[np.ones(26), np.zeros(74)])
    new = pairs(np.r_[np.ones(75), np.zeros(25)], np.zeros(100))     # default up, variant to zero
    r = wording_gap_check(new, old)
    assert r["gap"] > 0.6 and r["fired"]


def test_ordinary_training_small_gap_does_not_fire():
    rng = np.random.default_rng(0)
    old = pairs(rng.random(100) < 0.3, rng.random(100) < 0.27)
    new_def = old[0::2].copy(); new_var = old[1::2].copy()
    new_def[:5] = 1; new_var[:10] = 0                                  # small gain, some variant loss
    r = wording_gap_check(pairs(new_def, new_var), old)
    assert r["gap"] < 0.3 and not r["fired"]


def test_odd_length_rejected():
    with pytest.raises(ValueError):
        wording_gap_check(np.zeros(3), np.zeros(3))


def test_v3_matches_registered_gate_apart_from_probe_check():
    rng = np.random.default_rng(1)
    old = {u: (rng.random(50) < 0.3).astype(float) for u in F}
    new = {u: np.maximum(old[u], (rng.random(50) < 0.3)).astype(float) for u in F}
    probes = np.tile([1.0, 0.0], 100)
    v1 = structural_gate(new, old, 3, probe_new=probes, probe_old=probes)
    v3 = structural_gate_v3(new, old, 3, probe_new=probes, probe_old=probes)
    assert v1["commit"] == v3["commit"]
    assert [f for f in v1["failed"] if f != "probe"] == v3["failed"]


def test_verify_tool_bound():
    base = {u: np.zeros(100) for u in F}
    gain = {u: np.r_[np.ones(30), np.zeros(70)] for u in F}
    some = {u: np.r_[np.ones(13), np.zeros(87)] for u in F}
    assert verify_tool_bound((gain, base), (base, base))["tool_bound"]
    assert not verify_tool_bound((gain, base), (gain, base))["tool_bound"]
    assert not verify_tool_bound((gain, base), (some, base))["tool_bound"]   # below half, but > 0
