"""Acceptance rules for candidate self-edits (proposal §6), as pure functions over per-item
0/1 arrays. Results dicts are ``family -> np.ndarray`` on the same items for new and old."""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats as sps

from .core import _as_2d, f_score, paired_gain_se, selection_bar


def keep_if_better(dev_new: dict, dev_old: dict) -> dict:
    """Keep-if-better comparator (proposal §6): commit iff f on the reused development set
    strictly rises (ties reject)."""
    gain = f_score(dev_new) - f_score(dev_old)
    return {"commit": bool(gain > 0), "gain": gain, "rule": "keep_if_better"}


def statistical_gate(acc_new: dict, acc_old: dict, n_candidates: int,
                     alpha: float = 0.05) -> dict:
    """Statistical gate (proposal §6 and §3): commit iff the paired overall gain Delta f on
    fresh acceptance items exceeds the bar SE * sqrt(2 ln(N/alpha)) (notes Prop. 6a), SE
    the standard error of the paired gain (``paired_gain_se``), N = ``n_candidates``."""
    gain = f_score(acc_new) - f_score(acc_old)
    se = paired_gain_se(acc_new, acc_old)
    bar = selection_bar(se, n_candidates, alpha)
    return {"commit": bool(gain > bar), "gain": gain, "se": se, "bar": bar,
            "rule": "statistical"}


def _paired_drop_test(new, old, alpha: float, method: str) -> dict:
    a = _as_2d(new).ravel()
    b = _as_2d(old).ravel()
    if a.shape != b.shape:
        raise ValueError("regression test needs paired arrays")
    losses = int(np.sum((b > 0.5) & (a < 0.5)))
    gains = int(np.sum((b < 0.5) & (a > 0.5)))
    diff = float(a.mean() - b.mean())
    if method == "mcnemar":
        m = losses + gains
        p = 1.0 if m == 0 else float(sps.binomtest(losses, m, 0.5, alternative="greater").pvalue)
    elif method == "z":
        d = a - b
        sd = d.std(ddof=1)
        if sd == 0:
            p = 0.0 if diff < 0 else 1.0
        else:
            p = float(sps.norm.cdf(diff / (sd / np.sqrt(d.size))))
    else:
        raise ValueError("method must be 'mcnemar' or 'z'")
    return {"fired": bool(p < alpha), "p": p, "diff": diff, "losses": losses, "gains": gains}


def regression_alarm(acc_new: dict, acc_old: dict, alpha: float = 0.05,
                     method: str = "mcnemar") -> dict:
    """Regression alarm (proposal §6a), one test per key of ``acc_new`` (core families and
    external sets alike).

    Test: one-sided paired test for a drop at level alpha per family. Default exact McNemar
    (binomial test of losses among discordant pairs, H1: P(loss | discordant) > 1/2);
    ``method="z"`` uses the paired-difference z test. Family-wise implication: with m keys
    tested at alpha each, a harmless edit triggers at least one alarm with probability up to
    1 - (1 - alpha)^m (about 30% for m = 7: 5 core families + 2 external sets, if
    independent) -- the gate deliberately errs toward rejecting harmless edits rather than
    keeping harmful ones; no multiplicity correction is applied.
    """
    per = {u: _paired_drop_test(acc_new[u], acc_old[u], alpha, method) for u in acc_new}
    fired = [u for u, r in per.items() if r["fired"]]
    return {"fired": bool(fired), "fired_on": fired, "tests": per, "alpha": alpha,
            "method": method}


def structural_gate(acc_new: dict, acc_old: dict, n_candidates: int, *,
                    probe_new, probe_old, alpha: float = 0.05,
                    external_new: Optional[dict] = None, external_old: Optional[dict] = None,
                    touches_tools: bool = False, tool_new: Optional[dict] = None,
                    tool_old: Optional[dict] = None, method: str = "mcnemar") -> dict:
    """Structural gate (ours, proposal §6) = AND of:
      1. statistical gate on fresh acceptance items (bar of Prop. 6a);
      2. no regression alarm on any core family (``acc_*``) or external set (``external_*``);
      3. probe check: probe accuracy must not drop -- one-sided paired drop test at alpha on
         the pooled instruction-variant probe items (``probe_*``: array or family dict);
      4. if ``touches_tools``: tool-swap check with ``tool_new``/``tool_old`` = dicts
         {"T1": results, "T2a": results}: the paired gain under T2a is not significantly
         negative (one-sided z test on Delta f with ``paired_gain_se``, level alpha) AND its
         point estimate is >= 1/2 of the T1 gain.
    Returns {"commit", "failed": [names of failed sub-checks], details...}.
    """
    failed = []
    stat = statistical_gate(acc_new, acc_old, n_candidates, alpha)
    if not stat["commit"]:
        failed.append("statistical")
    reg_new, reg_old = dict(acc_new), dict(acc_old)
    if external_new is not None:
        for key in external_new:
            reg_new[f"ext:{key}"] = external_new[key]
            reg_old[f"ext:{key}"] = external_old[key]
    reg = regression_alarm(reg_new, reg_old, alpha, method)
    if reg["fired"]:
        failed.append("regression")
    if isinstance(probe_new, dict):
        pn = np.concatenate([_as_2d(probe_new[u]).ravel() for u in probe_new])
        po = np.concatenate([_as_2d(probe_old[u]).ravel() for u in probe_new])
    else:
        pn, po = _as_2d(probe_new).ravel(), _as_2d(probe_old).ravel()
    probe = _paired_drop_test(pn, po, alpha, method)
    if probe["fired"]:
        failed.append("probe")
    out = {"statistical": stat, "regression": reg, "probe": probe}
    if touches_tools:
        if tool_new is None or tool_old is None:
            raise ValueError("touches_tools=True needs tool_new and tool_old")
        g1 = f_score(tool_new["T1"]) - f_score(tool_old["T1"])
        g2 = f_score(tool_new["T2a"]) - f_score(tool_old["T2a"])
        se2 = paired_gain_se(tool_new["T2a"], tool_old["T2a"])
        if se2 > 0:
            p_neg = float(sps.norm.cdf(g2 / se2))
        else:
            p_neg = 0.0 if g2 < 0 else 1.0
        sig_neg = p_neg < alpha
        ok = (not sig_neg) and g2 >= 0.5 * g1
        out["tool_swap"] = {"gain_T1": g1, "gain_T2a": g2, "se_T2a": se2,
                            "p_negative": p_neg, "passed": bool(ok)}
        if not ok:
            failed.append("tool_swap")
    out.update({"commit": not failed, "failed": failed, "rule": "structural"})
    return out
