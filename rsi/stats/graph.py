"""Task-graph statistics (notes §2-3: Def. 4, 5, 7; Props. 2, 5; proposal H2)."""
from __future__ import annotations

import itertools
from typing import Optional

import numpy as np
from scipy import stats as sps


def learning_matrix(G_gram: np.ndarray, eta: float, is_gradients: bool = False) -> np.ndarray:
    """Learning matrix M = eta * G G^T (notes Def. 4).

    By default ``G_gram`` is the k x k Gram matrix G G^T of task gradients; pass
    ``is_gradients=True`` to give the k x N gradient matrix G itself.
    """
    G = np.asarray(G_gram, float)
    gram = G @ G.T if is_gradients else G
    if gram.shape[0] != gram.shape[1]:
        raise ValueError("Gram matrix must be square (did you mean is_gradients=True?)")
    return eta * gram


def kappa(M: np.ndarray) -> np.ndarray:
    """Relatedness kappa(u,v) = M(u,v)/sqrt(M(u,u)M(v,v)) (notes Def. 5). Entries whose
    diagonal is not positive are NaN. For a measured (possibly asymmetric) M this is applied
    entrywise; symmetrise first if a symmetric kappa is wanted."""
    M = np.asarray(M, float)
    d = np.diag(M).copy()
    d[d <= 0] = np.nan
    s = np.sqrt(d)
    return M / np.outer(s, s)


def spillover(M: np.ndarray) -> np.ndarray:
    """Spillover w(u,v) = M(u,v)/M(u,u) (notes Def. 5); rows with M(u,u) <= 0 are NaN."""
    M = np.asarray(M, float)
    d = np.diag(M).copy()
    d[d <= 0] = np.nan
    return M / d[:, None]


def W_graph(kap: np.ndarray) -> np.ndarray:
    """Graph weights W(u,v) = max{kappa(u,v), 0} with zero diagonal (proposal §3).
    NaN kappa entries become 0 (no edge)."""
    W = np.maximum(np.nan_to_num(np.asarray(kap, float), nan=0.0), 0.0)
    np.fill_diagonal(W, 0.0)
    return W


def check_prop2(M_measured: np.ndarray, tol: float = 1e-9) -> dict:
    """Data checks of notes Prop. 2 / proposal §3 on a measured M.

    * symmetry: max |M - M^T| and relative gap ||M - M^T||_F / ||M||_F;
    * Prop. 2(a): w(u,v) w(v,u) vs kappa(u,v)^2, kappa from the symmetrised M_s = (M+M^T)/2
      (for an asymmetric M, w w = M(u,v)M(v,u)/(M(u,u)M(v,v)) by construction);
      reports max and mean absolute difference over unordered pairs;
    * Prop. 2(c): phi = arccos|kappa_s|; over all ordered triples of distinct (u,v,x),
      counts violations phi(u,x) > phi(u,v) + phi(v,x) + tol and the largest violation.
    """
    M = np.asarray(M_measured, float)
    k = M.shape[0]
    Ms = (M + M.T) / 2
    asym = M - M.T
    w = spillover(M)
    ks = kappa(Ms)
    diffs = [abs(w[u, v] * w[v, u] - ks[u, v] ** 2) for u, v in itertools.combinations(range(k), 2)]
    phi = np.arccos(np.clip(np.abs(ks), 0, 1))
    n_viol, max_viol, n_tri = 0, 0.0, 0
    for u, v, x in itertools.permutations(range(k), 3):
        n_tri += 1
        gap = phi[u, x] - (phi[u, v] + phi[v, x])
        if gap > tol:
            n_viol += 1
            max_viol = max(max_viol, float(gap))
    normM = np.linalg.norm(M)
    return {"sym_max_abs": float(np.abs(asym).max()),
            "sym_rel_frob": float(np.linalg.norm(asym) / normM) if normM > 0 else float("nan"),
            "ww_vs_kappa2_max": float(np.nanmax(diffs)) if diffs else 0.0,
            "ww_vs_kappa2_mean": float(np.nanmean(diffs)) if diffs else 0.0,
            "triangle_triples": n_tri, "triangle_violations": n_viol,
            "triangle_max_violation": max_viol, "phi": phi}


def _offdiag(M: np.ndarray) -> np.ndarray:
    k = M.shape[0]
    return M[~np.eye(k, dtype=bool)]


def h2_test(M_pred: np.ndarray, M_meas: np.ndarray, M_meas_se: Optional[np.ndarray] = None,
            threshold: float = 0.7, n_boot: int = 2000, n_perm: int = 5000,
            rng: Optional[np.random.Generator] = None) -> dict:
    """Test of H2 (proposal §1): transfer predicted by gradient inner products and symmetric.

    Rank part: Spearman rho between predicted and measured M over the k(k-1) ordered
    off-diagonal pairs (20 for k=5). Pass iff rho >= ``threshold`` (0.7, point estimate, the
    literal reading of "rank correlation at least 0.7"); the CI is reported alongside.
    CI: if ``M_meas_se`` is given, a parametric bootstrap perturbing M_meas by N(0, se^2)
    per entry (measurement noise); otherwise a bootstrap over the ordered pairs.
    p-value: one-sided permutation test of rho > 0.

    Symmetry part (needs ``M_meas_se``): for each of the k(k-1)/2 unordered pairs,
    z = (M(u,v) - M(v,u)) / sqrt(se(u,v)^2 + se(v,u)^2) (independent measurement errors
    assumed). Reports the fraction with |z| < 1.96 and the combined chi-square test
    sum z^2 ~ chi2(k(k-1)/2); "symmetric within noise" iff that p-value >= 0.05.
    """
    rng = np.random.default_rng() if rng is None else rng
    P = np.asarray(M_pred, float)
    Mm = np.asarray(M_meas, float)
    x, y = _offdiag(P), _offdiag(Mm)
    rho = float(sps.spearmanr(x, y).statistic)
    if M_meas_se is not None:
        se = np.asarray(M_meas_se, float)
        sey = _offdiag(se)
        reps = np.array([sps.spearmanr(x, y + rng.normal(0, 1, y.size) * sey).statistic
                         for _ in range(n_boot)])
        ci_method = "parametric (measurement se)"
    else:
        reps = []
        for _ in range(n_boot):
            i = rng.integers(0, x.size, x.size)
            reps.append(sps.spearmanr(x[i], y[i]).statistic)
        reps = np.array(reps)
        ci_method = "bootstrap over pairs"
    ci = np.nanpercentile(reps, [2.5, 97.5])
    rx = sps.rankdata(x)
    rx = rx - rx.mean()
    ry = sps.rankdata(y)
    ry = ry - ry.mean()
    ry_perm = np.stack([rng.permutation(ry) for _ in range(n_perm)])
    perm = (ry_perm @ rx) / np.sqrt((rx @ rx) * (ry @ ry))
    p_perm = float((1 + np.sum(perm >= rho)) / (n_perm + 1))
    out = {"rho": rho, "ci": (float(ci[0]), float(ci[1])), "ci_method": ci_method,
           "p_perm": p_perm, "n_pairs": int(x.size), "threshold": threshold,
           "rank_passed": bool(rho >= threshold)}
    if M_meas_se is not None:
        k = Mm.shape[0]
        zs = []
        for u, v in itertools.combinations(range(k), 2):
            s = np.sqrt(se[u, v] ** 2 + se[v, u] ** 2)
            zs.append((Mm[u, v] - Mm[v, u]) / s if s > 0 else np.nan)
        zs = np.array(zs)
        ok = np.isfinite(zs)
        chi2 = float(np.sum(zs[ok] ** 2))
        p_sym = float(sps.chi2.sf(chi2, ok.sum())) if ok.any() else float("nan")
        out.update({"sym_z": zs, "sym_frac_within": float(np.mean(np.abs(zs[ok]) < 1.96)),
                    "sym_chi2": chi2, "sym_df": int(ok.sum()), "sym_p": p_sym,
                    "symmetric_within_noise": bool(p_sym >= 0.05)})
        out["passed"] = out["rank_passed"] and out["symmetric_within_noise"]
    else:
        out["passed"] = out["rank_passed"]
    return out


def transfer_length(delta: dict, w_row: dict, home: str) -> float:
    """Transfer length lambda (notes Def. 7).

    Requires delta(home) > 0. Over families f != home with delta(f) > 0 and
    0 < w(home,f) < 1: x_f = ln w(home,f), y_f = ln(delta(f)/delta(home)),
    lambda = sum x_f^2 / sum x_f y_f (least-squares fit of delta(f)/delta(h) = w^{1/lambda}).
    Returns NaN if delta(home) <= 0, no family qualifies, or sum x_f y_f <= 0 (gain ratio
    not decreasing with distance: lambda undefined/non-positive, not interpretable).
    Prop. 5: plain practice (delta(f)/delta(h) = w(h,f)) gives lambda = 1.
    """
    dh = delta[home]
    if not dh > 0:
        return float("nan")
    xs, ys = [], []
    for f, d in delta.items():
        if f == home or f not in w_row:
            continue
        w = w_row[f]
        if d > 0 and 0 < w < 1:
            xs.append(np.log(w))
            ys.append(np.log(d / dh))
    if not xs:
        return float("nan")
    x, y = np.array(xs), np.array(ys)
    sxy = float(np.sum(x * y))
    if sxy <= 0:
        return float("nan")
    return float(np.sum(x * x) / sxy)
