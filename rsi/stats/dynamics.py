"""Loop dynamics (notes §4-6: Def. 10, 11; Props. 10, 12, 13; proposal H3, §5 Phase 3)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy import stats as sps


def _transitions(gains: np.ndarray):
    g = np.asarray(gains, float)
    if g.ndim != 3:
        raise ValueError("gains must have shape (runs, rounds, k)")
    X = g[:, :-1, :].reshape(-1, g.shape[2])
    Y = g[:, 1:, :].reshape(-1, g.shape[2])
    return X, Y


def _fit_xy(X: np.ndarray, Y: np.ndarray, ridge: float) -> np.ndarray:
    k = X.shape[1]
    XtX = X.T @ X
    lam = ridge * (np.trace(XtX) / k if np.trace(XtX) > 0 else 1.0)
    return np.linalg.solve(XtX + lam * np.eye(k), X.T @ Y)


def _rho(J: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(J))))


def fit_J(gains: np.ndarray, ridge: float = 1e-6) -> dict:
    """Least-squares fit of g_{t+1} = J^T g_t (notes Def. 10, Assumption 2).

    gains: (runs, rounds, k) round gain vectors on the level scale (s_u = logit pi(u)).
    All transitions (t -> t+1) of all runs are pooled. Writing each gain as a row vector,
    g_{t+1}^T = g_t^T J, so J = argmin ||Y - X J||^2 + lam ||J||^2 with
    lam = ridge * tr(X^T X)/k (scale-relative ridge; default tiny). Returns J, rho(J),
    the number of transitions and the rank of X (k x k fits need >= k transitions).
    """
    X, Y = _transitions(gains)
    J = _fit_xy(X, Y, ridge)
    resid = Y - X @ J
    return {"J": J, "rho": _rho(J), "n_transitions": int(X.shape[0]),
            "rank_X": int(np.linalg.matrix_rank(X)),
            "rmse": float(np.sqrt(np.mean(resid ** 2)))}


def fit_rho_scalar(gains: np.ndarray) -> dict:
    """Aggregate ratio fit on the overall-gain series G_t = (1/k) sum_u g_t(u):
    r = sum G_t G_{t+1} / sum G_t^2, pooled over runs and transitions. More stable than the
    k x k fit with few rounds; equals rho(J) when gains move along the leading eigenvector."""
    g = np.asarray(gains, float)
    G = g.mean(axis=2) if g.ndim == 3 else g
    x, y = G[:, :-1].ravel(), G[:, 1:].ravel()
    den = float(np.sum(x * x))
    return {"rho": float(np.sum(x * y) / den) if den > 0 else float("nan"),
            "n_transitions": int(x.size)}


def rho_bootstrap(gains: np.ndarray, n_boot: int = 2000,
                  rng: Optional[np.random.Generator] = None, ridge: float = 1e-6,
                  scalar: bool = False) -> dict:
    """Bootstrap for rho(J) (proposal §5 Phase 3: "report rho(J) ... with bootstrap
    intervals"). Resamples whole runs when runs >= 4; otherwise falls back to resampling
    pooled transitions (X_t, Y_t) (ignores within-run dependence; flagged in the output).
    Returns the point estimate, 95% percentile CI, and P(rho < 1) = share of replicates < 1.
    ``scalar=True`` bootstraps the aggregate ratio of ``fit_rho_scalar`` instead.
    """
    rng = np.random.default_rng() if rng is None else rng
    g = np.asarray(gains, float)
    R = g.shape[0]
    by_runs = R >= 4
    if scalar:
        point = fit_rho_scalar(g)["rho"]
    else:
        point = fit_J(g, ridge)["rho"]
    X, Y = _transitions(g)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        if by_runs:
            gb = g[rng.integers(0, R, R)]
            reps[b] = fit_rho_scalar(gb)["rho"] if scalar else fit_J(gb, ridge)["rho"]
        else:
            i = rng.integers(0, X.shape[0], X.shape[0])
            if scalar:
                x, y = X[i].mean(1), Y[i].mean(1)
                reps[b] = np.sum(x * y) / np.sum(x * x) if np.sum(x * x) > 0 else np.nan
            else:
                reps[b] = _rho(_fit_xy(X[i], Y[i], ridge))
    ci = np.nanpercentile(reps, [2.5, 97.5])
    return {"rho": point, "ci": (float(ci[0]), float(ci[1])),
            "p_rho_lt_1": float(np.nanmean(reps < 1)),
            "resampling": "runs" if by_runs else "transitions", "n_boot": n_boot}


def gain_matrix_diagnostics(gains: np.ndarray, rtol: float = 1e-2) -> dict:
    """Coverage check of notes Prop. 10(d): the matrix of observed gain vectors (rows) has
    rank d; it is rank-deficient (d < k) exactly when the families over-cover the d
    directions the loop moves in. Numerical rank = number of singular values above
    rtol * largest. Also reports the condition number of the fitting design."""
    g = np.asarray(gains, float)
    A = g.reshape(-1, g.shape[-1])
    sv = np.linalg.svd(A, compute_uv=False)
    rank = int(np.sum(sv > rtol * sv[0])) if sv.size and sv[0] > 0 else 0
    return {"singular_values": sv, "rank": rank, "k": int(g.shape[-1]),
            "rank_deficient": rank < g.shape[-1],
            "condition": float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")}


# ----------------------------------------------------------------------------- speedup
def _crossing_times(path: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """T(c) = inf{t: c(t) >= c} on the running max of the path, linear interpolation
    between rounds; NaN when the level is never reached."""
    p = np.maximum.accumulate(np.asarray(path, float))
    T = np.full(len(levels), np.nan)
    for j, c in enumerate(levels):
        hit = np.flatnonzero(p >= c)
        if hit.size == 0:
            continue
        i = hit[0]
        if i == 0:
            T[j] = 0.0
        else:
            lo, hi = p[i - 1], p[i]
            T[j] = (i - 1) + (c - lo) / (hi - lo)
    return T


def _derivative(T: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Finite-difference dT/dc on the level grid (central inside, one-sided at the ends);
    NaN where a needed neighbour is NaN."""
    n = len(levels)
    d = np.full(n, np.nan)
    for j in range(n):
        if 0 < j < n - 1 and np.isfinite(T[j - 1]) and np.isfinite(T[j + 1]):
            d[j] = (T[j + 1] - T[j - 1]) / (levels[j + 1] - levels[j - 1])
        elif j < n - 1 and np.isfinite(T[j]) and np.isfinite(T[j + 1]) and (j == 0 or not np.isfinite(T[j - 1])):
            d[j] = (T[j + 1] - T[j]) / (levels[j + 1] - levels[j])
        elif j > 0 and np.isfinite(T[j]) and np.isfinite(T[j - 1]):
            d[j] = (T[j] - T[j - 1]) / (levels[j] - levels[j - 1])
    return d


def _speedup_point(loop_mean, base_mean, levels):
    Tl = _crossing_times(loop_mean, levels)
    Tb = _crossing_times(base_mean, levels)
    dl, db = _derivative(Tl, levels), _derivative(Tb, levels)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = np.where(dl > 0, db / dl, np.nan)
        ratio = np.where(Tl > 0, Tb / Tl, np.nan)
    return Tl, Tb, sigma, ratio


def speedup(loop_path: np.ndarray, base_path: np.ndarray, levels: Sequence[float],
            n_boot: int = 2000, rng: Optional[np.random.Generator] = None) -> dict:
    """Scale-free speedup sigma(c) (notes Def. 11, Prop. 12; proposal §3).

    loop_path, base_path: (runs, rounds+1) capability paths (round 0 = start). The mean
    path over runs of each arm is made monotone (running max) and T(c) = first crossing
    time with linear interpolation between rounds. sigma(c) = T'_base(c) / T'_loop(c), with
    T' by finite differences over the (increasing) ``levels`` grid. Also returns the
    simpler, more robust ratio T_base(c)/T_loop(c) (NaN where T_loop = 0).
    Bootstrap: runs of each arm resampled independently; 95% percentile intervals.
    Levels not reached by an arm give NaN and are listed in ``unreached_loop`` /
    ``unreached_base``.
    """
    rng = np.random.default_rng() if rng is None else rng
    L = np.atleast_2d(np.asarray(loop_path, float))
    B = np.atleast_2d(np.asarray(base_path, float))
    lv = np.asarray(levels, float)
    if np.any(np.diff(lv) <= 0):
        raise ValueError("levels must be strictly increasing")
    Tl, Tb, sigma, ratio = _speedup_point(L.mean(0), B.mean(0), lv)
    sig_r = np.empty((n_boot, lv.size))
    rat_r = np.empty((n_boot, lv.size))
    for b in range(n_boot):
        lm = L[rng.integers(0, L.shape[0], L.shape[0])].mean(0)
        bm = B[rng.integers(0, B.shape[0], B.shape[0])].mean(0)
        _, _, sig_r[b], rat_r[b] = _speedup_point(lm, bm, lv)

    def ci(r):
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.nanpercentile(r, [2.5, 97.5], axis=0)

    return {"levels": lv, "T_loop": Tl, "T_base": Tb, "sigma": sigma, "sigma_ci": ci(sig_r),
            "ratio": ratio, "ratio_ci": ci(rat_r),
            "boot_frac_defined": np.mean(np.isfinite(sig_r), axis=0),
            "unreached_loop": lv[np.isnan(Tl)].tolist(),
            "unreached_base": lv[np.isnan(Tb)].tolist()}


def logit_level(pi, n) -> np.ndarray:
    """Level s_u = logit pi(u) (proposal §3) with continuity correction: 0.5 success and
    0.5 failure added, s = ln((pi n + 0.5)/((1 - pi) n + 0.5)). Finite at pi = 0 or 1."""
    pi = np.asarray(pi, float)
    n = np.asarray(n, float)
    return np.log((pi * n + 0.5) / ((1 - pi) * n + 0.5))


def partial_spearman(x, y, z, n_perm: int = 5000,
                     rng: Optional[np.random.Generator] = None) -> dict:
    """Partial rank correlation of x and y controlling z (proposal §5, exploratory test).

    All variables are ranked; rank(x) and rank(y) are residualised on rank(z) (plus an
    intercept; z may have several columns) by least squares; the statistic is the Pearson
    correlation of the residuals. p-value: two-sided permutation test permuting the
    x-residuals (Freedman-Lane style), (1 + #|r*| >= |r|)/(n_perm + 1).
    """
    rng = np.random.default_rng() if rng is None else rng
    x = sps.rankdata(np.asarray(x, float))
    y = sps.rankdata(np.asarray(y, float))
    Z = np.asarray(z, float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    Zr = np.column_stack([np.ones(len(x))] + [sps.rankdata(Z[:, j]) for j in range(Z.shape[1])])
    beta_x, *_ = np.linalg.lstsq(Zr, x, rcond=None)
    beta_y, *_ = np.linalg.lstsq(Zr, y, rcond=None)
    rx, ry = x - Zr @ beta_x, y - Zr @ beta_y
    def corr(a, b):
        a = a - a.mean(-1, keepdims=True)
        b = b - b.mean()
        den = np.sqrt((a * a).sum(-1) * (b * b).sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            return (a * b).sum(-1) / den
    r = float(corr(rx, ry))
    perms = np.stack([rng.permutation(rx) for _ in range(n_perm)])
    rp = corr(perms, ry)
    p = float((1 + np.sum(np.abs(rp) >= abs(r) - 1e-12)) / (n_perm + 1))
    return {"r": r, "p_perm": p, "n": int(len(x))}
