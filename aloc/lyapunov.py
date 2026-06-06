"""
lyapunov.py — the order parameter and the localization length.

gamma_hom    : top Lyapunov exponent of the scale-homogeneous map, measured by
               renormalised iteration (valid because hop_hom is degree-+1
               homogeneous). gamma>0 => LOCALIZED, gamma<=0 => EXTENDED.
lyap_linearized : the same exponent via the MacKinnon-Kramer transfer route
               (finite-difference Jacobian of the map on symmetric matrices,
               QR-reorthogonalised). Cross-check for Lemma B.
xi           : localization length = 1/max(Lambda, eps) = 'useful cooperative depth'.
"""
from __future__ import annotations
import numpy as np
from .geometry import random_directions
from .riccati import hop_hom, hop_hom_bearing


def gamma_hom(d: int, m: int, K: int = 3000, n_real: int = 30,
              seed: int = 20260606, dirs=None, hop=None) -> tuple[float, float]:
    """Order parameter gamma = lim (1/K) sum_k log tr hop(Sigma_hat_{k-1}),
    with Sigma renormalised to unit trace each hop. Returns (mean, s.e.m.).
    `dirs(d,m,rng)` overrides the (isotropic) direction sampler for anisotropy.
    `hop` overrides the homogeneous one-hop map (default hop_hom, radial/range);
    pass hop_hom_bearing for angle-of-arrival cooperation."""
    dirs = dirs or random_directions
    hop = hop or hop_hom
    rng = np.random.default_rng(seed)
    burn = K // 5
    g = np.empty(n_real)
    for r in range(n_real):
        S = np.eye(d) / d
        inc = np.empty(K)
        for k in range(K):
            U = dirs(d, m, rng)
            Snew = hop(S, U)
            t = np.trace(Snew)
            inc[k] = np.log(t)
            S = Snew / t
        g[r] = inc[burn:].mean()
    return float(g.mean()), float(g.std(ddof=1) / np.sqrt(n_real))


def kesten_index(d: int, m: int, K: int = 4000, n_real: int = 40,
                 seed: int = 20260606, dirs=None, hop=None,
                 kappa_max: float = 8.0, grid: int = 320) -> dict:
    """Kesten tail index kappa of the stationary error: the positive root of
    E[M^kappa] = 1, where M is the per-hop multiplicative factor tr(hop(Sigma_hat))
    of the (renormalised) homogeneous map.

    A positive root exists ONLY in the BOUNDED phase (gamma = E[log M] < 0): there
    E[M^kappa] starts at 1, dips below 1 (slope gamma<0), and returns to 1 at
    kappa>0 because rare poor-geometry hops give M>1. That kappa is the tail index
    of the (proper, bounded) stationary error distribution -- moments below kappa
    are finite, above kappa infinite. In the floppy phase (gamma>0) E[M^kappa] is
    convex with positive slope at 0 and never returns to 1: no finite index, the
    error is divergent (capped only by the absolute-info floor A). Returns
    dict(gamma, kappa, has_index)."""
    dirs = dirs or random_directions
    hop = hop or hop_hom
    rng = np.random.default_rng(seed)
    burn = K // 5
    mults = []
    for _r in range(n_real):
        S = np.eye(d) / d
        for k in range(K):
            U = dirs(d, m, rng)
            Snew = hop(S, U)
            t = float(np.trace(Snew))
            if k >= burn:
                mults.append(t)
            S = Snew / t
    M = np.asarray(mults)
    logM = np.log(M)
    gamma = float(logM.mean())
    # E[M^kappa] via the log-sum-exp of kappa*logM (stable for large multipliers)
    kappas = np.linspace(1e-3, kappa_max, grid)
    def EMk(kap):
        a = kap * logM
        amax = a.max()
        return float(np.exp(amax) * np.mean(np.exp(a - amax)))
    vals = np.array([EMk(k) for k in kappas]) - 1.0
    kappa = np.inf
    if gamma < 0:
        # find first upward crossing of (E[M^kappa]-1) back through 0 for kappa>0
        sign = np.sign(vals)
        for i in range(1, len(kappas)):
            if sign[i - 1] < 0 <= sign[i]:
                # linear interpolation of the root
                x0, x1 = kappas[i - 1], kappas[i]
                y0, y1 = vals[i - 1], vals[i]
                kappa = float(x0 - y0 * (x1 - x0) / (y1 - y0))
                break
    return {"gamma": gamma, "kappa": kappa, "has_index": np.isfinite(kappa)}


def annealed_exponent(d: int, m: int, K: int = 3000, n_real: int = 30,
                      seed: int = 20260606, dirs=None) -> tuple[float, float]:
    """Quenched gamma = E[log mult] (typical error rate) and annealed
    lam = log E[mult] (mean error rate, >= gamma) of the homogeneous map.
    The sparse-anchor density that bounds the MEAN cooperative error is
    rho_a* = 1 - e^{-lam} (a geometric-run-length / Sinopoli-type threshold)."""
    dirs = dirs or random_directions
    rng = np.random.default_rng(seed)
    burn = K // 5
    mults = []
    for _r in range(n_real):
        S = np.eye(d) / d
        for k in range(K):
            U = dirs(d, m, rng)
            Snew = hop_hom(S, U)
            t = np.trace(Snew)
            if k >= burn:
                mults.append(t)
            S = Snew / t
    mults = np.asarray(mults)
    return float(np.mean(np.log(mults))), float(np.log(np.mean(mults)))


def exponents_frac(d: int, x: float, K: int = 3000, n_real: int = 30,
                   seed: int = 20260606) -> tuple[float, float, float]:
    """Scale exponents at a CONTINUOUS (fractional) cooperative degree x = n + f:
    n unit-weight isotropic bearings plus one of weight f in [0,1), in the
    scale-homogeneous map J = sum_i w_i u_i u_i^T / (u_i^T Sigma u_i). Continuous
    in x and reducing to the integer map hop_hom at f=0, this is the knob that
    resolves the isostatic degree between integers. Returns
    (gamma = E[log M], s.e.m., lam_ann = log E[M])."""
    n = int(np.floor(x + 1e-9)); f = x - n
    rng = np.random.default_rng(seed)
    burn = K // 5
    g = np.empty(n_real); allM = []
    for r in range(n_real):
        S = np.eye(d) / d; inc = np.empty(K)
        for k in range(K):
            mtot = max(n + (1 if f > 1e-9 else 0), 1)
            U = random_directions(d, mtot, rng)
            wts = np.ones(mtot)
            if f > 1e-9:
                wts[-1] = f
            v = np.einsum("ij,ij->i", U @ S, U); v = np.maximum(v, 1e-300)
            J = (U * (wts / v)[:, None]).T @ U
            we, V = np.linalg.eigh(J)
            fl = (we.max() * 1e-12) if we.max() > 0 else 1e-12
            we = np.maximum(we, fl)
            Snew = (V * (1.0 / we)) @ V.T
            t = float(np.trace(Snew)); inc[k] = np.log(t)
            if k >= burn:
                allM.append(t)
            S = Snew / t
        g[r] = inc[burn:].mean()
    M = np.asarray(allM)
    return float(g.mean()), float(g.std(ddof=1) / np.sqrt(n_real)), float(np.log(M.mean()))


def frac_crossing(d: int, x_lo: float, x_hi: float, step: float = 0.25,
                  K: int = 3000, n_real: int = 30, seed: int = 20260606):
    """Linear-interpolated zero crossing of gamma(x) over a fractional-degree grid
    [x_lo, x_hi]. Returns dict(mstar, ci_lo, ci_hi, grid) where grid is the list of
    (x, gamma, sem, lam_ann) samples."""
    xs = np.arange(x_lo, x_hi + 1e-9, step)
    grid = []
    for i, x in enumerate(xs):
        gm, se, lam = exponents_frac(d, float(x), K=K, n_real=n_real, seed=seed + i)
        grid.append((float(x), gm, se, lam))
    g = np.array([row[1] for row in grid]); se = np.array([row[2] for row in grid])
    mstar = ci_lo = ci_hi = float("nan")
    for i in range(1, len(xs)):
        if g[i - 1] > 0 >= g[i]:
            x0, x1 = xs[i - 1], xs[i]; y0, y1 = g[i - 1], g[i]
            mstar = float(x0 - y0 * (x1 - x0) / (y1 - y0))
            yl0, yl1 = y0 + se[i - 1], y1 + se[i]
            yh0, yh1 = y0 - se[i - 1], y1 - se[i]
            ci_hi = float(x0 - yl0 * (x1 - x0) / (yl1 - yl0)) if yl0 > 0 >= yl1 else float(x1)
            ci_lo = float(x0 - yh0 * (x1 - x0) / (yh1 - yh0)) if yh0 > 0 >= yh1 else float(x0)
            break
    return {"mstar": mstar, "ci_lo": ci_lo, "ci_hi": ci_hi, "grid": grid}


def _sym_basis(d: int) -> np.ndarray:
    """Orthonormal basis of the d(d+1)/2-dim space of symmetric matrices."""
    mats = []
    for i in range(d):
        E = np.zeros((d, d)); E[i, i] = 1.0; mats.append(E)
    for i in range(d):
        for j in range(i + 1, d):
            E = np.zeros((d, d)); E[i, j] = E[j, i] = 1 / np.sqrt(2.0); mats.append(E)
    return np.stack(mats)


def lyap_linearized(d: int, m: int, K: int = 1500, seed: int = 20260606,
                    qr_every: int = 5, eps: float = 1e-6) -> float:
    """Top Lyapunov exponent of the linearised (Jacobian) cocycle of hop_hom
    along its renormalised trajectory — the MacKinnon-Kramer cross-check."""
    rng = np.random.default_rng(seed)
    basis = _sym_basis(d); p = basis.shape[0]
    S = np.eye(d) / d
    Q = np.eye(p); acc = 0.0; cnt = 0; burn = K // 5
    for k in range(K):
        U = random_directions(d, m, rng)
        F0 = hop_hom(S, U)
        Jac = np.empty((p, p))
        for a in range(p):
            dF = (hop_hom(S + eps * basis[a], U) - F0) / eps
            Jac[:, a] = np.einsum("pij,ij->p", basis, dF)
        Q = Jac @ Q
        if (k + 1) % qr_every == 0:
            Q, R = np.linalg.qr(Q)
            if k >= burn:
                acc += np.log(abs(R[0, 0])); cnt += qr_every
        t = np.trace(F0); S = F0 / t
    return acc / cnt if cnt else float("nan")


def xi(lam: float, eps: float = 1e-9) -> float:
    """Localization length / useful cooperative depth xi = 1/Lambda.
    Returns +inf in the extended phase (Lambda <= 0)."""
    return np.inf if lam <= eps else 1.0 / lam
