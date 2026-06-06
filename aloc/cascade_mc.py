"""
cascade_mc.py — nonlinear Monte-Carlo ground truth for the full Riccati map.

Iterates Sigma_{k} = hop_full(Sigma_{k-1}) over cascade depth K and reports the
trace trajectory (for the three-regime figure) and the empirical exponential
growth rate Lambda_emp = slope of log tr(Sigma_k) vs k (which must agree with
the homogeneous order parameter gamma_hom in the localized phase: Lemma B).
"""
from __future__ import annotations
import numpy as np
from .geometry import random_directions
from .riccati import hop_full, SIGMA2


def trajectory(d: int, m: int, A: float = 0.0, sigma2: float = SIGMA2,
               K: int = 400, seed: int = 20260606, cap: float = 1e12) -> np.ndarray:
    """One realization: tr(Sigma_k) for k = 0..K-1 (capped at `cap`)."""
    rng = np.random.default_rng(seed)
    S = np.eye(d)
    out = np.empty(K)
    for k in range(K):
        U = random_directions(d, m, rng)
        S = hop_full(S, U, A, sigma2)
        tr = np.trace(S)
        if not np.isfinite(tr) or tr > cap:
            out[k:] = cap
            break
        out[k] = tr
    return out


def growth_rate(d: int, m: int, A: float = 0.0, sigma2: float = SIGMA2,
                K: int = 600, n_real: int = 20, seed: int = 20260606,
                cap: float = 1e12) -> tuple[float, float]:
    """Empirical growth rate of the FULL nonlinear map = mean log-increment of
    tr(Sigma_k) over the PRE-CAP trajectory (after a short adaptive burn).

    Fitting the second half is wrong for fast divergence: the trace saturates
    the overflow cap within a few hops, so a late window lies on the flat
    plateau and reads slope 0. We instead iterate until the cap (or K), then
    average the per-step log-increment over [burn, k_cap), where the dynamics is
    in its asymptotic exponential regime. Matches gamma_hom for ALL growth rates.
    Returns (mean, s.e.m.); positive => localized, ~0 => extended."""
    rng = np.random.default_rng(seed)
    rates = []
    for _r in range(n_real):
        S = np.eye(d)
        logtr = np.empty(K)
        kc = K
        for k in range(K):
            U = random_directions(d, m, rng)
            S = hop_full(S, U, A, sigma2)
            tr = np.trace(S)
            if (not np.isfinite(tr)) or tr > cap:
                kc = k
                break
            logtr[k] = np.log(tr)
        burn = max(3, kc // 5)
        if kc - burn >= 4:
            rates.append((logtr[kc - 1] - logtr[burn]) / (kc - 1 - burn))
        elif kc >= 2:                         # diverged extremely fast
            rates.append((logtr[kc - 1] - logtr[0]) / (kc - 1))
    rates = np.array(rates)
    if rates.size == 0:
        return float("nan"), float("nan")
    return float(rates.mean()), float(rates.std(ddof=1) / np.sqrt(max(rates.size, 2)))
