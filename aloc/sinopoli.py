"""
sinopoli.py — the single-site / temporal credibility reference (Sinopoli 2004).

A single node with an unstable scalar dynamic (gain a, |a|>1) receives its
anchor (observation) only intermittently, with arrival probability gamma. This
is the single-site limit of our cascade with a Bernoulli information injection.
The modified Riccati recursion

    P_pred = a^2 P + q
    P      = P_pred - P_pred^2/(P_pred + r)   w.p. gamma   (update)
           = P_pred                           w.p. 1-gamma (miss)

has a phase transition: E[P_k] is bounded iff gamma > gamma_c, with the exact
scalar critical value gamma_c = 1 - 1/a^2 (Sinopoli et al. 2004). Our gamma-in
injection axis at fixed d=1 reproduces this.
"""
from __future__ import annotations
import numpy as np


def gamma_c(a: float) -> float:
    """Exact scalar critical arrival probability (unstable |a|>1)."""
    return 1.0 - 1.0 / (a * a)


def growth_factor(a: float, gamma: float) -> float:
    """Asymptotic (large-P) per-step growth factor of E[P]: an update resets
    P -> r, a miss multiplies by a^2, so E[P_{k+1}]/E[P_k] -> (1-gamma) a^2.
    Crosses unity at gamma_c = 1 - 1/a^2 (this IS Sinopoli's mean transition)."""
    return (1.0 - gamma) * a * a


def growth_factor_mc(a: float, gamma: float, q: float = 1.0, r: float = 1.0,
                     P0: float = 1e6, n_real: int = 200_000,
                     seed: int = 20260606) -> float:
    """Monte-Carlo estimate of the large-P mean growth factor: one modified-
    Riccati step from a large P0. Starting large avoids the tail-undersampling
    that makes snapshot-mean tests fail. Should match (1-gamma) a^2."""
    rng = np.random.default_rng(seed)
    P = np.full(n_real, P0)
    Ppred = a * a * P + q
    upd = rng.random(n_real) < gamma
    P1 = np.where(upd, Ppred * r / (Ppred + r), Ppred)
    return float(np.mean(P1) / P0)


def empirical_gamma_c(a: float, q: float = 1.0, r: float = 1.0, grid: int = 51,
                      **kw) -> float:
    """Smallest gamma for which the measured mean growth factor drops below 1
    (E[P] contracts) — the measured transition vs gamma_c = 1 - 1/a^2."""
    for g in np.linspace(0.0, 1.0, grid):
        if growth_factor_mc(a, g, q, r, **kw) < 1.0:
            return float(g)
    return 1.0
