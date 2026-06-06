"""
aloc — Useful Cooperative Depth: a phase-transition design theory for
cooperative positioning.

Core object: the one-hop equivalent-Fisher-information / matrix-Riccati map
that a node applies when it localizes itself in R^d from m range measurements
to parent nodes whose own position estimates carry covariance Sigma.

    full:  J = A*I + sum_i u_i (sigma2 + u_i^T Sigma u_i)^{-1} u_i^T,  Sigma' = J^{-1}
    hom :  J =       sum_i u_i (        u_i^T Sigma u_i)^{-1} u_i^T,  Sigma' = J^{-1}

The Lyapunov exponent Lambda of the random product of one-hop maps governs an
EXTENDED (Lambda<=0, error bounded) vs LOCALIZED (Lambda>0, error ~ e^{Lambda K})
transition; xi = 1/Lambda is the 'useful cooperative depth'.  Machinery
(Riccati<->Lyapunov<->localization length) is credited to Bougerol-Lacroix 1985
and Bougerol 1993; this package develops the cooperative-localization design
consequences (depth limit, isostatic threshold m*=2d, Lambda-control).
"""
from . import geometry, riccati, lyapunov, cascade_mc, barooah, sinopoli

__all__ = ["geometry", "riccati", "lyapunov", "cascade_mc", "barooah", "sinopoli"]

SIGMA2 = 1.0          # default per-range measurement noise variance
SEED = 20260606       # global reproducibility seed
