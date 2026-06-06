"""
control.py — the HEADLINE design rules for cooperative positioning.

Three levers a network designer actually controls (no trivial knobs: note that
an isotropic anchor A*I makes J >= A*I so Sigma <= I/A bounds error for ANY
A>0 — boundedness alone is not the design question):

  (1) DEGREE provisioning   : gamma(m) / xi(m) vs cooperative degree m; the rule
                              is m >= 2d (isostatic) for a.s. bounded error.
  (2) GEOMETRY (GDOP)       : under clustered ranging directions (poor GDOP) the
                              NEXT measurement should go in the weak (perp)
                              direction — it cuts gamma far more than another
                              redundant measurement in the well-covered direction.
  (3) ANCHOR DENSITY        : sparse full-anchor fraction rho_a* = 1 - e^{-lam}
                              (lam = annealed exponent) bounds the MEAN error —
                              a Sinopoli-type geometric-run-length threshold.
"""
from __future__ import annotations
import numpy as np
from .lyapunov import gamma_hom, annealed_exponent, xi
from .geometry import random_directions


# ---------------------------------------------------------------------------
# anisotropic (poor-GDOP) direction samplers
# ---------------------------------------------------------------------------
def clustered_factory(cone_cos: float):
    """m unit vectors within a cone of cosine >= cone_cos about axis 0
    (small cone => poor GDOP, weak constraint perpendicular to axis 0)."""
    def sampler(d, m, rng):
        if d == 1:
            return np.ones((m, 1))
        out = np.empty((m, d))
        for i in range(m):
            while True:
                v = rng.standard_normal(d); v /= np.linalg.norm(v)
                if abs(v[0]) >= cone_cos:
                    out[i] = v * np.sign(v[0]); break
        return out
    return sampler


def add_perp_factory(cone_cos: float, n_perp: int = 1):
    """m clustered directions PLUS n_perp measurements along the weak axis-1
    direction (the targeted geometric fix). Sampler(d, m, rng) -> (m+n_perp) x d."""
    clus = clustered_factory(cone_cos)
    def sampler(d, m, rng):
        base = clus(d, m, rng)
        perp = np.zeros((n_perp, d)); perp[:, 1] = 1.0
        return np.vstack([base, perp])
    return sampler


# ---------------------------------------------------------------------------
# (1) degree provisioning curve
# ---------------------------------------------------------------------------
def degree_curve(d: int, ms, **kw):
    """[(m, gamma, sem, xi), ...] over degrees ms (isotropic geometry)."""
    out = []
    for m in ms:
        g, se = gamma_hom(d, m, **kw)
        out.append((m, g, se, xi(g)))
    return out


# ---------------------------------------------------------------------------
# (2) geometric (GDOP) control: where to place the next measurement
# ---------------------------------------------------------------------------
def geometric_control(d: int, m: int, cone_cos: float = 0.92, **kw):
    """Under poor GDOP compare gamma for: m clustered (baseline) / m+1 clustered
    (a redundant measurement) / m clustered + 1 perp (the targeted measurement)."""
    g_clu, _ = gamma_hom(d, m, dirs=clustered_factory(cone_cos), **kw)
    g_more, _ = gamma_hom(d, m + 1, dirs=clustered_factory(cone_cos), **kw)
    g_perp, _ = gamma_hom(d, m, dirs=add_perp_factory(cone_cos, 1), **kw)
    return {"gamma_clustered": g_clu, "gamma_plus_clustered": g_more,
            "gamma_plus_perp": g_perp}


# ---------------------------------------------------------------------------
# (3) sparse-anchor-density threshold  rho_a* = 1 - e^{-lam}
# ---------------------------------------------------------------------------
def anchor_density_star(d: int, m: int, **kw):
    """For a localized config, the sparse full-anchor fraction that bounds the
    MEAN cooperative error: rho_a* = 1 - e^{-lam_ann}."""
    g, lam = annealed_exponent(d, m, **kw)
    rho = (1.0 - np.exp(-lam)) if lam > 0 else 0.0
    return {"gamma": g, "lam_ann": lam, "rho_a_star": float(rho), "xi": xi(g)}
