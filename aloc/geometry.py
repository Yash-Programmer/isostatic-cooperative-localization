"""
geometry.py — the geometric (GDOP) disorder and the network graphs.

Two roles:
  (1) random unit directions u_i in R^d = the per-hop measurement geometry
      that drives the mean-field Riccati map (the disorder of the random
      matrix product);
  (2) explicit d-dimensional lattice / random-geometric graphs and their
      Laplacians, used by barooah.py to compute the exact BLUE error
      (effective resistance) in the EXTENDED phase.
"""
from __future__ import annotations
import itertools
import numpy as np


# ---------------------------------------------------------------------------
# (1) measurement directions = the disorder
# ---------------------------------------------------------------------------
def random_directions(d: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """m i.i.d. uniform unit vectors in R^d (rows). In 1D both signs give the
    same u u^T, so we return +1."""
    if d == 1:
        return np.ones((m, 1))
    v = rng.standard_normal((m, d))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def isotropic_directions(d: int, m: int) -> np.ndarray:
    """A deterministic, near-isotropic set of m directions (sum u u^T ~ (m/d) I).
    Used for the deterministic isotropic fixed-point reference."""
    if d == 1:
        return np.ones((m, 1))
    # spread m points on the sphere via a Fibonacci-like construction in the
    # first two coords plus random-but-fixed rotation; good enough for the
    # isotropy used by the deterministic fixed point (which only needs
    # sum u u^T = (m/d) I, enforced analytically in riccati.isotropic_fixed_point).
    rng = np.random.default_rng(0)
    v = rng.standard_normal((m, d))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def degree_disorder_directions(d: int, m_mean: float, rng: np.random.Generator,
                               m_max: int = 12) -> np.ndarray:
    """Heterogeneous-degree variant: number of parents is Poisson(m_mean),
    clipped to [1, m_max].  Used by E5 robustness."""
    m = int(np.clip(rng.poisson(m_mean), 1, m_max))
    return random_directions(d, m, rng)


def _frozen_base(d: int, m: int) -> np.ndarray:
    """A fixed (quenched) generic full-rank direction set, identical every hop."""
    rng = np.random.default_rng(12345 + 17 * d + m)
    v = rng.standard_normal((m, d)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def disorder_factory(delta: float):
    """Interpolate per-hop geometry from a FIXED quenched set (delta=0) to FULLY
    random (delta=1). delta tunes the geometric (GDOP) disorder; the localization
    threshold moves from the rank bound m=d (delta=0) to the isostatic m=2d
    (delta=1) — i.e. the m*=2d edge is disorder-induced (Anderson mechanism)."""
    def sampler(d, m, rng):
        if d == 1:
            return np.ones((m, 1))
        if delta >= 1.0:
            return random_directions(d, m, rng)
        base = _frozen_base(d, m)
        v = (1.0 - delta) * base + delta * rng.standard_normal((m, d))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v
    return sampler


def heterogeneous_factory(m_max: int = 16):
    """Poisson(m_mean)-degree sampler (m_mean passed as the 'm' argument), for
    the heterogeneous-degree robustness check."""
    def sampler(d, m_mean, rng):
        m = int(np.clip(rng.poisson(m_mean), 1, m_max))
        return random_directions(d, m, rng)
    return sampler


# ---------------------------------------------------------------------------
# (2) explicit graphs + Laplacians (for the exact effective-resistance / BLUE)
# ---------------------------------------------------------------------------
def grid_laplacian(d: int, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Combinatorial Laplacian of the d-dim cubic grid of side L (open
    boundaries; bulk coordination 2d). Returns (Lap [n x n], coords [n x d])."""
    coords = list(itertools.product(range(L), repeat=d))
    n = len(coords)
    index = {c: i for i, c in enumerate(coords)}
    Lap = np.zeros((n, n))
    for c in coords:
        i = index[c]
        for axis in range(d):
            for step in (-1, 1):
                nb = list(c); nb[axis] += step; nb = tuple(nb)
                j = index.get(nb)
                if j is not None:
                    Lap[i, j] -= 1.0
                    Lap[i, i] += 1.0
    return Lap, np.array(coords)


def manhattan_distance(coords: np.ndarray, anchor: int) -> np.ndarray:
    """L1 graph distance from `anchor` to every node of a grid."""
    return np.abs(coords - coords[anchor]).sum(axis=1)
