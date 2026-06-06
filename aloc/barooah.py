"""
barooah.py — the EXTENDED-phase credibility reference (Barooah-Hespanha 2009).

In the extended phase the cooperative-localization error is the classical BLUE
error of estimation from relative measurements, which for one grounded anchor
equals sigma2 times the effective resistance to the anchor on the measurement
graph. On a d-dim lattice this reproduces Barooah-Hespanha's scaling:

      d = 1 : error ~ distance        (linear,  local rate p ~  0)
      d = 2 : error ~ log(distance)   (log,     local rate p ~ -1)
      d = 3 : error ~ R_inf - c/dist  (bounded, local rate p ~ -2)

Effective resistance is computed exactly by grounding the central node and
solving the (SPD) reduced graph Laplacian; large lattices are handled with a
sparse CG solve along a single ray, which is enough to read the local-rate
exponent p that distinguishes the three regimes.
"""
from __future__ import annotations
import itertools
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .geometry import grid_laplacian, manhattan_distance   # re-exported for viz


def _grid_sparse(d: int, L: int):
    """Sparse combinatorial Laplacian of the d-dim cubic grid of side L."""
    coords = np.array(list(itertools.product(range(L), repeat=d)))
    n = len(coords)
    index = {tuple(c): i for i, c in enumerate(coords)}
    rows, cols = [], []
    deg = np.zeros(n)
    for i, c in enumerate(coords):
        for axis in range(d):
            for step in (-1, 1):
                nb = c.copy(); nb[axis] += step
                j = index.get(tuple(nb))
                if j is not None:
                    rows.append(i); cols.append(j); deg[i] += 1
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return (sp.diags(deg) - A).tocsc(), coords


def effective_resistance_ray(d: int, L: int, sigma2: float = 1.0
                             ) -> tuple[np.ndarray, np.ndarray]:
    """Exact BLUE error (= sigma2 * effective resistance to the central anchor)
    sampled at nodes along the +axis-0 ray. Sparse CG solves -> scales to large L."""
    Lap, coords = _grid_sparse(d, L)
    n = len(coords)
    cc = (L - 1) // 2
    center = int(np.where((coords == cc).all(axis=1))[0][0])
    keep = np.arange(n) != center
    Lr = Lap[keep][:, keep].tocsc()
    red = -np.ones(n, dtype=int); red[keep] = np.arange(n - 1)
    invdiag = 1.0 / Lr.diagonal()                        # Jacobi preconditioner
    prec = spla.LinearOperator(Lr.shape, lambda x: x * invdiag)
    base = coords[center]
    dist, Reff = [], []
    for r in range(1, L - cc):
        tc = base.copy(); tc[0] += r
        hit = np.where((coords == tc).all(axis=1))[0]
        if len(hit) == 0:
            break
        rt = red[int(hit[0])]
        e = np.zeros(n - 1); e[rt] = 1.0
        x, _ = spla.cg(Lr, e, rtol=1e-7, maxiter=20000, M=prec)
        dist.append(r); Reff.append(sigma2 * x[rt])
    return np.array(dist, float), np.array(Reff)


def classify_scaling(d: int, L: int, sigma2: float = 1.0) -> dict:
    """Classify error(distance) as linear / log / bounded by the LOCAL RATE
    d(error)/d(distance) ~ r^p  (p ~ 0 / -1 / -2). Robust to finite L."""
    x, y = effective_resistance_ray(d, L, sigma2)
    keep = (x >= 2) & (x <= x.max() * 0.7)
    x, y = x[keep], y[keep]
    out = {"d": d, "L": L, "dist": x, "err": y}

    def r2(yhat):
        return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)

    r2_lin = r2(np.polyval(np.polyfit(x, y, 1), x))
    r2_log = r2(np.polyval(np.polyfit(np.log(x), y, 1), np.log(x)))
    p_sat = np.polyfit(1.0 / x, y, 1)
    r2_sat = r2(np.polyval(p_sat, 1.0 / x))

    dy = np.diff(y); xm = 0.5 * (x[1:] + x[:-1]); good = dy > 0
    p = (np.polyfit(np.log(xm[good]), np.log(dy[good]), 1)[0]
         if good.sum() >= 2 else -np.inf)          # all-flat -> bounded
    verdict = "linear" if p > -0.5 else ("log" if p > -1.5 else "bounded")
    out.update(p=float(p), r2_lin=r2_lin, r2_log=r2_log, r2_sat=r2_sat,
               plateau=float(y[-3:].mean()), verdict=verdict)
    return out
