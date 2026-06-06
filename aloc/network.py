"""
network.py — EXACT cooperative-localization error on a QUENCHED random network.

This is the reality check for the mean-field theory: build an actual random-
geometric graph, form the d-dimensional range-measurement stiffness (rigidity /
equivalent-Fisher) matrix K, anchor a few nodes, and compute the exact BLUE
error covariance of the free nodes, sigma2 * K_free^{-1}. The network is
localizable iff K_free is non-singular (infinitesimally rigid); as the mean
degree drops toward the isostatic value 2d the smallest stiffness eigenvalue
(floppy mode) collapses and the error diverges — the mean-field transition,
on a real graph.
"""
from __future__ import annotations
import numpy as np


def rgg(N: int, d: int, radius: float, rng: np.random.Generator):
    """Random geometric graph: N uniform points in the unit d-cube, edges within
    `radius`. Returns (positions [N x d], list of (i,j) edges, degree array)."""
    pos = rng.random((N, d))
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    iu = np.triu_indices(N, 1)
    mask = dist[iu] <= radius
    edges = list(zip(iu[0][mask], iu[1][mask]))
    deg = np.zeros(N)
    for i, j in edges:
        deg[i] += 1; deg[j] += 1
    return pos, edges, deg


def radius_for_degree(N: int, d: int, z: float) -> float:
    """Radius giving expected mean degree ~ z in the unit d-cube (ignoring
    boundary): z = N * V_d * r^d, V_2=pi, V_3=4pi/3."""
    Vd = {1: 2.0, 2: np.pi, 3: 4 * np.pi / 3}[d]
    return (z / (N * Vd)) ** (1.0 / d)


def stiffness_matrix(pos: np.ndarray, edges, d: int) -> np.ndarray:
    """Range-measurement stiffness K (dN x dN): sum over edges of the rank-1
    bearing outer product u u^T placed in the (i,i),(j,j),(i,j),(j,i) blocks."""
    N = len(pos)
    K = np.zeros((N * d, N * d))
    for i, j in edges:
        u = pos[i] - pos[j]
        nu = np.linalg.norm(u)
        if nu < 1e-12:
            continue
        u = u / nu
        B = np.outer(u, u)
        bi, bj = slice(i * d, (i + 1) * d), slice(j * d, (j + 1) * d)
        K[bi, bi] += B; K[bj, bj] += B
        K[bi, bj] -= B; K[bj, bi] -= B
    return K


def localization_error(pos, edges, anchors, d: int, sigma2: float = 1.0):
    """Exact mean BLUE error per free node, sigma2 * tr(K_free^{-1})/N_free, and
    the smallest stiffness eigenvalue lambda_min (floppy-mode indicator).
    Returns (error, lambda_min); error = inf if (near-)floppy."""
    N = len(pos)
    K = stiffness_matrix(pos, edges, d)
    anch = set(anchors)
    free = [k for k in range(N) if k not in anch]
    if not free:
        return 0.0, np.inf
    idx = np.concatenate([np.arange(k * d, (k + 1) * d) for k in free])
    Kf = K[np.ix_(idx, idx)]
    w = np.linalg.eigvalsh(Kf)
    lam_min = float(w[0])
    if lam_min < 1e-9:
        return np.inf, lam_min
    err = sigma2 * float(np.trace(np.linalg.inv(Kf))) / len(free)
    return err, lam_min


def rigidity_diagnostics(pos, edges, anchors, d: int, sigma2: float = 1.0,
                         tol: float = 1e-6):
    """Robust rigidity order parameters (a single dangling node makes
    tr(K_free^{-1}) infinite, masking the bulk transition, so we use these):

      floppy_frac : (# near-zero stiffness modes)/(d*N_free) = Maxwell floppy
                    density; ~ max(0, 1 - z/2d), hits 0 at the isostatic edge.
      med_err     : median per-node BLUE error (pseudo-inverse) — robust to the
                    few dangling nodes that would send the mean to infinity.
    Returns (floppy_frac, med_err, lam_min)."""
    N = len(pos)
    K = stiffness_matrix(pos, edges, d)
    anch = set(anchors)
    free = [k for k in range(N) if k not in anch]
    nfree = len(free)
    idx = np.concatenate([np.arange(k * d, (k + 1) * d) for k in free])
    Kf = K[np.ix_(idx, idx)]
    w = np.linalg.eigvalsh(Kf)
    thr = tol * max(w.max(), 1.0)
    floppy = int(np.sum(w < thr))
    floppy_frac = floppy / (d * nfree)
    Kpinv = np.linalg.pinv(Kf, rcond=1e-10)
    node_err = sigma2 * np.array([np.trace(Kpinv[a * d:(a + 1) * d, a * d:(a + 1) * d])
                                  for a in range(nfree)])
    return floppy_frac, float(np.median(node_err)), float(w[0])


def regularized_node_error(pos, edges, anchors, d: int, sigma2: float = 1.0,
                           eps: float = 1e-10) -> float:
    """HONEST median per-node BLUE error via the eps-regularized inverse
    (K_free + eps I)^{-1} instead of a pseudo-inverse. Unlike pinv (which zeroes
    the floppy null-space and hides the divergence), this exposes it: floppy-phase
    nodes scale as ~1/eps, rigid-phase nodes are eps-independent and O(s*).
    Use this for the 'error vs degree' figure, NOT rigidity_diagnostics' pinv med."""
    N = len(pos)
    K = stiffness_matrix(pos, edges, d)
    anch = set(anchors)
    free = [k for k in range(N) if k not in anch]
    idx = np.concatenate([np.arange(k * d, (k + 1) * d) for k in free])
    Kf = K[np.ix_(idx, idx)]
    Ki = np.linalg.inv(Kf + eps * np.eye(Kf.shape[0]))
    node_err = sigma2 * np.array([np.trace(Ki[a * d:(a + 1) * d, a * d:(a + 1) * d])
                                  for a in range(len(free))])
    return float(np.median(node_err))


def spanning_tree(N: int, edges):
    """A BFS spanning forest of the graph -> list of tree edges (for the
    loopy-vs-tree comparison; a tree carries strictly less information)."""
    adj = {i: [] for i in range(N)}
    for i, j in edges:
        adj[i].append(j); adj[j].append(i)
    seen = [False] * N
    tree = []
    for s in range(N):
        if seen[s]:
            continue
        seen[s] = True; stack = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True; tree.append((u, v)); stack.append(v)
    return tree
