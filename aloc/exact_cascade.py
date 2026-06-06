"""
exact_cascade.py — exact cooperative EFIM on a LAYERED correlated-parent network,
to measure how good the mean-field one-hop collapse (Lemma 1) actually is.

The mean-field map (riccati.hop_full) treats a node's m parents as i.i.d. with a
single shared inherited covariance Sigma. On a real layered network the m parents
are distinct and CORRELATED: siblings share parents (data incest). Here we build
such a network, compute the EXACT marginal covariance of a depth-K node by a full
joint-Fisher inversion (layer 0 anchored), and compare its trace to the mean-field
iterate. The ratio is the honest measure of the collapse: O(1) and stable means
the approximation is good; a ratio that grows with depth exposes the correlation
correction the mean field omits (the Barooah accumulation).
"""
from __future__ import annotations
import numpy as np
from .network import stiffness_matrix
from .riccati import hop_full, SIGMA2


def layered_positions(d, K, width, rng, jitter=0.15, spread=1.0):
    """Positions for layers 0..K, `width` nodes per layer. Layer k sits at depth k
    along axis 0; the transverse axes spread the width, plus jitter for generic
    geometry. Returns (pos [Ntot x d], layers [list of per-layer index arrays])."""
    pos, layers, idx = [], [], 0
    for k in range(K + 1):
        lay = []
        for w in range(width):
            p = np.zeros(d)
            p[0] = float(k)
            if d >= 2:
                p[1] = spread * (w - (width - 1) / 2.0)
            if d == 3:
                p[2] = spread * ((w % 3) - 1.0)
            p = p + jitter * rng.standard_normal(d)
            pos.append(p); lay.append(idx); idx += 1
        layers.append(np.array(lay))
    return np.array(pos), layers


def layered_edges(layers, m, width):
    """Each node in layer k>=1 connects to m parents in layer k-1 (nearest by
    transverse index, wrapped). Overlapping parent sets make siblings correlated."""
    edges = []
    for k in range(1, len(layers)):
        prev, cur = layers[k - 1], layers[k]
        for wi, node in enumerate(cur):
            for off in range(m):
                pj = (wi + off - m // 2) % width
                edges.append((int(node), int(prev[pj])))
    return edges


def exact_depth_error(d, m, K, width, sigma2=SIGMA2, eps=1e-9, seed=0):
    """Exact mean tr(Sigma) over the deepest-layer nodes via full joint-Fisher
    inversion (layer 0 anchored). Returns (mean tr over layer-K nodes, lam_min)."""
    rng = np.random.default_rng(seed)
    pos, layers = layered_positions(d, K, width, rng)
    edges = layered_edges(layers, m, width)
    Kmat = stiffness_matrix(pos, edges, d) / sigma2
    anchors = set(int(i) for i in layers[0])
    N = len(pos)
    free = [i for i in range(N) if i not in anchors]
    idx = np.concatenate([np.arange(i * d, (i + 1) * d) for i in free])
    Kf = Kmat[np.ix_(idx, idx)]
    lam_min = float(np.linalg.eigvalsh(Kf)[0])
    Ki = np.linalg.inv(Kf + eps * np.eye(Kf.shape[0]))
    pos_in_free = {node: a for a, node in enumerate(free)}
    errs = [np.trace(Ki[pos_in_free[int(n)] * d:(pos_in_free[int(n)] + 1) * d,
                        pos_in_free[int(n)] * d:(pos_in_free[int(n)] + 1) * d])
            for n in layers[K]]
    return float(np.mean(errs)), lam_min


def meanfield_depth_error(d, m, K, sigma2=SIGMA2, seed=0):
    """Mean-field one-hop iterate tr(Sigma_K): K applications of hop_full with m
    isotropic random bearings, from a known anchor (Sigma_0 = 0). This is what the
    Lemma-1 collapse predicts (independent parents, single shared covariance)."""
    from .geometry import random_directions
    rng = np.random.default_rng(seed)
    S = np.zeros((d, d))
    for _k in range(K):
        U = random_directions(d, m, rng)
        S = hop_full(S, U, 0.0, sigma2)
    return float(np.trace(S))


def exactness_vs_depth(d, m, Ks, width, sigma2=SIGMA2, eps=1e-9, n_net=6, seed=0):
    """For each depth K in Ks, exact mean deep-node tr (averaged over n_net network
    realizations) and the mean-field prediction. Returns list of dicts."""
    out = []
    for K in Ks:
        ex, lam = [], []
        for s in range(n_net):
            e, lm = exact_depth_error(d, m, K, width, sigma2, eps, seed=seed + 1000 * s)
            ex.append(e); lam.append(lm)
        mf = np.mean([meanfield_depth_error(d, m, K, sigma2, seed=seed + 7 * s)
                      for s in range(n_net)])
        ex_med = float(np.median(ex))
        out.append({"K": K, "exact": ex_med, "meanfield": float(mf),
                    "ratio": ex_med / mf if mf > 0 else np.inf,
                    "lam_min": float(np.median(lam))})
    return out
