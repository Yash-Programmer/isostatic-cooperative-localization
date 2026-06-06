"""
E0 — the kill-gate for "Anderson Localization of Cooperative Position Estimates".

Decisive question:
  Does cooperative-localization error grow EXPONENTIALLY in cascade depth
  (order parameter gamma > 0  ==  a genuine Anderson "localized" phase),
  or only POLYNOMIALLY (gamma = 0  ==  Barooah-Hespanha dimension scaling)?

Model (layered cooperative cascade, mean-field / homogeneous-layer).
  A node localizes itself in R^d from m range measurements to parents in the
  previous layer, each carrying covariance Sigma. Range i contributes Fisher
  information along its unit radial direction u_i, degraded by the parent
  variance along that direction:

      full:  J = A*I + sum_i u_i (sigma2 + u_i^T Sigma u_i)^{-1} u_i^T ,  Sigma_new = J^{-1}
      hom :  J =       sum_i u_i (        u_i^T Sigma u_i)^{-1} u_i^T ,  Sigma_new = J^{-1}

  u_i = random unit directions = the geometric (GDOP) disorder.

Order parameter.
  The asymptotic multiplicative growth rate of the FULL dynamics in the
  divergent phase equals the Lyapunov exponent of the SCALE-HOMOGENEOUS map
  (sigma2 -> 0). gamma is measured on the homogeneous map by renormalized
  iteration (valid because F_hom is degree-+1 homogeneous):

      gamma = lim_K (1/K) sum_k log tr F_hom(Sigma_hat_{k-1}) ,  tr Sigma_hat = 1

  gamma > 0 : exponential error growth      -> LOCALIZED (Anderson, beyond Barooah)
  gamma <=0 : sub-exponential                -> EXTENDED / Barooah-polynomial

  (Using the full map with renormalization is INVALID: the additive sigma2 is
   not scale-homogeneous and spuriously inflates gamma -- it made d=1,m=1 look
   exponential when it is really additive/linear. That bug is fixed here.)

Pure NumPy, CPU, fixed seeds, reproducible.
"""
from __future__ import annotations
import numpy as np

SIGMA2 = 1.0
SEED = 20260606


# ---------------------------------------------------------------------------
# directions (the disorder) and the two hop maps (vectorized)
# ---------------------------------------------------------------------------
def random_directions(d: int, m: int, rng: np.random.Generator) -> np.ndarray:
    if d == 1:
        return np.ones((m, 1))
    v = rng.standard_normal((m, d))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def hop_hom(Sigma: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Scale-homogeneous EFIM update (sigma2->0, A=0). Vectorized."""
    d = Sigma.shape[0]
    v = np.einsum("ij,ij->i", U @ Sigma, U)          # u_i^T Sigma u_i
    v = np.maximum(v, 1e-300)
    J = (U / v[:, None]).T @ U                        # sum_i u_i u_i^T / v_i
    w_eig, V = np.linalg.eigh(J)
    floor = (w_eig.max() * 1e-12) if w_eig.max() > 0 else 1e-12
    w_eig = np.maximum(w_eig, floor)                  # cap condition (m<d rank-deficient)
    return (V * (1.0 / w_eig)) @ V.T


def hop_full(Sigma: np.ndarray, U: np.ndarray, A: float) -> np.ndarray:
    """Full EFIM update with ranging noise sigma2 and anchor injection A."""
    d = Sigma.shape[0]
    v = np.einsum("ij,ij->i", U @ Sigma, U)
    w = 1.0 / (SIGMA2 + v)
    J = A * np.eye(d) + (U * w[:, None]).T @ U
    return np.linalg.inv(J + 1e-12 * np.eye(d))


# ---------------------------------------------------------------------------
# order parameter gamma (homogeneous map, renormalized iteration)
# ---------------------------------------------------------------------------
def gamma_hom(d: int, m: int, K: int, n_real: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    burn = K // 5
    g = np.empty(n_real)
    for r in range(n_real):
        S = np.eye(d) / d                       # tr = 1
        inc = np.empty(K)
        for k in range(K):
            U = random_directions(d, m, rng)
            Snew = hop_hom(S, U)
            t = np.trace(Snew)
            inc[k] = np.log(t)
            S = Snew / t
        g[r] = inc[burn:].mean()
    return float(g.mean()), float(g.std(ddof=1) / np.sqrt(n_real))


# ---------------------------------------------------------------------------
# linearized-map Lyapunov (Lemma-B cross-check), homogeneous base trajectory
# ---------------------------------------------------------------------------
def _sym_basis(d: int) -> np.ndarray:
    mats = []
    for i in range(d):
        E = np.zeros((d, d)); E[i, i] = 1.0; mats.append(E)
    for i in range(d):
        for j in range(i + 1, d):
            E = np.zeros((d, d)); E[i, j] = E[j, i] = 1 / np.sqrt(2.0); mats.append(E)
    return np.stack(mats)


def lyap_linearized(d: int, m: int, K: int, seed: int, qr_every: int = 5) -> float:
    rng = np.random.default_rng(seed)
    basis = _sym_basis(d); p = basis.shape[0]; eps = 1e-6
    S = np.eye(d) / d; Q = np.eye(p); acc = 0.0; cnt = 0; burn = K // 5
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


# ---------------------------------------------------------------------------
# phase of the FULL dynamics (does tr Sigma stay bounded?) for the transition
# ---------------------------------------------------------------------------
def full_phase(d: int, m: int, A: float, K: int, seed: int,
               thresh: float = 1e10) -> tuple[str, float]:
    rng = np.random.default_rng(seed)
    S = np.eye(d)
    for k in range(K):
        U = random_directions(d, m, rng)
        S = hop_full(S, U, A)
        tr = np.trace(S)
        if tr > thresh:
            return "LOCALIZED (diverges)", float(np.log(tr) / (k + 1))
        if not np.isfinite(tr):
            return "LOCALIZED (diverges)", float("inf")
    return "extended (bounded)", float(np.trace(S))


# ---------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("E0 (corrected) — exponential error growth in cooperative cascades?")
    print(f"   order parameter gamma on the SCALE-HOMOGENEOUS map; seed={SEED}")
    print("=" * 78)

    K, n_real = 3000, 30

    print("\n[Sweep 1] gamma(d, m)   (gamma>0 => Anderson LOCALIZED; sanity: d=1,m=1 -> ~0)\n")
    head = f"{'d':>3} | " + " | ".join(f"{'m='+str(m):>14}" for m in (1, 2, 3, 4, 5))
    print(head); print("-" * len(head))
    res = {}
    for d in (1, 2, 3):
        cells = []
        for m in (1, 2, 3, 4, 5):
            g, sem = gamma_hom(d, m, K, n_real, SEED + 100 * d + m)
            res[(d, m)] = (g, sem)
            tag = "LOC" if (g > 3 * sem and g > 1e-3) else ("ext" if g < -1e-3 else "marg")
            cells.append(f"{g:+.3f}+-{sem:.3f}[{tag}]")
        print(f"{d:>3} | " + " | ".join(f"{c:>14}" for c in cells))

    print("\n[Sweep 2] Lemma-B check: gamma (trace) vs linearized-Jacobian Lyapunov\n")
    print(f"{'(d,m)':>8} | {'gamma':>12} | {'lin Lyap':>12} | sign-match")
    print("-" * 52)
    for (d, m) in [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4)]:
        g, sem = res[(d, m)]
        lin = lyap_linearized(d, m, 1500, SEED + 7 * d + m)
        sm = "yes" if (np.sign(g) == np.sign(lin) or abs(g) < 2 * sem) else "DIFFER"
        print(f"{str((d,m)):>8} | {g:>+12.4f} | {lin:>+12.4f} | {sm}")

    print("\n[Sweep 3] transition by node degree m at fixed d (the disorder axis)\n")
    print("  per dimension: smallest m with gamma<=0 (extended) = the 'mobility edge' m*")
    for d in (1, 2, 3):
        mstar = None
        for m in (1, 2, 3, 4, 5, 6):
            g, sem = res.get((d, m), gamma_hom(d, m, K, n_real, SEED + 100 * d + m))
            res[(d, m)] = (g, sem)
            if g <= 3 * sem or g <= 1e-3:
                mstar = m; break
        print(f"   d={d}: extended for m >= {mstar}   (localized below)")

    print("\n[Sweep 4] anchor injection opens the extended phase at a localized (d,m)\n")
    # pick a localized case from Sweep 1
    loc = [(d, m) for (d, m), (g, s) in res.items() if g > 3 * s and g > 1e-3 and m >= d]
    if loc:
        d0, m0 = sorted(loc)[0]
        print(f"   base localized case (d={d0}, m={m0}); sweep anchor A:")
        print(f"   {'A':>7} | phase")
        for A in (0.0, 0.01, 0.05, 0.2, 1.0):
            ph, val = full_phase(d0, m0, A, 2000, SEED + 555 + int(A * 1000))
            print(f"   {A:>7.3f} | {ph}")
    else:
        print("   (no non-degenerate localized case found)")

    # ---- verdict ----
    print("\n" + "=" * 78); print("VERDICT"); print("=" * 78)
    g11 = res[(1, 1)][0]
    sane = abs(g11) < 0.05
    print(f"sanity: gamma(d=1,m=1) = {g11:+.4f}  (must be ~0 / Barooah-linear): "
          f"{'OK' if sane else 'BUG — estimator still wrong'}")
    loc_nondeg = [(d, m) for (d, m), (g, s) in res.items()
                  if g > 3 * s and g > 1e-3 and m >= d]
    print(f"non-degenerate LOCALIZED (gamma>0, m>=d): {sorted(loc_nondeg)}")
    dge2 = [c for c in loc_nondeg if c[0] >= 2]
    if sane and dge2:
        print("\n  -> PASS: a genuine exponential (Anderson) localized phase exists for")
        print("     low-degree cooperative cascades in d>=2, BEYOND Barooah polynomial.")
        print("     Degree m (geometry/GDOP) is the disorder axis; a mobility edge m* exists.")
        print("  GATE: PASS  (full thesis viable).")
    elif sane:
        print("\n  -> RE-SCOPE/KILL: no non-degenerate exponential phase; sub-exponential")
        print("     everywhere (>=Barooah). Anderson 'localized phase' absent in d>=2.")
        print("  GATE: FAIL for the localized-phase headline.")
    else:
        print("\n  -> estimator still wrong; do not trust the verdict.")
    print("=" * 78)


if __name__ == "__main__":
    main()
