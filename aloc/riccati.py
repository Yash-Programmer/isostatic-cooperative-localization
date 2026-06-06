"""
riccati.py — the one-hop EFIM / matrix-Riccati map and its fixed points.

  hop_full   : Sigma' = [A I + sum_i u_i (sigma2 + u_i^T Sigma u_i)^{-1} u_i^T]^{-1}
  hop_hom    : scale-homogeneous (sigma2->0, A=0) map; its Lyapunov exponent
               is the order parameter for the extended/localized transition.
  isotropic_fixed_point : the DETERMINISTIC CRB reference s* (exists for m>d).
  phase_by_eps_scaling  : PRINCIPLED phase detector (see below).
  stochastic_phase      : legacy threshold detector (kept for reproducibility).

What "divergence" means here (audited, audit_regularizer.py / audit_exponent.py).
The map is regularized as inv(J + eps*I) with a precision floor eps. The phase is
read off the order parameter gamma(d,m) = top Lyapunov exponent of hop_hom:

  * gamma > 0  <=>  m < 2d  (FLOPPY).  The homogeneous error grows as ||Sigma_K||
    ~ exp(gamma K); with sigma2>0 the full-map stationary error is NOT a finite-K
    blow-up but a heavy-tailed level that scales as Theta(1/eps) -- i.e. UNBOUNDED
    as the precision floor eps->0. The deterministic CRB fixed point
    s* = sigma2 d/(m-d) is finite here, so the CRB is dangerously optimistic:
    this is the 'GDOP-optimism gap'. (Special case d=1, m=1=2d-1: gamma=0 exactly,
    giving LINEAR growth -- the Barooah 1D limit.)
  * gamma <= 0 <=> m >= 2d (RIGID). The full-map error has a bounded, eps-INDEPENDENT
    stationary distribution with median Theta(s*) (~2-3x the CRB).

m* = 2d is the Maxwell isostatic threshold. The old 'tr > 1e12' test in
stochastic_phase detected the floppy phase only because 1e12 == 1/eps for the
default eps=1e-12; phase_by_eps_scaling is the precision-floor-independent detector.
"""
from __future__ import annotations
import numpy as np

SIGMA2 = 1.0


def hop_full(Sigma: np.ndarray, U: np.ndarray, A: float = 0.0,
             sigma2: float = SIGMA2, eps: float = 1e-12) -> np.ndarray:
    """Full EFIM update with ranging noise sigma2 and direct anchor info A. `eps` is
    the numerical inversion floor; it is a computational proxy for the physical
    absolute-information floor A and must be set well below A when A is the quantity
    of interest (e.g. the multi-decade A-scaling of gate E12)."""
    d = Sigma.shape[0]
    v = np.einsum("ij,ij->i", U @ Sigma, U)          # u_i^T Sigma u_i
    w = 1.0 / (sigma2 + v)
    J = A * np.eye(d) + (U * w[:, None]).T @ U
    return np.linalg.inv(J + eps * np.eye(d))


def hop_full_anchor(Sigma: np.ndarray, U: np.ndarray, Ainfo: np.ndarray,
                    sigma2: float = SIGMA2) -> np.ndarray:
    """Full EFIM update with a general anchor INFORMATION matrix Ainfo (d x d,
    PSD). Isotropic anchor A*I is the special case Ainfo = A*I; a *targeted*
    anchor along direction n is Ainfo = a * n n^T. Cost of an anchor budget is
    tr(Ainfo)."""
    d = Sigma.shape[0]
    v = np.einsum("ij,ij->i", U @ Sigma, U)
    w = 1.0 / (sigma2 + v)
    J = Ainfo + (U * w[:, None]).T @ U
    return np.linalg.inv(J + 1e-12 * np.eye(d))


def hop_hom(Sigma: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Scale-homogeneous EFIM update (sigma2 -> 0, A = 0). Degree-+1 homogeneous,
    so renormalising the trace is valid -> used for the order parameter."""
    d = Sigma.shape[0]
    v = np.einsum("ij,ij->i", U @ Sigma, U)
    v = np.maximum(v, 1e-300)
    J = (U / v[:, None]).T @ U
    w_eig, V = np.linalg.eigh(J)
    floor = (w_eig.max() * 1e-12) if w_eig.max() > 0 else 1e-12
    w_eig = np.maximum(w_eig, floor)                 # cap rank-deficiency (m<d)
    return (V * (1.0 / w_eig)) @ V.T


def isotropic_fixed_point(d: int, m: int, A: float = 0.0,
                          sigma2: float = SIGMA2) -> float:
    """Deterministic isotropic fixed point: Sigma = s I with sum u u^T = (m/d) I.
       A s^2 + (A sigma2 + m/d - 1) s - sigma2 = 0.
    Returns +inf when no positive root (under-determined, m<=d for A=0).
    For A=0:  s* = sigma2 d/(m-d)  (finite iff m>d)  -- the CRB/GDOP condition."""
    a = A
    b = A * sigma2 + m / d - 1.0
    c = -sigma2
    if abs(a) < 1e-15:
        return (-c / b) if (b > 0) else np.inf
    disc = b * b - 4 * a * c
    s = (-b + np.sqrt(disc)) / (2 * a)
    return s if s > 0 else np.inf


def _hop_eps(Sigma, U, sigma2, eps):
    d = Sigma.shape[0]
    v = np.einsum("ij,ij->i", U @ Sigma, U)
    w = 1.0 / (sigma2 + v)
    J = (U * w[:, None]).T @ U
    return np.linalg.inv(J + eps * np.eye(d))


def phase_by_eps_scaling(d: int, m: int, sigma2: float = SIGMA2,
                         eps_lo: float = 1e-9, eps_hi: float = 1e-15,
                         K: int = 30000, seed: int = 20260606,
                         burn_frac: float = 0.5) -> dict:
    """PRINCIPLED, precision-floor-independent phase detector.

    Runs the regularized full map at two precision floors eps_lo, eps_hi and
    compares the stationary median tr(Sigma):
      * FLOPPY (m<2d):  median ~ C/eps, so median scales by ~ eps_lo/eps_hi
        between the two runs -> log-ratio slope ~ 1 in (-log eps).
      * RIGID (m>=2d):  median is eps-independent -> ratio ~ 1, slope ~ 0.

    Returns dict(slope, med_lo, med_hi, bounded). 'slope' = d log10(median) /
    d log10(1/eps); ~1 => divergent (floppy), ~0 => bounded (rigid)."""
    from .geometry import random_directions

    def med(eps):
        rng = np.random.default_rng(seed)
        S = np.eye(d)
        burn = int(K * burn_frac)
        acc = []
        for k in range(K):
            U = random_directions(d, m, rng)
            S = _hop_eps(S, U, sigma2, eps)
            tr = float(np.trace(S))
            if not np.isfinite(tr):
                tr = 1.0 / eps
            if k >= burn:
                acc.append(tr)
        return float(np.median(acc))

    m_lo, m_hi = med(eps_lo), med(eps_hi)
    slope = (np.log10(m_hi) - np.log10(m_lo)) / (np.log10(1 / eps_hi) - np.log10(1 / eps_lo))
    return {"slope": float(slope), "med_lo": m_lo, "med_hi": m_hi,
            "bounded": slope < 0.5}


def stochastic_phase(d: int, m: int, A: float = 0.0, sigma2: float = SIGMA2,
                     K: int = 4000, n_real: int = 12, seed: int = 20260606,
                     thresh: float = 1e12) -> tuple[float, float]:
    """LEGACY threshold detector (kept for reproducibility of early gates).

    Returns (fraction of runs whose tr crosses `thresh`, median final trace of
    the rest). NOTE: with the default eps=1e-12 floor in hop_full, the floppy
    plateau sits at ~1/eps=1e12, so thresh=1e12 flags the floppy phase. This is
    an artifact of the precision floor, NOT a finite-K blow-up; use
    phase_by_eps_scaling for the principled, floor-independent classification."""
    from .geometry import random_directions
    rng = np.random.default_rng(seed)
    div = 0
    finals = []
    for _ in range(n_real):
        S = np.eye(d)
        tr = sigma2
        for _k in range(K):
            U = random_directions(d, m, rng)
            S = hop_full(S, U, A, sigma2)
            tr = np.trace(S)
            if not np.isfinite(tr) or tr > thresh:
                div += 1
                tr = np.inf
                break
        finals.append(tr)
    bounded = [t for t in finals if np.isfinite(t)]
    med = float(np.median(bounded)) if bounded else np.inf
    return div / n_real, med


def stationary_trace(d: int, m: int, A: float = 0.0, sigma2: float = SIGMA2,
                     K: int = 3000, n_real: int = 24, seed: int = 20260606,
                     burn_frac: float = 0.5) -> tuple[float, float]:
    """Mean (and s.e.m.) of tr(Sigma) in the stationary regime of the full map.
    Only meaningful in the extended phase; returns (inf, inf) if it diverges."""
    from .geometry import random_directions
    rng = np.random.default_rng(seed)
    burn = int(K * burn_frac)
    means = np.empty(n_real)
    for r in range(n_real):
        S = np.eye(d)
        acc = []
        for k in range(K):
            U = random_directions(d, m, rng)
            S = hop_full(S, U, A, sigma2)
            tr = np.trace(S)
            if not np.isfinite(tr) or tr > 1e12:
                return np.inf, np.inf
            if k >= burn:
                acc.append(tr)
        means[r] = np.mean(acc)
    return float(means.mean()), float(means.std(ddof=1) / np.sqrt(n_real))


# ---------------------------------------------------------------------------
# PHYSICAL precision floor: the weakest absolute-information injection A.
# The audited Theta(1/eps) law is, physically, Theta(1/A): in the floppy phase
# the stationary error is set by the strength A of the weakest direct anchor /
# prior (eq. J = A*I + cooperative info), NOT by the ranging noise sigma2 (which
# does not floor the divergence once Sigma is large). This is the deployment-
# relevant restatement of the precision floor; the numerical eps in hop_full is
# just its computational proxy.
# ---------------------------------------------------------------------------
def phase_by_anchor_scaling(d: int, m: int, sigma2: float = SIGMA2,
                            A_lo: float = 1e-2, A_hi: float = 1e-6,
                            K: int = 20000, seed: int = 20260606,
                            burn_frac: float = 0.5) -> dict:
    """PHYSICAL phase detector: sweep the absolute-information strength A and read
    the stationary median tr(Sigma) of the full map J = A*I + coop-info.

      * FLOPPY (m<2d):  median ~ C/A, so it grows by ~A_lo/A_hi between the two
        runs -> log-log slope ~ 1 in (1/A): the error is anchor/prior-limited and
        UNBOUNDED as A->0 (the physical GDOP-optimism gap, Theta(1/A)).
      * RIGID (m>=2d):  cooperative info already bounds the error, so the median
        is A-independent for small A -> slope ~ 0.

    Returns dict(slope, med_lo, med_hi, bounded). 'slope' = d log10(median) /
    d log10(1/A); ~1 => divergent (floppy), ~0 => bounded (rigid). A_lo>A_hi so
    1/A_hi>1/A_lo. Numerical eps in hop_full (1e-12) << A, so A is the floor."""
    from .geometry import random_directions

    def med(A):
        rng = np.random.default_rng(seed)
        S = np.eye(d)
        burn = int(K * burn_frac)
        acc = []
        for k in range(K):
            U = random_directions(d, m, rng)
            S = hop_full(S, U, A, sigma2)
            tr = float(np.trace(S))
            if not np.isfinite(tr):
                tr = 1.0 / A
            if k >= burn:
                acc.append(tr)
        return float(np.median(acc))

    m_lo, m_hi = med(A_lo), med(A_hi)
    slope = (np.log10(m_hi) - np.log10(m_lo)) / (np.log10(1 / A_hi) - np.log10(1 / A_lo))
    return {"slope": float(slope), "med_lo": m_lo, "med_hi": m_hi,
            "A_lo": A_lo, "A_hi": A_hi, "bounded": slope < 0.5}


def anchor_floor_curve(d: int, m: int, A_values, sigma2: float = SIGMA2,
                       K: int = 20000, seed: int = 20260606,
                       eps: float = 1e-16) -> np.ndarray:
    """Stationary median tr(Sigma) of the full map at each anchor strength A in
    A_values (for the Theta(1/A) figure and the multi-decade slope of gate E12).
    The numerical floor `eps` is kept far below the smallest A so that A, not eps,
    is the operative floor. Returns an array aligned with A_values."""
    from .geometry import random_directions
    out = np.empty(len(A_values))
    for i, A in enumerate(A_values):
        rng = np.random.default_rng(seed)
        S = np.eye(d)
        acc = []
        for k in range(K):
            U = random_directions(d, m, rng)
            S = hop_full(S, U, A, sigma2, eps)
            tr = float(np.trace(S))
            if not np.isfinite(tr):
                tr = 1.0 / A
            if k >= K // 2:
                acc.append(tr)
        out[i] = float(np.median(acc))
    return out


# ---------------------------------------------------------------------------
# Bearing / angle-of-arrival (AoA) cooperation. A range measurement contributes
# the RADIAL outer product u u^T (rank 1); an AoA measurement contributes the
# TANGENTIAL projector (I - u u^T) (rank d-1). The isostatic count therefore need
# NOT be 2d for bearing: each AoA supplies (d-1) scalar constraints, so the
# naive balance is m*(d-1) ~ 2d. We MEASURE the bearing exponent rather than
# assume it (see run_e9.py).
# ---------------------------------------------------------------------------
def hop_hom_bearing(Sigma: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Scale-homogeneous AoA EFIM update: each bearing u_i contributes the
    tangential projector (I - u_i u_i^T) inflated by the parent's tangential
    variance. Degree-+1 homogeneous, so trace-renormalisation is valid."""
    d = Sigma.shape[0]
    if d == 1:
        # no tangential direction in 1D; AoA carries no information
        return Sigma.copy()
    J = np.zeros((d, d))
    for u in U:
        P = np.eye(d) - np.outer(u, u)          # tangential projector, rank d-1
        w = float(np.trace(P @ Sigma)) / (d - 1)  # mean tangential parent variance
        w = max(w, 1e-300)
        J += P / w
    w_eig, V = np.linalg.eigh(J)
    floor = (w_eig.max() * 1e-12) if w_eig.max() > 0 else 1e-12
    w_eig = np.maximum(w_eig, floor)
    return (V * (1.0 / w_eig)) @ V.T
