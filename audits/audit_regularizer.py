"""
audit_regularizer.py — is the floppy-phase 'plateau' physics or finite precision?

hop_full returns inv(J + eps*I) with eps=1e-12. When the network is floppy
(m<2d) J has a near-zero eigenvalue, so the inverse is capped at ~1/eps. The
raw-trajectory audit saw every floppy config sit at tr~1e12 == 1/eps.

DECISIVE TEST: sweep eps.
  - If the floppy-phase plateau scales as 1/eps (1e-9 -> ~1e9, 1e-15 -> ~1e15),
    the error is regularizer-limited => the TRUE (eps->0) map DIVERGES for m<2d.
  - If the rigid-phase (m>=2d) level is eps-INDEPENDENT and O(1), that phase is
    genuinely BOUNDED.
That restores a real bounded/divergent transition at m=2d -- the only thing that
changes is honesty about *how* we detect it (regularizer scaling, not a 1e12
threshold).

We also report the deterministic CRB fixed point s* = sigma2 d/(m-d) for contrast.
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aloc.geometry import random_directions
from aloc import riccati


def hop_eps(Sigma, U, sigma2, eps):
    """hop_full with an explicit regularizer eps (no anchor)."""
    d = Sigma.shape[0]
    v = np.einsum("ij,ij->i", U @ Sigma, U)
    w = 1.0 / (sigma2 + v)
    J = (U * w[:, None]).T @ U
    return np.linalg.inv(J + eps * np.eye(d))


def plateau_level(d, m, eps, K=40000, seed=1, sigma2=1.0, burn_frac=0.5):
    """Median tr over the second half of a long run with regularizer eps."""
    rng = np.random.default_rng(seed)
    S = np.eye(d)
    burn = int(K * burn_frac)
    acc = []
    capped = 0
    for k in range(K):
        U = random_directions(d, m, rng)
        S = hop_eps(S, U, sigma2, eps)
        tr = float(np.trace(S))
        if not np.isfinite(tr):
            tr = 1.0 / eps
        if k >= burn:
            acc.append(tr)
    acc = np.array(acc)
    return np.median(acc), np.percentile(acc, 90), acc.max()


def main():
    print("=" * 100)
    print("REGULARIZER AUDIT: does the floppy-phase error track 1/eps (=> truly divergent)?")
    print("sigma2=1, K=40000, median/p90/max of tr over 2nd half")
    print("=" * 100)
    epss = [1e-9, 1e-12, 1e-15]
    configs = [
        (2, 2, "m=d   under-determined"),
        (2, 3, "m=2d-1 floppy"),
        (2, 4, "m=2d   isostatic"),
        (2, 5, "m>2d   rigid"),
        (3, 5, "m=2d-1 floppy"),
        (3, 6, "m=2d   isostatic"),
        (3, 7, "m>2d   rigid"),
    ]
    for d, m, note in configs:
        sstar = riccati.isotropic_fixed_point(d, m, 0.0, 1.0)
        sstar_s = f"{sstar:.2f}" if np.isfinite(sstar) else "inf"
        print(f"\n(d={d}, m={m})  {note}   CRB s*={sstar_s}  (tr s* = {d*sstar:.2f}" if np.isfinite(sstar)
              else f"\n(d={d}, m={m})  {note}   CRB s*=inf")
        print(f"   {'eps':>8} | {'median tr':>14} | {'p90 tr':>14} | {'max tr':>14} | {'median*eps':>12}")
        for eps in epss:
            med, p90, mx = plateau_level(d, m, eps)
            print(f"   {eps:>8.0e} | {med:>14.3e} | {p90:>14.3e} | {mx:>14.3e} | {med*eps:>12.3e}")
    print("\n" + "=" * 100)
    print("Reading: floppy (m<2d) median*eps ~ const  => median ~ C/eps => DIVERGES as eps->0.")
    print("         rigid  (m>=2d) median ~ O(s*), eps-independent => genuinely BOUNDED.")
    print("=" * 100)


if __name__ == "__main__":
    main()
