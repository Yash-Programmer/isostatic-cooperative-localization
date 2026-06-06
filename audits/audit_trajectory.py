"""
audit_trajectory.py — DEEP AUDIT of the central claim.

Claim under audit: gamma_hom > 0 (Lyapunov exponent of the scale-homogeneous
map) governs the FULL finite-sigma^2 map, i.e. m < 2d => cooperative error
diverges, m >= 2d => bounded.

A background "last-50%-slope" diagnostic reported EVERY config (including the
strongly-localized (2,2), gamma_hom=+1.277) as "BOUNDED rate~0". That is
impossible if the framework is right, so we stop trusting slope estimators and
look at the RAW trajectory:

  - does log tr(Sigma_k) actually run away to the 1e290 overflow guard? (=> diverges)
  - or does it plateau at a finite level for the whole horizon? (=> bounded)

We also print the slope over an HONEST window [burn, overflow) so we can see
whether the asymptotic rate matches gamma_hom, AND we expose the bug in the
"last-50%" estimator directly (it reads the post-overflow flat tail).

No artificial cap on the value: we iterate the true map until natural overflow
(tr > 1e290) or K hops, whichever first.
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aloc import riccati, lyapunov
from aloc.geometry import random_directions

OVF = 1e290
LOG_OVF = np.log(OVF)            # ~667 in natural log


def one_trajectory(d, m, K, seed, sigma2=1.0):
    """Return (ks, log_tr) of the FULL map until natural overflow or K hops.
    log_tr is natural-log trace; ks the matching hop indices (no padding)."""
    rng = np.random.default_rng(seed)
    S = np.eye(d)
    log_tr = []
    for k in range(K):
        U = random_directions(d, m, rng)
        S = riccati.hop_full(S, U, 0.0, sigma2)
        tr = float(np.trace(S))
        if not np.isfinite(tr) or tr > OVF:
            log_tr.append(LOG_OVF)
            return np.arange(len(log_tr)), np.array(log_tr), True   # overflowed
        log_tr.append(np.log(tr))
    return np.arange(len(log_tr)), np.array(log_tr), False           # survived


def honest_slope(ks, lt):
    """Slope of log tr over [burn, end), burn = 20% in. This is the asymptotic
    exponential rate of the FULL map (matches the fixed cascade_mc estimator)."""
    n = len(lt)
    burn = max(3, n // 5)
    if n - burn < 4:
        return (lt[-1] - lt[0]) / max(n - 1, 1)
    ks2 = ks[burn:]
    return float(np.polyfit(ks2, lt[burn:], 1)[0])


def buggy_last_half_slope(ks, lt, K):
    """Reproduce the broken diagnostic: slope over the last 50% of a FIXED-K
    array where the post-overflow tail was padded flat. We emulate that padding
    by holding the overflow value to index K-1."""
    full = np.full(K, lt[-1])     # pad flat at the overflow/last value
    full[:len(lt)] = lt
    half = K // 2
    ks2 = np.arange(half, K)
    return float(np.polyfit(ks2, full[half:], 1)[0])


def main():
    print("=" * 90)
    print("DEEP AUDIT: does the FULL finite-sigma^2 map obey gamma_hom?  (sigma2=1, A=0)")
    print("=" * 90)
    configs = [
        (2, 2, "m<2d  strongly localized"),
        (2, 3, "m=2d-1 near-critical"),
        (2, 4, "m=2d   isostatic edge"),
        (2, 5, "m>2d   extended"),
        (3, 5, "m=2d-1 near-critical"),
        (3, 6, "m=2d   isostatic edge"),
    ]
    K = 500_000
    print(f"\nhorizon K={K:,}, overflow guard tr>{OVF:.0e} (natural-log {LOG_OVF:.0f})\n")
    print(f"{'(d,m)':>7} | {'gamma_hom':>9} | {'fate':>20} | {'honest slope':>12} | "
          f"{'buggy last-50%':>14} | milestones log10(tr)")
    print("-" * 130)
    for d, m, note in configs:
        g = lyapunov.gamma_hom(d, m, K=1500, n_real=15, seed=20260606)[0]
        ks, lt, overflowed = one_trajectory(d, m, K, seed=1)
        hs = honest_slope(ks, lt)
        bs = buggy_last_half_slope(ks, lt, K)
        # milestones in log10
        log10 = lt / np.log(10)
        mids = [10, 100, 1000, 10000, 100000, len(lt) - 1]
        ms = " ".join(f"k{kk}:{log10[kk]:.0f}" for kk in mids if kk < len(lt))
        if overflowed:
            fate = f"DIVERGES@k={len(lt)}"
        else:
            fate = f"survived {K//1000}k"
        print(f"({d},{m})".rjust(7) + f" | {g:+9.3f} | {fate:>20} | {hs:+12.4f} | "
              f"{bs:+14.5f} | {ms}")
    print("-" * 130)
    print("Reading: 'honest slope' should match gamma_hom in sign and (deep-phase) magnitude.")
    print("         'buggy last-50%' reads ~0 for fast divergers -> that was the false alarm.")
    print("=" * 90)


if __name__ == "__main__":
    main()
