"""
audit_exponent.py — tie the order parameter gamma_hom to ACTUAL exponential
growth, and confirm the corrected three-part picture of the m*=2d transition.

(1) HOMOGENEOUS map (sigma2->0), UN-renormalized: tr(Sigma_K) ~ exp(gamma*K).
    Fit slope of log tr vs K and compare to gamma_hom (the renormalized order
    parameter). This is the clean 'Anderson localization length' statement:
    gamma>0 => exponential growth (localized), gamma<0 => exponential decay.

(2) FULL map (sigma2=1) TRANSIENT: before the regularizer cap, the floppy-phase
    trace grows at ~gamma_hom; confirm the early-time slope matches.

Together with audit_regularizer.py (stationary level ~ C/eps in the floppy
phase, eps-independent in the rigid phase), this is the corrected, honest
characterisation of the transition.
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aloc.geometry import random_directions
from aloc import riccati, lyapunov


def hom_unrenorm_rate(d, m, K, n_real, seed):
    """Mean slope of log tr(Sigma_K) under the UN-renormalized homogeneous map."""
    rng = np.random.default_rng(seed)
    rates = []
    for _ in range(n_real):
        S = np.eye(d)
        logs = np.empty(K)
        ok = True
        for k in range(K):
            U = random_directions(d, m, rng)
            S = riccati.hop_hom(S, U)
            tr = float(np.trace(S))
            if not np.isfinite(tr) or tr <= 0:
                ok = False
                break
            logs[k] = np.log(tr)
        if ok:
            ks = np.arange(K)
            rates.append(np.polyfit(ks, logs, 1)[0])
    rates = np.array(rates)
    return rates.mean(), rates.std(ddof=1) / np.sqrt(len(rates))


def full_transient_rate(d, m, seed, sigma2=1.0, eps=1e-30, kmax=120):
    """Early-time slope of log tr under the FULL map with a TINY regularizer, so
    the cap is far away and we see the genuine transient growth. Averaged over
    the window [5, k_stop) where k_stop is before tr nears 1/eps."""
    rng = np.random.default_rng(seed)
    S = np.eye(d)
    logs = []
    for k in range(kmax):
        U = random_directions(d, m, rng)
        vv = np.einsum("ij,ij->i", U @ S, U)
        w = 1.0 / (sigma2 + vv)
        J = (U * w[:, None]).T @ U
        S = np.linalg.inv(J + eps * np.eye(d))
        tr = float(np.trace(S))
        if not np.isfinite(tr) or tr > 1.0 / eps * 1e-3:
            break
        logs.append(np.log(tr))
    logs = np.array(logs)
    if len(logs) < 12:
        return float("nan"), len(logs)
    ks = np.arange(5, len(logs))
    return float(np.polyfit(ks, logs[5:], 1)[0]), len(logs)


def main():
    print("=" * 96)
    print("EXPONENT AUDIT: gamma_hom vs ACTUAL exp growth of the homogeneous map")
    print("=" * 96)
    configs = [(2, 2), (2, 3), (2, 4), (2, 5), (3, 5), (3, 6), (3, 7), (1, 1), (1, 2)]
    print(f"{'(d,m)':>7} | {'gamma_hom (renorm)':>20} | {'hom UN-renorm slope':>22} | "
          f"{'full-map transient':>20} | phase")
    print("-" * 96)
    for d, m in configs:
        g, gse = lyapunov.gamma_hom(d, m, K=2000, n_real=20, seed=20260606)
        hr, hse = hom_unrenorm_rate(d, m, K=400, n_real=20, seed=7)
        tr_, npts = full_transient_rate(d, m, seed=7)
        phase = "FLOPPY (div)" if g > 1e-3 else ("isostatic" if abs(g) < 1e-3 else "RIGID (bdd)")
        trs = f"{tr_:+.3f} ({npts}pt)" if np.isfinite(tr_) else "n/a"
        print(f"({d},{m})".rjust(7) + f" | {g:+10.3f} +-{gse:6.3f}    | "
              f"{hr:+10.3f} +-{hse:6.3f}      | {trs:>20} | {phase}")
    print("-" * 96)
    print("Expect: renorm gamma ~ un-renorm slope ~ full-map transient slope (all 3 agree).")
    print("        gamma>0 <=> m<2d <=> floppy/divergent;  gamma<0 <=> m>=2d <=> rigid/bounded.")
    print("=" * 96)


if __name__ == "__main__":
    main()
