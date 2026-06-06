"""
run_e8.py — E8 gate: the PHYSICAL precision floor and the Kesten tail.

Addresses two peer-review findings (notes/peer_review_v1.md):

  [1] M2 (physical floor). The audited Theta(1/eps) divergence is, physically,
      Theta(1/A) in the strength A of the WEAKEST absolute-information injection
      (a sparse anchor or weak prior), NOT in the ranging noise sigma2 (which does
      not floor the divergence). We sweep A and show the floppy stationary error
      ~ C/A (log-log slope ~1) while the rigid error is A-independent (slope ~0).

  [2] M6 (Kesten tail, measured not asserted). In the BOUNDED phase (gamma<0) the
      stationary error is heavy-tailed with index kappa solving E[M^kappa]=1, M the
      per-hop homogeneous multiplier. We compute kappa from E[M^kappa]=1 and compare
      it to the empirical upper-tail exponent of the full-map stationary error. (In
      the floppy phase gamma>0 there is no finite index: the error is divergent,
      capped only by 1/A.)

Prints 'E8: PASS' iff both hold.
"""
from __future__ import annotations
import numpy as np
from aloc import riccati, lyapunov
from aloc.geometry import random_directions

SEED = 20260606


def check_physical_floor():
    print("[1] physical floor Theta(1/A): sweep absolute-info A (slope~1 floppy / ~0 rigid)")
    print(f"    {'(d,m)':>7} | {'phase':>6} | {'med(A=1e-2)':>12} | {'med(A=1e-6)':>12} | {'slope':>6} | verdict")
    ok = True
    for d, m in [(2, 3), (2, 4), (2, 5), (3, 5), (3, 6), (3, 7)]:
        r = riccati.phase_by_anchor_scaling(d, m, K=12000, seed=SEED)
        floppy = m < 2 * d
        good = (r["slope"] > 0.7) if floppy else (r["slope"] < 0.3)
        ok &= good
        print(f"    ({d},{m})".rjust(11) + f" | {'FLOPPY' if floppy else 'RIGID':>6} | "
              f"{r['med_lo']:>12.3e} | {r['med_hi']:>12.3e} | {r['slope']:>6.3f} | "
              f"{'~1/A (gap)' if floppy else 'A-indep'} {'OK' if good else 'XX'}")
    return ok


def empirical_tail_index(d, m, K=60000, seed=SEED, q_lo=0.80, q_hi=0.995):
    """Upper-tail exponent of the bounded-phase stationary tr(Sigma): fit
    log P(tr>x) ~ -kappa log x over the [q_lo,q_hi] quantile band (A=0, sigma2=1)."""
    rng = np.random.default_rng(seed)
    S = np.eye(d)
    acc = []
    for k in range(K):
        U = random_directions(d, m, rng)
        S = riccati.hop_full(S, U, 0.0, riccati.SIGMA2)
        tr = float(np.trace(S))
        if k >= K // 5 and np.isfinite(tr):
            acc.append(tr)
    x = np.sort(np.asarray(acc))
    n = len(x)
    lo, hi = int(q_lo * n), int(q_hi * n)
    xs = x[lo:hi]
    ccdf = 1.0 - (np.arange(lo, hi) + 0.5) / n
    good = ccdf > 0
    p = np.polyfit(np.log(xs[good]), np.log(ccdf[good]), 1)
    return -float(p[0])


def check_kesten():
    print("[2] Kesten tail index: kappa from E[M^kappa]=1 vs empirical upper-tail fit (bounded phase)")
    print(f"    {'(d,m)':>7} | {'gamma':>7} | {'kappa(E[M^k]=1)':>15} | {'kappa(empirical)':>16} | verdict")
    ok = True
    # bounded (rigid) configs: finite kappa expected and should match the tail fit
    for d, m in [(2, 5), (2, 6), (3, 7)]:
        ks = lyapunov.kesten_index(d, m, K=4000, n_real=40, seed=SEED)
        ke = empirical_tail_index(d, m)
        good = ks["has_index"] and (abs(ks["kappa"] - ke) < 0.5 * max(ks["kappa"], 1.0))
        ok &= good
        print(f"    ({d},{m})".rjust(11) + f" | {ks['gamma']:>+7.3f} | {ks['kappa']:>15.3f} | "
              f"{ke:>16.3f} | {'match' if good else 'DIFFER'} {'OK' if good else 'XX'}")
    # floppy: no finite index (divergent, capped by 1/A)
    for d, m in [(2, 3), (3, 5)]:
        ks = lyapunov.kesten_index(d, m, K=4000, n_real=40, seed=SEED)
        good = not ks["has_index"]
        ok &= good
        print(f"    ({d},{m})".rjust(11) + f" | {ks['gamma']:>+7.3f} | {'inf (divergent)':>15} | "
              f"{'n/a':>16} | {'no finite index' if good else 'UNEXPECTED'} {'OK' if good else 'XX'}")
    return ok


def main():
    print("=" * 92)
    print("E8 - physical precision floor Theta(1/A) and the Kesten tail index")
    print("=" * 92)
    a = check_physical_floor(); print()
    b = check_kesten(); print()
    print("=" * 92)
    verdict = "PASS" if (a and b) else "FAIL"
    print(f"E8: {verdict}  (floppy error ~ Theta(1/A) in the absolute-info floor; "
          f"bounded phase heavy-tailed with index kappa = root of E[M^kappa]=1)")
    print("=" * 92)


if __name__ == "__main__":
    main()
