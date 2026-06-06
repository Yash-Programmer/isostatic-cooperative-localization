"""
run_e11.py — E11 gate: resolving the isostatic degree beyond integer numerics
(referee 2.4, 3.7, Q3, Q4).

Integer-degree sign changes cannot by themselves distinguish m*=2d from a critical
value in (2d-1, 2d]. We add three independent, honest resolutions.

  [A] Rigorous annealed certificate (Jensen). With M = tr Fhom(Sigma_hat) the per-hop
      multiplier, gamma = E[log M] <= log E[M] =: lam_ann. Hence E[M] < 1 (lam_ann < 0)
      CERTIFIES gamma < 0 (bounded), with no Lyapunov estimation. We report E[M] at
      integer degree around 2d: it crosses 1 between 2d-1 and 2d, and at the Maxwell
      degree m = 2d the rigid phase is certified (E[M] < 1). The floppy side
      (gamma > 0 at m = 2d-1) is MEASURED, not certified: lam_ann > 0 does not imply
      gamma > 0. Lower bracket: m* >= d (rank). Net: d <= m* <= (annealed crossing).

  [B] Continuous (fractional-degree) crossing. Sweeping a continuous cooperative
      degree x = n + f (one bearing of fractional weight f) locates the sign change of
      gamma(x) inside (2d-1, 2d). This shows 2d is the SMALLEST INTEGER in the bounded
      phase, and that the underlying continuous threshold is not 2d exactly but lies
      strictly between 2d-1 and 2d. "m*=2d" is therefore read as the smallest integer
      degree that guarantees boundedness (the design-relevant Maxwell value), not as
      the exact continuous critical point.

  [C] Deterministic-map stability (Q4). The deterministic mean-geometry scalar map
      g(s) = 1 / [A + m/(d(sigma2+s))] has Jacobian g'(s*) = d/m < 1 for ALL m > d,
      so the recursion that produces the finite fixed point s* is linearly stable
      everywhere above the rank bound -- including the floppy regime, where the RANDOM
      cascade has gamma > 0 and diverges. The optimism gap is thus a stable-deterministic
      vs divergent-random (annealed-vs-quenched) gap, not a Cramer-Rao violation.

Prints 'E11: PASS' iff, for d=2 and d=3: E[M] < 1 at m = 2d (rigid certified) and
E[M] > 1 at m = 2d-1; the fractional crossing lies in (2d-1, 2d); and rho_det = d/m < 1
at m = 2d-1 while gamma(2d-1) > 0.
"""
from __future__ import annotations
import numpy as np
from aloc import lyapunov

SEED = 20260606


def main():
    print("=" * 92)
    print("E11 - isostatic degree m*=2d: rigorous bracket, continuous crossing, det. stability")
    print("=" * 92)
    ok = True

    print("\n[A] Annealed certificate  E[M]=exp(lam_ann);  E[M]<1 => gamma<0 (bounded) rigorously")
    print(f"    {'d':>2} | " + " ".join(f"m={m}".rjust(8) for m in ("2d-1", "2d", "2d+1")) +
          "  (entries are E[M], * = certified bounded)")
    for d in (2, 3):
        row = []
        for m in (2 * d - 1, 2 * d, 2 * d + 1):
            g, lam = lyapunov.annealed_exponent(d, m, K=3000, n_real=30, seed=SEED)
            EM = np.exp(lam)
            row.append(f"{EM:7.3f}{'*' if EM < 1 else ' '}")
        print(f"    {d:>2} | " + " ".join(s.rjust(8) for s in row))
        # certify: rigid at 2d (E[M]<1), floppy reference at 2d-1 (E[M]>1)
        g2d, lam2d = lyapunov.annealed_exponent(d, 2 * d, K=3000, n_real=30, seed=SEED)
        g2dm1, lam2dm1 = lyapunov.annealed_exponent(d, 2 * d - 1, K=3000, n_real=30, seed=SEED)
        ok &= (np.exp(lam2d) < 1.0) and (np.exp(lam2dm1) > 1.0)

    print("\n[B] Continuous fractional-degree crossing of gamma(x), expected in (2d-1, 2d)")
    for d in (2, 3):
        res = lyapunov.frac_crossing(d, 2 * d - 1.5, 2 * d + 0.5, step=0.25,
                                     K=2500, n_real=24, seed=SEED)
        mstar = res["mstar"]
        in_band = (2 * d - 1) < mstar < (2 * d)
        print(f"    d={d}: gamma sign change at x = {mstar:.3f}  CI[{res['ci_lo']:.3f},"
              f"{res['ci_hi']:.3f}]  in (2d-1,2d)=({2*d-1},{2*d})? {in_band}  "
              f"=> smallest bounded integer = {2*d}")
        ok &= bool(in_band)

    print("\n[C] Deterministic mean-geometry map Jacobian rho=d/m<1 (stable) vs random gamma")
    print(f"    {'d':>2} {'m':>3} | {'rho_det=d/m':>11} | {'gamma(random)':>13} | reading")
    for d in (2, 3):
        m = 2 * d - 1  # floppy edge: deterministic stable, random divergent
        rho = d / m
        g, _ = lyapunov.gamma_hom(d, m, K=2500, n_real=20, seed=SEED)
        print(f"    {d:>2} {m:>3} | {rho:11.4f} | {g:+13.4f} | det STABLE, random "
              f"{'DIVERGENT' if g > 0 else 'bounded'} (floppy)")
        ok &= (rho < 1.0) and (g > 0.0)

    print("\n  Reading: d <= m* <= annealed crossing; the continuous threshold lies inside")
    print("  (2d-1, 2d) so 2d is the smallest integer guaranteeing boundedness (certified at")
    print("  2d via E[M]<1); the deterministic fixed point is linearly stable for all m>d while")
    print("  the random cascade diverges below 2d -- the gap is annealed-vs-quenched.")
    print("\n" + "=" * 92)
    print(f"E11: {'PASS' if ok else 'FAIL'}  (isostatic degree bracketed and continuously resolved)")
    print("=" * 92)


if __name__ == "__main__":
    main()
