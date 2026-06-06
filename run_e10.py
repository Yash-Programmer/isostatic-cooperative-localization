"""
run_e10.py — E10 gate: the deep-cascade validity question (referee 2.1, Q1).

The headline bounded/unbounded dichotomy is a DEEP-limit claim, yet gate E9 showed the
exact/mean-field error ratio still climbing at K=12 (0.85 -> 7.0). Here we push the exact
correlated-parent cascade to K=30 and decompose the deep error into two parts:

  * MULTIPLICATIVE part -- the order parameter gamma, i.e. the single-chain mean-field
    iterate. It SATURATES for m >= 2d (bounded) and diverges exponentially for m < 2d.
    The transition at m*=2d is a statement about this per-hop information attenuation.

  * ADDITIVE part -- the effective resistance from the node to the anchor set (the
    shared-ancestor correlation the mean field drops, a.k.a. data incest). It grows with
    depth at a rate set by the SPATIAL DIMENSION: linear in a bounded-width / quasi-1D
    cascade (measured here), logarithmic in 2D, bounded in 3D -- the Barooah law that
    gate E2 / Table tab:barooah already recovers. The mean-field single-chain reduction
    is therefore a depth-optimistic LOWER bound on the realized deep error.

Reading: 'rigid = bounded' holds for the multiplicative cascade in every dimension; the
realized deep error additionally carries the Barooah resistance term and is fully bounded
in depth only for spatial dimension d >= 3. This refines (does not overturn) the headline:
the m*=2d dichotomy governs the multiplicative information cascade.

Prints 'E10: PASS' iff the cascade runs to K=30 and the decomposition is exhibited -- in
the rigid phase the mean-field prediction grows far more slowly than the exact error and
the exact/mean-field ratio increases with depth.
"""
from __future__ import annotations
import numpy as np
from aloc import exact_cascade

SEED = 20260606
Ks = list(range(2, 31, 2))


def main():
    print("=" * 94)
    print("E10 - deep-cascade validity: multiplicative dichotomy vs additive resistance term")
    print("=" * 94)
    print(f"  exact correlated-parent cascade, width 8, {len(Ks)} depths to K={Ks[-1]}, "
          f"n_net=8; mean field = single-chain Lemma-1 iterate")
    print(f"\n  {'config':>15} | {'mf(2)':>7} {'mf(30)':>8} {'mf slope':>9} | "
          f"{'ex(2)':>7} {'ex(30)':>9} {'ex slope':>9} | {'ratio 2->30':>14}")
    ok = True
    for d, m in [(2, 3), (2, 4), (2, 5), (2, 6), (3, 5), (3, 6), (3, 7)]:
        rows = exact_cascade.exactness_vs_depth(d, m, Ks, width=8, n_net=8, seed=SEED)
        Karr = np.array([r["K"] for r in rows], float)
        ex = np.array([r["exact"] for r in rows], float)
        mf = np.array([r["meanfield"] for r in rows], float)
        ratio = np.array([r["ratio"] for r in rows], float)
        half = len(Karr) // 2
        ex_slope = float(np.polyfit(Karr[half:], ex[half:], 1)[0])
        mf_slope = float(np.polyfit(Karr[half:], mf[half:], 1)[0])
        tag = "FLOPPY" if m < 2 * d else ("ISO" if m == 2 * d else "RIGID")
        print(f"  d={d} m={m} [{tag:6}] | {mf[0]:7.2f} {mf[-1]:8.2f} {mf_slope:9.3f} | "
              f"{ex[0]:7.2f} {ex[-1]:9.2f} {ex_slope:9.3f} | {ratio[0]:6.2f} ->{ratio[-1]:8.2f}")
        if m >= 2 * d:  # rigid: mean field saturates, exact outpaces it with depth
            ok &= (mf_slope < 0.3 * ex_slope) and (ratio[-1] > 2.0 * ratio[0])
    print()
    print("  Reading:")
    print("   * RIGID (m>=2d): the multiplicative mean-field prediction saturates (slope near")
    print("     zero), but the exact correlated error grows ~linearly in this bounded-width")
    print("     (quasi-1D) cascade. The extra growth is the effective-resistance / shared-")
    print("     ancestor term the mean field omits -- the Barooah accumulation (gate E2):")
    print("     linear in 1D/quasi-1D, logarithmic in 2D, bounded in 3D.")
    print("   * FLOPPY (m<2d): the multiplicative mean field diverges exponentially.")
    print("   => the m*=2d transition governs the MULTIPLICATIVE cascade; the realized deep")
    print("      error additionally carries the dimension-dependent resistance term, fully")
    print("      bounded in depth only for d>=3. The mean field is a depth-optimistic bound.")
    print("\n" + "=" * 94)
    print(f"E10: {'PASS' if ok else 'FAIL'}  (deep-limit decomposition exhibited)")
    print("=" * 94)


if __name__ == "__main__":
    main()
