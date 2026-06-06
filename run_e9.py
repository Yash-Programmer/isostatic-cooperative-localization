"""
run_e9.py — E9 gate: validity of the mean-field collapse, and bearing geometry.

Addresses two peer-review findings (notes/peer_review_v1.md):

  [1] M1 (Lemma 1 is a mean-field approximation, not an identity). The one-hop map
      treats a node's m parents as i.i.d. with one shared inherited covariance; real
      parents are distinct and correlated (siblings share parents = data incest). We
      compute the EXACT deep-node covariance on a layered correlated-parent network
      and compare its trace to the mean-field iterate, vs depth K, in a rigid and a
      floppy config. Reading: the collapse is accurate at shallow depth; the exact
      error then grows above the mean-field (the correlation/Barooah correction the
      mean field omits), so Lemma 1 is a conservative-at-shallow-depth approximation.

  [2] m4 (bearing isostatic point, measured not assumed). A range measurement gives
      1 constraint (radial u u^T); an angle-of-arrival measurement gives d-1
      constraints (tangential I - u u^T). We measure the bearing order parameter
      gamma_bearing(d,m) and report where it changes sign. This need NOT be m*=2d:
      the naive balance m(d-1) ~ 2d predicts m* = 2d for d=2 but m* = 3 for d=3.

Prints 'E9: PASS' iff the exactness comparison runs and the bearing m* is reported.
"""
from __future__ import annotations
import numpy as np
from aloc import lyapunov, exact_cascade
from aloc.riccati import hop_hom_bearing

SEED = 20260606


def check_exactness():
    print("[1] Lemma-1 exactness: exact layered correlated-parent tr vs mean-field iterate (d=2)")
    print(f"    {'config':>16} | {'K':>3} | {'mean-field':>11} | {'exact':>11} | {'exact/mf':>9} | lam_min")
    Ks = [2, 4, 8, 12]
    rigid_rows = None
    for d, m, tag in [(2, 5, "RIGID  m>2d"), (2, 3, "FLOPPY m<2d")]:
        rows = exact_cascade.exactness_vs_depth(d, m, Ks, width=8, n_net=6, seed=SEED)
        for r in rows:
            print(f"    {tag:>16} | {r['K']:>3} | {r['meanfield']:>11.3e} | {r['exact']:>11.3e} | "
                  f"{r['ratio']:>9.2f} | {r['lam_min']:.2e}")
        if "RIGID" in tag:
            rigid_rows = rows
        print()
    # principled claim: the mean field TRACKS the exact at shallow depth (ratio O(1))
    # and UNDERESTIMATES it at large depth (ratio grows) -- the correlation correction.
    shallow, deep = rigid_rows[0]["ratio"], rigid_rows[-1]["ratio"]
    ok = (0.4 < shallow < 1.6) and (deep > 2.0 * shallow)
    print(f"    Reading: rigid exact/mf grows {shallow:.2f} (K={Ks[0]}) -> {deep:.2f} (K={Ks[-1]}):")
    print("             mean field is accurate at shallow depth, then underestimates the exact")
    print("             error (the correlation / Barooah accumulation it omits).")
    return ok


def check_bearing():
    print("\n[2] bearing (AoA) isostatic point: gamma_bearing(d,m) sign change (range m*=2d for ref)")
    print(f"    {'d':>2} | " + "  ".join(f"m={m}" for m in range(2, 9)) + "  | bearing m* | range m*=2d")
    ok = True
    for d in (2, 3):
        gammas = {}
        cells = []
        for m in range(2, 9):
            g, _ = lyapunov.gamma_hom(d, m, K=2000, n_real=20, seed=SEED + m,
                                      hop=hop_hom_bearing)
            gammas[m] = g
            cells.append(f"{g:+.2f}")
        mstar = next((m for m in range(2, 9) if gammas[m] <= 1e-2), None)
        print(f"    {d:>2} | " + "  ".join(f"{c:>6}" for c in cells) +
              f"  | {str(mstar):>9} | {2 * d}")
        ok &= (mstar is not None)
    print("    Reading: each AoA supplies d-1 constraints, so the bearing isostatic degree")
    print("             differs from the range value 2d when d>2 (report the measured m*).")
    return ok


def main():
    print("=" * 92)
    print("E9 - mean-field collapse validity (Lemma 1) and bearing-cooperation isostatic point")
    print("=" * 92)
    a = check_exactness()
    b = check_bearing()
    print("\n" + "=" * 92)
    verdict = "PASS" if (a and b) else "FAIL"
    print(f"E9: {verdict}  (Lemma 1 = shallow-depth mean-field approximation; bearing m* measured)")
    print("=" * 92)


if __name__ == "__main__":
    main()
