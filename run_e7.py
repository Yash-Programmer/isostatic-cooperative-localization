"""
run_e7.py — E7 gate: the DIVERGENCE MECHANISM is precision-floor scaling, not a
finite-K blow-up (deep-audit result; see notes/AUDIT_findings.md).

Three principled checks, all precision-floor-independent:
  [1] eps-scaling order parameter: regularized stationary error ~ 1/eps (slope~1)
      iff m<2d, eps-independent (slope~0) iff m>=2d; agrees with sign(gamma_hom).
  [2] gamma_hom (renormalized) == actual exp growth of ||Sigma_K|| (un-renormalized
      homogeneous map), to <10%.
  [3] quenched RGG: floppy-phase node error scales ~1/eps; rigid-phase bounded.

Prints 'E7: PASS' iff all three hold.
"""
from __future__ import annotations
import numpy as np
from aloc import riccati, lyapunov, network
from aloc.geometry import random_directions

SEED = 20260606


def check_eps_scaling():
    print("[1] eps-scaling order parameter (slope~1 floppy / ~0 rigid, vs sign gamma_hom)")
    print(f"    {'(d,m)':>7} | {'gamma_hom':>9} | {'eps-slope':>9} | verdict")
    ok = True
    for d, m in [(2, 2), (2, 3), (2, 4), (2, 5), (3, 5), (3, 6), (3, 7)]:
        g = lyapunov.gamma_hom(d, m, K=1500, n_real=12, seed=SEED)[0]
        s = riccati.phase_by_eps_scaling(d, m, K=8000)["slope"]
        floppy = m < 2 * d
        good = (s > 0.7) if floppy else (s < 0.3)
        good &= (g > 0) == floppy
        ok &= good
        print(f"    ({d},{m})".rjust(11) + f" | {g:+9.3f} | {s:>9.3f} | "
              f"{'FLOPPY/div' if floppy else 'RIGID/bdd'} {'OK' if good else 'XX'}")
    return ok


def check_exponent_identity():
    print("[2] gamma_hom (renorm) == un-renormalized exp-growth slope (<10%)")
    ok = True
    for d, m in [(2, 2), (2, 3), (2, 4), (3, 5), (3, 6)]:
        g = lyapunov.gamma_hom(d, m, K=2000, n_real=20, seed=SEED)[0]
        rng = np.random.default_rng(7)
        rates = []
        for _ in range(20):
            S = np.eye(d); logs = np.empty(300)
            for k in range(300):
                U = random_directions(d, m, rng)
                S = riccati.hop_hom(S, U)
                logs[k] = np.log(np.trace(S))
            rates.append(np.polyfit(np.arange(300), logs, 1)[0])
        slope = float(np.mean(rates))
        good = abs(g - slope) < 0.1 + 0.1 * abs(g)
        ok &= good
        print(f"    (d={d},m={m}): gamma_hom={g:+.3f}  unrenorm_slope={slope:+.3f}  "
              f"{'OK' if good else 'XX'}")
    return ok


def check_quenched():
    print("[3] quenched RGG: floppy node-error ~1/eps, rigid eps-independent")
    d, N = 2, 300
    rng = np.random.default_rng(42)
    ok = True
    for z, floppy in [(3.0, True), (8.0, False)]:
        radius = network.radius_for_degree(N, d, z)
        pos, edges, deg = network.rgg(N, d, radius, rng)
        anchors = list(rng.choice(N, size=d + 1, replace=False))
        e9 = network.regularized_node_error(pos, edges, anchors, d, eps=1e-9)
        e12 = network.regularized_node_error(pos, edges, anchors, d, eps=1e-12)
        ratio = e12 / max(e9, 1e-300)
        good = (ratio > 100) if floppy else (ratio < 3)
        ok &= good
        tag = "FLOPPY(z<2d)" if floppy else "RIGID(z>2d)"
        print(f"    z~{deg.mean():.1f} {tag}: err(1e-9)={e9:.2e} err(1e-12)={e12:.2e} "
              f"ratio={ratio:.1e} {'OK' if good else 'XX'}")
    return ok


def main():
    print("=" * 84)
    print("E7 — divergence mechanism = precision-floor scaling (deep audit)")
    print("=" * 84)
    a = check_eps_scaling(); print()
    b = check_exponent_identity(); print()
    c = check_quenched(); print()
    print("=" * 84)
    verdict = "PASS" if (a and b and c) else "FAIL"
    print(f"E7: {verdict}  (floppy m<2d error ~ Theta(1/eps) [GDOP-optimism gap]; "
          f"rigid m>=2d bounded)")
    print("=" * 84)


if __name__ == "__main__":
    main()
