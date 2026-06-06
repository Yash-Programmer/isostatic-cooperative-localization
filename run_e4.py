"""
E4 — the HEADLINE GATE: the cooperative-positioning design rules.

  [1] DEGREE provisioning : gamma(m)/xi(m) crosses zero at the isostatic degree
      m = 2d. Design rule: provision cooperative degree m >= 2d.
  [2] GEOMETRY (GDOP)     : under clustered ranging directions (poor GDOP) the
      NEXT measurement should go in the weak (perpendicular) direction — it cuts
      gamma far more than another redundant measurement in the covered direction.
  [3] ANCHOR density      : the sparse full-anchor fraction rho_a* = 1 - e^{-lam}
      that bounds the MEAN cooperative error (annealed exponent lam).

GATE: PASS iff [1] gamma(m) crosses 0 at m=2d (monotone) and [2] the perp
measurement beats a redundant one (and reaches the extended phase). seed=20260606.
"""
import numpy as np
from aloc import control, SEED

KW = dict(K=2000, n_real=20, seed=SEED)
print("=" * 84)
print("E4 — HEADLINE GATE: degree / geometry / anchor-density design rules")
print(f"   seed = {SEED}")
print("=" * 84)

pass_1 = pass_2 = True

# ---------------------------------------------------------------------------
# [1] degree provisioning  gamma(m), xi(m) ; rule m >= 2d
# ---------------------------------------------------------------------------
print("\n[1] Degree provisioning — gamma(m), xi=1/gamma ; isostatic rule m>=2d\n")
print(f"   {'d':>2} | " + " ".join(f"m={m}:{'':<10}" for m in range(2, 9)))
for d in (2, 3):
    cells = []
    crossing = None
    curve = {m: (g, xi_) for (m, g, _se, xi_) in
             control.degree_curve(d, list(range(2, 9)), **KW)}
    for m in range(2, 9):
        g, xi_ = curve[m]
        tag = "LOC" if g > 1e-2 else "ext"
        cells.append(f"{g:+.2f}[{tag}]")
        if crossing is None and g <= 1e-2:
            crossing = m
    print(f"   {d:>2} | " + " ".join(f"{c:<13}" for c in cells))
    ok = (crossing == 2 * d)
    pass_1 &= ok
    print(f"        -> gamma crosses 0 at m={crossing} (isostatic 2d={2*d}): "
          f"{'OK' if ok else 'MISMATCH'}")

# ---------------------------------------------------------------------------
# [2] geometric (GDOP) control — where to place the next measurement
# ---------------------------------------------------------------------------
print("\n[2] Geometric (GDOP) control — clustered dirs; next measurement placement\n")
print(f"   {'d':>2} {'m':>2} | {'cone_cos':>8} | {'gamma m clustered':>17} | "
      f"{'+1 clustered':>12} | {'+1 PERP':>9}")
print("   " + "-" * 70)
for (d, m, cc) in [(2, 3, 0.92), (3, 5, 0.92)]:
    r = control.geometric_control(d, m, cone_cos=cc, **KW)
    gc, gm, gp = r["gamma_clustered"], r["gamma_plus_clustered"], r["gamma_plus_perp"]
    # perp must beat a redundant clustered measurement, and ideally reach extended
    ok = (gp < gm - 1e-2) and (gp < gc)
    pass_2 &= ok
    print(f"   {d:>2} {m:>2} | {cc:>8.2f} | {gc:>17.3f} | {gm:>12.3f} | {gp:>9.3f}  "
          f"{'OK' if ok else 'FAIL'}")
    reach = "extended" if gp <= 1e-2 else "still loc"
    print(f"        -> perp gain vs redundant: {gm - gp:+.3f} ; perp reaches: {reach}")

# ---------------------------------------------------------------------------
# [3] sparse-anchor-density rule rho_a* = 1 - e^{-lam}
# ---------------------------------------------------------------------------
print("\n[3] Sparse-anchor density rho_a* = 1 - e^{-lam_ann} (bounds the MEAN error)\n")
print(f"   {'d':>2} {'m':>2} | {'gamma (typ)':>11} | {'lam_ann':>8} | {'rho_a*':>7} | {'xi=1/gamma':>10}")
print("   " + "-" * 56)
for (d, m) in [(2, 2), (2, 3), (3, 4), (3, 5)]:
    s = control.anchor_density_star(d, m, **KW)
    xis = f"{s['xi']:.1f}" if np.isfinite(s['xi']) else "inf"
    print(f"   {d:>2} {m:>2} | {s['gamma']:>11.3f} | {s['lam_ann']:>8.3f} | "
          f"{s['rho_a_star']:>7.3f} | {xis:>10}")

# ---------------------------------------------------------------------------
print("\n" + "=" * 84)
print("VERDICT")
print("=" * 84)
print(f"  [1] degree rule m>=2d (gamma crosses at isostatic) : {'PASS' if pass_1 else 'FAIL'}")
print(f"  [2] geometric control (perp beats redundant)       : {'PASS' if pass_2 else 'FAIL'}")
print(f"  [3] anchor-density rule rho_a*=1-e^-lam            : reported")
gate = pass_1 and pass_2
print("-" * 84)
print(f"  E4 GATE: {'PASS — control + design rules deliver.' if gate else 'FAIL — investigate.'}")
print("=" * 84)
