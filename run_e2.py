"""
E2 — the CREDIBILITY GATE (three-limit recovery + the design rule).

The solid-tier paper's spine: the Lambda-framework must sit exactly atop three
independently-established results, and must produce a sharp, correct design rule.

  A. Barooah-Hespanha (extended phase) : lattice BLUE error = effective
     resistance -> 1D linear / 2D log / 3D bounded.
  B. Sinopoli (single-site, temporal)  : intermittent-injection critical
     probability gamma_c = 1 - 1/a^2.
  C. Maxwell isostatic + GDOP gap      : cooperative error a.s. bounded iff
     m >= 2d, while the deterministic CRB fixed point exists already for m > d
     -> the 'GDOP says OK, error diverges' gap d < m < 2d.
  D. Lemma-B cross-check               : gamma_hom == linearized Lyapunov.

GATE: PASS iff A, B, C all recover.  seed = 20260606.
"""
import numpy as np
from aloc import barooah, sinopoli, riccati, lyapunov, SEED

np.set_printoptions(suppress=True)
print("=" * 84)
print("E2 — CREDIBILITY GATE: three-limit recovery + isostatic design rule")
print(f"   seed = {SEED}")
print("=" * 84)

pass_A = pass_B = pass_C = True

# ---------------------------------------------------------------------------
# A. Barooah-Hespanha extended-phase scaling (exact effective resistance)
# ---------------------------------------------------------------------------
print("\n[A] Barooah recovery — lattice BLUE error vs distance (extended phase)\n")
print(f"   {'d':>2} | {'L':>4} | {'expected':>9} | {'measured':>9} | {'rate p':>7} | "
      f"{'r2_lin':>7} | {'r2_log':>7} | {'r2_sat':>7}")
print("   " + "-" * 76)
expect = {1: "linear", 2: "log", 3: "bounded"}     # p ~ 0 / -1 / -2
Ls = {1: 251, 2: 121, 3: 27}
for d in (1, 2, 3):
    c = barooah.classify_scaling(d, Ls[d])
    ok = (c["verdict"] == expect[d])
    pass_A &= ok
    print(f"   {d:>2} | {Ls[d]:>4} | {expect[d]:>9} | {c['verdict']:>9} | "
          f"{c['p']:>7.2f} | {c['r2_lin']:>7.3f} | {c['r2_log']:>7.3f} | {c['r2_sat']:>7.3f}  "
          f"{'OK' if ok else 'FAIL'}")

# ---------------------------------------------------------------------------
# B. Sinopoli single-site critical probability gamma_c = 1 - 1/a^2
# ---------------------------------------------------------------------------
print("\n[B] Sinopoli recovery — intermittent-injection critical probability\n")
print(f"   {'a':>4} | {'gamma_c=1-1/a^2':>15} | {'empirical':>10} | {'|err|':>7}")
print("   " + "-" * 48)
for a in (1.2, 1.5, 2.0, 3.0):
    gc = sinopoli.gamma_c(a)
    ge = sinopoli.empirical_gamma_c(a, grid=51, n_real=200_000, seed=SEED)
    err = abs(gc - ge)
    ok = err < 0.05            # grid resolution ~0.02
    pass_B &= ok
    print(f"   {a:>4.1f} | {gc:>15.4f} | {ge:>10.4f} | {err:>7.4f}  {'OK' if ok else 'FAIL'}")

# ---------------------------------------------------------------------------
# C. Maxwell isostatic threshold + GDOP-optimism gap
# ---------------------------------------------------------------------------
print("\n[C] Isostatic design rule — bounded iff m>=2d, but CRB fixed point exists for m>d\n")
print(f"   {'d':>2} {'m':>2} | {'2d':>3} | {'CRB s* (m>d)':>12} | {'diverge frac':>12} | {'stat tr':>10} | regime")
print("   " + "-" * 74)
gap_found = {2: False, 3: False}
edge_ok = {2: None, 3: None}
for d in (2, 3):
    first_bounded = None
    for m in range(d, 2 * d + 3):
        s = riccati.isotropic_fixed_point(d, m)
        frac, _ = riccati.stochastic_phase(d, m, K=3000, n_real=12, seed=SEED)
        st, _se = riccati.stationary_trace(d, m, K=1500, n_real=12, seed=SEED) if frac < 0.3 else (np.inf, np.inf)
        if frac < 0.3 and first_bounded is None:
            first_bounded = m
        det = f"{s:.3f}" if np.isfinite(s) else "inf"
        stt = f"{st:.3f}" if np.isfinite(st) else "inf"
        if np.isfinite(s) and frac > 0.5:
            regime = "*** GDOP-GAP (OK yet diverges) ***"
            if d < m < 2 * d:
                gap_found[d] = True
        elif frac < 0.3:
            regime = "extended (bounded)"
        else:
            regime = "under-determined / diverges"
        print(f"   {d:>2} {m:>2} | {2*d:>3} | {det:>12} | {frac:>12.2f} | {stt:>10} | {regime}")
    edge_ok[d] = (first_bounded == 2 * d)
    print(f"      -> first bounded m = {first_bounded}  (isostatic 2d = {2*d}): "
          f"{'OK' if edge_ok[d] else 'MISMATCH'}\n")
pass_C = all(edge_ok.values()) and all(gap_found.values())

# ---------------------------------------------------------------------------
# D. Lemma-B cross-check (order parameter vs linearized Lyapunov)
# ---------------------------------------------------------------------------
print("[D] Lemma-B cross-check — gamma_hom vs linearized Lyapunov\n")
print(f"   {'(d,m)':>7} | {'gamma_hom':>10} | {'lin Lyap':>9} | sign")
print("   " + "-" * 42)
for (d, m) in [(2, 2), (2, 3), (3, 4), (3, 5)]:
    g, _ = lyapunov.gamma_hom(d, m, K=2000, n_real=20, seed=SEED + d + m)
    ll = lyapunov.lyap_linearized(d, m, K=1200, seed=SEED + d + m)
    sign = "match" if np.sign(g) == np.sign(ll) else "DIFFER"
    print(f"   {str((d,m)):>7} | {g:>10.4f} | {ll:>9.4f} | {sign}")

# ---------------------------------------------------------------------------
print("\n" + "=" * 84)
print("VERDICT")
print("=" * 84)
print(f"  [A] Barooah  1D-lin/2D-log/3D-bdd : {'PASS' if pass_A else 'FAIL'}")
print(f"  [B] Sinopoli gamma_c = 1 - 1/a^2  : {'PASS' if pass_B else 'FAIL'}")
print(f"  [C] Isostatic m*=2d + GDOP gap    : {'PASS' if pass_C else 'FAIL'}")
gate = pass_A and pass_B and pass_C
print("-" * 84)
print(f"  E2 GATE: {'PASS — credibility spine stands.' if gate else 'FAIL — fix before drafting.'}")
print("=" * 84)
