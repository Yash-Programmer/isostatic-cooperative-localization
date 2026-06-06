"""
tests/test_aloc.py — closed-form / known-limit regression tests (R-AoII protocol).

Each test pins a result against a closed form or an independently-known value, to
CI / machine precision. Runs under pytest, or standalone: `python tests/test_aloc.py`.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aloc import riccati, lyapunov, barooah, sinopoli, exact_cascade
from aloc.riccati import hop_hom_bearing


def test_d1_linear_growth():
    """d=1,m=1,A=0: Sigma_k = Sigma_0 + k sigma^2 (Barooah-1D linear)."""
    S = np.array([[0.0]]); U = np.ones((1, 1))
    for _ in range(100):
        S = riccati.hop_full(S, U, A=0.0, sigma2=1.0)
    assert abs(S[0, 0] - 100.0) < 1e-4


def test_d1_scalar_are():
    """d=1,m=1,A>0: converges to the scalar ARE root."""
    A = 0.3; S = np.array([[0.0]]); U = np.ones((1, 1))
    for _ in range(2000):
        S = riccati.hop_full(S, U, A=A, sigma2=1.0)
    sstar = (-A + np.sqrt(A * A + 4 * A)) / (2 * A)
    assert abs(S[0, 0] - sstar) < 1e-8


def test_meanfield_saturation():
    """d=1, m parents: isotropic fixed point s* = sigma^2/(m-1)."""
    for m in (2, 3, 4, 6):
        assert abs(riccati.isotropic_fixed_point(1, m, 0.0, 1.0) - 1.0 / (m - 1)) < 1e-12


def test_gamma_hom_log_m():
    """Homogeneous exponent gamma_hom(1,m) = -log m (deterministic in 1D)."""
    for m in (2, 3, 5):
        g, _ = lyapunov.gamma_hom(1, m, K=1000, n_real=5, seed=1)
        assert abs(g + np.log(m)) < 1e-6


def test_lemma_b_crosscheck():
    """gamma_hom and the linearized Lyapunov agree in sign and magnitude."""
    g, _ = lyapunov.gamma_hom(2, 2, K=1500, n_real=12, seed=3)
    ll = lyapunov.lyap_linearized(2, 2, K=1000, seed=3)
    assert g > 0 and ll > 0 and abs(g - ll) < 0.15


def test_isostatic_edge():
    """Legacy threshold detector: floppy plateau (~1/eps_default=1e12) crosses the
    1e12 mark iff m < 2d, so first-bounded m = 2d. (Equivalent to eps-scaling
    because thresh == 1/eps_default; see test_isostatic_edge_eps_scaling.)"""
    for d in (2, 3):
        first = None
        for m in range(d, 2 * d + 2):
            f, _ = riccati.stochastic_phase(d, m, K=2000, n_real=8, seed=7)
            if f < 0.3 and first is None:
                first = m
        assert first == 2 * d


def test_isostatic_edge_eps_scaling():
    """PRINCIPLED, precision-floor-independent transition: the regularized
    stationary error scales as 1/eps (slope ~1) iff m < 2d (floppy/divergent),
    and is eps-independent (slope ~0) iff m >= 2d (rigid/bounded). First rigid
    m = 2d. This is the honest order parameter (no magic 1e12)."""
    for d in (2, 3):
        slopes = {m: riccati.phase_by_eps_scaling(d, m, K=8000)["slope"]
                  for m in range(d + 1, 2 * d + 2)}
        for m, s in slopes.items():
            if m < 2 * d:
                assert s > 0.7, f"(d={d},m={m}) should diverge (slope~1), got {s:.2f}"
            else:
                assert s < 0.3, f"(d={d},m={m}) should be bounded (slope~0), got {s:.2f}"


def test_barooah_scaling():
    """Lattice effective resistance: 1D linear / 2D log / 3D bounded."""
    assert barooah.classify_scaling(1, 151)["verdict"] == "linear"
    assert barooah.classify_scaling(2, 81)["verdict"] == "log"
    assert barooah.classify_scaling(3, 21)["verdict"] == "bounded"


def test_sinopoli_gamma_c():
    """Single-site intermittent injection: gamma_c = 1 - 1/a^2."""
    for a in (1.5, 2.0):
        ge = sinopoli.empirical_gamma_c(a, grid=41, n_real=100_000, seed=5)
        assert abs(ge - sinopoli.gamma_c(a)) < 0.05


def test_physical_floor_A_scaling():
    """Physical floor: floppy stationary error ~ C/A (slope ~1 in 1/A); rigid is
    A-independent (slope ~0). The Theta(1/A) restatement of the GDOP-optimism gap."""
    s_floppy = riccati.phase_by_anchor_scaling(2, 3, K=6000)["slope"]
    s_rigid = riccati.phase_by_anchor_scaling(2, 5, K=6000)["slope"]
    assert s_floppy > 0.7, f"floppy (2,3) should scale ~1/A, slope={s_floppy:.2f}"
    assert s_rigid < 0.3, f"rigid (2,5) should be A-independent, slope={s_rigid:.2f}"


def test_kesten_index():
    """Bounded phase (gamma<0) has a finite Kesten tail index (root of E[M^k]=1);
    floppy phase (gamma>0) has none (divergent)."""
    rigid = lyapunov.kesten_index(2, 5, K=2000, n_real=20, seed=1)
    floppy = lyapunov.kesten_index(2, 3, K=2000, n_real=20, seed=1)
    assert rigid["has_index"] and 1.0 < rigid["kappa"] < 8.0
    assert not floppy["has_index"]


def test_bearing_isostatic_differs():
    """AoA (bearing) cooperation: each measurement gives d-1 constraints, so the
    bearing isostatic degree is NOT 2d for d=3. We check d=3 is already bounded at
    m=3 (below the range value 2d=6), and d=2 floppy at m=3."""
    g_b33, _ = lyapunov.gamma_hom(3, 3, K=1200, n_real=10, seed=2, hop=hop_hom_bearing)
    g_b23, _ = lyapunov.gamma_hom(2, 3, K=1200, n_real=10, seed=2, hop=hop_hom_bearing)
    assert g_b33 < 0.0, f"bearing d=3,m=3 should be bounded, gamma={g_b33:.3f}"
    assert g_b23 > 0.0, f"bearing d=2,m=3 should be floppy, gamma={g_b23:.3f}"


def test_annealed_certifies_rigid():
    """Jensen: lam_ann = log E[M] >= gamma = E[log M]. Hence E[M] < 1 certifies the
    bounded (gamma<0) phase. At the Maxwell degree m=2d, E[M] < 1 (rigid certified);
    at m=2d-1, E[M] > 1 (floppy, only measured)."""
    for d in (2, 3):
        g2d, lam2d = lyapunov.annealed_exponent(d, 2 * d, K=1500, n_real=16, seed=1)
        g, lam = lyapunov.annealed_exponent(d, 2 * d - 1, K=1500, n_real=16, seed=1)
        assert lam2d >= g2d - 1e-6, "Jensen bound violated"
        assert np.exp(lam2d) < 1.0, f"E[M] at m=2d should certify bounded (d={d})"
        assert np.exp(lam) > 1.0, f"E[M] at m=2d-1 should exceed 1 (d={d})"


def test_continuous_crossing_brackets_2d():
    """The fractional-degree scale exponent gamma(x) changes sign INSIDE (2d-1, 2d),
    so 2d is the smallest integer in the bounded phase (the Maxwell value), not the
    exact continuous critical point."""
    for d in (2, 3):
        res = lyapunov.frac_crossing(d, 2 * d - 1.5, 2 * d + 0.5, step=0.5,
                                     K=1500, n_real=12, seed=2)
        assert 2 * d - 1 < res["mstar"] < 2 * d, \
            f"d={d}: crossing {res['mstar']:.2f} not in (2d-1,2d)"


def test_deep_cascade_meanfield_optimistic():
    """Deep-limit decomposition: in the rigid phase the single-chain mean field
    saturates (multiplicative cascade bounded) while the exact correlated error grows
    with depth, so the exact/mean-field ratio increases (the omitted resistance term)."""
    rows = exact_cascade.exactness_vs_depth(2, 5, [2, 12], width=6, n_net=4, seed=3)
    shallow, deep = rows[0], rows[1]
    assert deep["exact"] > 2.0 * shallow["exact"], "exact error should grow with depth"
    assert deep["ratio"] > shallow["ratio"], "mean field should grow optimistic with depth"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    npass = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); npass += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{npass}/{len(tests)} tests passed")
    sys.exit(0 if npass == len(tests) else 1)
