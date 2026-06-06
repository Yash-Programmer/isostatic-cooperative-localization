"""
E1 — d=1 closed-form validation (Lemma A and the scalar ARE).

Every d=1 case has a closed form; the package maps must reproduce them to
machine / Monte-Carlo precision. This pins Lemma A (EFIM->Riccati collapse) and
the scalar continued-fraction / ARE that is the worked example in the paper.

  C1  m=1, A=0   : Sigma_k = Sigma_0 + k sigma^2          (Barooah-1D linear)
  C2  m=1, A>0   : fixed point of 1/s = 1/(s+sigma^2)+A   (scalar ARE)
  C3  m parents  : s* = sigma^2/(m-1)                     (mean-field saturation)
  C4  homogeneous: gamma_hom(1,m) = -log m                (degree-m contraction)
"""
import numpy as np
from aloc import riccati, lyapunov, SIGMA2, SEED

s2 = SIGMA2
ok_all = True
print("=" * 78)
print("E1 — d=1 closed-form validation (Lemma A + scalar ARE)")
print("=" * 78)

# C1 -- linear growth, m=1, A=0
S = np.array([[0.0]])
U = np.ones((1, 1))
for k in range(1, 201):
    S = riccati.hop_full(S, U, A=0.0, sigma2=s2)
closed = 200 * s2
err1 = abs(S[0, 0] - closed)
ok1 = err1 < 1e-4; ok_all &= ok1     # limited by the 1e-12 eigenvalue floor over 200 hops
print(f"\nC1  m=1,A=0  Sigma_200 = {S[0,0]:.6f}   closed = {closed:.6f}   |err|={err1:.2e}  {'OK' if ok1 else 'FAIL'}")

# C2 -- scalar ARE fixed point, m=1, A>0
A = 0.3
S = np.array([[0.0]])
for k in range(2000):
    S = riccati.hop_full(S, U, A=A, sigma2=s2)
# A s^2 + A s2 s - s2 = 0
disc = (A * s2) ** 2 + 4 * A * s2
sstar = (-A * s2 + np.sqrt(disc)) / (2 * A)
err2 = abs(S[0, 0] - sstar)
ok2 = err2 < 1e-9; ok_all &= ok2
print(f"C2  m=1,A={A} Sigma_inf = {S[0,0]:.6f}   ARE root = {sstar:.6f}   |err|={err2:.2e}  {'OK' if ok2 else 'FAIL'}")

# C3 -- mean-field saturation, m parents, A=0
print(f"\nC3  m parents, A=0:  s* = sigma^2/(m-1)")
print(f"     {'m':>2} | {'sim Sigma_inf':>13} | {'closed s*':>10} | {'iso_FP':>10} | |err|")
for m in (2, 3, 4, 6):
    Um = np.ones((m, 1))
    S = np.array([[0.0]])
    for k in range(4000):
        S = riccati.hop_full(S, Um, A=0.0, sigma2=s2)
    closed = s2 / (m - 1)
    isofp = riccati.isotropic_fixed_point(1, m, A=0.0, sigma2=s2)
    e = abs(S[0, 0] - closed)
    ok = e < 1e-9 and abs(isofp - closed) < 1e-9; ok_all &= ok
    print(f"     {m:>2} | {S[0,0]:>13.6f} | {closed:>10.6f} | {isofp:>10.6f} | {e:.2e}  {'OK' if ok else 'FAIL'}")

# C4 -- homogeneous-map exponent gamma_hom(1,m) = -log m
print(f"\nC4  homogeneous gamma_hom(1,m) = -log m")
print(f"     {'m':>2} | {'gamma_hom':>10} | {'-log m':>10} | |err|")
for m in (2, 3, 5):
    g, se = lyapunov.gamma_hom(1, m, K=1500, n_real=10, seed=SEED + m)
    closed = -np.log(m)
    e = abs(g - closed)
    ok = e < 1e-6; ok_all &= ok        # deterministic in 1D -> exact
    print(f"     {m:>2} | {g:>10.6f} | {closed:>10.6f} | {e:.2e}  {'OK' if ok else 'FAIL'}")

print("\n" + "=" * 78)
print(f"E1: {'PASS — all d=1 closed forms reproduced.' if ok_all else 'FAIL — discrepancy.'}")
print("=" * 78)
