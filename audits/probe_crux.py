"""
Crux probe: does the DETERMINISTIC isotropic fixed point exist for m>d
(naive GDOP/rank condition) while the STOCHASTIC error diverges until m>2d
(isostatic Lyapunov threshold)?  If yes, the d<m<=2d 'GDOP-says-OK-but-
diverges' gap is real -> the paper's sharpest design insight stands.
"""
import numpy as np

SIGMA2 = 1.0
SEED = 20260606

def random_directions(d, m, rng):
    if d == 1:
        return np.ones((m, 1))
    v = rng.standard_normal((m, d)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v

def hop_full(Sigma, U, A=0.0, sigma2=SIGMA2):
    d = Sigma.shape[0]
    v = np.einsum("ij,ij->i", U @ Sigma, U)
    w = 1.0 / (sigma2 + v)
    J = A*np.eye(d) + (U*w[:,None]).T @ U
    return np.linalg.inv(J + 1e-12*np.eye(d))

def isotropic_fixed_point(d, m, A=0.0, sigma2=SIGMA2):
    # Sigma=s I, isotropic dirs: sum u u^T = (m/d) I
    # s = 1/[A + (m/d)/(sigma2+s)]  ->  solve scalar
    # A s (sigma2+s) + (m/d) s = sigma2 + s
    # A s^2 + (A sigma2 + m/d - 1) s - sigma2 = 0
    a = A; b = A*sigma2 + m/d - 1.0; c = -sigma2
    if abs(a) < 1e-15:
        s = -c/b if b > 0 else np.inf
        return s if (b > 0 and s > 0) else np.inf
    disc = b*b - 4*a*c
    s = (-b + np.sqrt(disc))/(2*a)
    return s if s > 0 else np.inf

def stochastic_phase(d, m, A=0.0, K=4000, n_real=12, seed=SEED, thresh=1e12):
    rng = np.random.default_rng(seed)
    div = 0; final_tr = []
    for r in range(n_real):
        S = np.eye(d)
        diverged = False
        for k in range(K):
            U = random_directions(d, m, rng)
            S = hop_full(S, U, A)
            tr = np.trace(S)
            if not np.isfinite(tr) or tr > thresh:
                diverged = True; break
        div += diverged
        final_tr.append(tr if np.isfinite(tr) else np.inf)
    frac = div/n_real
    med = np.median([t for t in final_tr if np.isfinite(t)]) if any(np.isfinite(t) for t in final_tr) else np.inf
    return frac, med

print("="*86)
print("CRUX PROBE: deterministic fixed point (m>d) vs stochastic stability (m>2d?)")
print(f"  sigma2={SIGMA2}, A=0 (pure relative), seed={SEED}")
print("="*86)
print(f"\n{'d':>2} {'m':>2} | {'m>d?':>5} {'m>2d?':>6} | {'det s* (iso FP)':>16} | {'stoch diverge frac':>18} | {'stoch med tr':>12} | verdict")
print("-"*86)
for d in (2, 3):
    for m in range(d, 2*d+3):
        sstar = isotropic_fixed_point(d, m)
        frac, med = stochastic_phase(d, m)
        det = "exists" if np.isfinite(sstar) else "none"
        gtd = "yes" if m > d else "no"
        gt2d = "yes" if m > 2*d else "no"
        # verdict: the interesting gap = det exists but stochastic diverges
        if np.isfinite(sstar) and frac > 0.5:
            verdict = "*** GAP (GDOP-OK, diverges) ***"
        elif np.isfinite(sstar) and frac <= 0.5:
            verdict = "extended (both OK)"
        else:
            verdict = "no FP (under-determined)"
        sstar_str = f"{sstar:.3f}" if np.isfinite(sstar) else "inf"
        med_str = f"{med:.3f}" if np.isfinite(med) else "inf"
        print(f"{d:>2} {m:>2} | {gtd:>5} {gt2d:>6} | {sstar_str:>16} | {frac:>18.2f} | {med_str:>12} | {verdict}")
    print()
