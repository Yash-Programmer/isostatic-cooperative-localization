"""
figures.py — regenerate the paper figures from the validated aloc library.
All data are computed at fixed seeds; figures are written to figures/*.pdf.
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
    "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "lines.linewidth": 1.6, "lines.markersize": 5,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
})

from aloc import lyapunov, barooah, network, control, sinopoli, riccati, exact_cascade, SEED
from aloc.geometry import random_directions

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIGDIR, exist_ok=True)
KW = dict(K=1500, n_real=15, seed=SEED)


def _riccati_median_tr(d, m, eps, K=20000, seed=SEED):
    """Median stationary tr(Sigma) of the eps-regularized full map (for the
    Theta(1/eps) divergence figure)."""
    rng = np.random.default_rng(seed)
    S = np.eye(d)
    acc = []
    for k in range(K):
        U = random_directions(d, m, rng)
        S = riccati._hop_eps(S, U, riccati.SIGMA2, eps)
        tr = float(np.trace(S))
        if not np.isfinite(tr):
            tr = 1.0 / eps
        if k >= K // 2:
            acc.append(tr)
    return float(np.median(acc))


def fig_divergence():
    """Fig: the floppy phase truly diverges (Theta(1/eps)), the rigid phase is
    bounded (eps-independent) — the honest order parameter, no magic threshold.
    Left: Riccati median tr vs 1/eps (slope 1 floppy, slope 0 rigid).
    Right: quenched-network median node error collapses ~10 decades at z=2d."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    epss = np.array([1e-6, 1e-8, 1e-10, 1e-12, 1e-14])
    for d, m, mk, lab in [(2, 3, "o-", r"$m=3<2d$ floppy"),
                          (2, 4, "s-", r"$m=4=2d$ isostatic"),
                          (2, 5, "^-", r"$m=5>2d$ rigid")]:
        meds = [_riccati_median_tr(d, m, e) for e in epss]
        ax1.loglog(1.0 / epss, meds, mk, ms=4, label=lab)
    ax1.loglog(1.0 / epss, 0.03 / epss, "k:", lw=0.8, label=r"slope 1 ($\propto1/\epsilon$)")
    ax1.set_xlabel(r"precision floor $1/\epsilon$"); ax1.set_ylabel(r"median tr$\,\Sigma_\infty$")
    ax1.set_title("floppy diverges, rigid bounded"); ax1.legend(fontsize=7)

    d, N = 2, 300
    zs = [2.5, 3, 3.5, 4, 4.5, 5, 6, 8, 10]
    rng = np.random.default_rng(SEED + d)
    za, err = [], []
    for z in zs:
        radius = network.radius_for_degree(N, d, z)
        e_, zz = [], []
        for _ in range(8):
            pos, edges, deg = network.rgg(N, d, radius, rng)
            anchors = list(rng.choice(N, size=d + 1, replace=False))
            e_.append(network.regularized_node_error(pos, edges, anchors, d, eps=1e-10))
            zz.append(deg.mean())
        za.append(np.mean(zz)); err.append(np.median(e_))
    ax2.semilogy(za, err, "s-", color="C3")
    ax2.axvline(2 * d, ls=":", color="gray", label=r"$z=2d$")
    ax2.set_xlabel("mean degree z"); ax2.set_ylabel(r"median node error ($\epsilon$=1e-10)")
    ax2.set_title("error collapses at the isostatic edge"); ax2.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fig_divergence.pdf")); plt.close(fig)


def fig_degree():
    """Fig 1: order parameter gamma(m) and useful depth xi vs cooperative degree,
    with the isostatic edge m*=2d."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    # plot only m>=d: for m<d the node is under-determined and gamma is a rank-deficient
    # floor artifact (~log 1/eps), not the order parameter (cf. tab:gamma, n/a there).
    for d, mk in zip((1, 2, 3), ("o-", "s-", "^-")):
        ms = list(range(d, 8))
        gs = [lyapunov.gamma_hom(d, m, **KW)[0] for m in ms]
        ax1.plot(ms, gs, mk, label=f"d={d}")
        ax1.axvline(2 * d, ls=":", color="gray", lw=0.8)
        xis = [1.0 / g if g > 1e-2 else np.nan for g in gs]
        ax2.plot(ms, xis, mk, label=f"d={d}")
    ax1.axhline(0, color="k", lw=0.6)
    ax1.set_xlabel("cooperative degree m"); ax1.set_ylabel(r"$\gamma$  (growth rate)")
    ax1.set_title(r"localized ($\gamma>0$) vs extended ($\gamma\leq0$)"); ax1.legend()
    ax2.set_xlabel("cooperative degree m"); ax2.set_ylabel(r"$\xi=1/\gamma$  (useful depth)")
    ax2.set_title("useful cooperative depth"); ax2.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fig_degree.pdf")); plt.close(fig)


def fig_barooah():
    """Fig 2: extended-phase BLUE error vs distance on d-lattices = Barooah
    1D-linear / 2D-log / 3D-bounded (the credibility limit)."""
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for d, L, lab in [(1, 151, "d=1 (linear)"), (2, 101, "d=2 (log)"),
                      (3, 25, "d=3 (bounded)")]:
        x, y = barooah.effective_resistance_ray(d, L)
        ax.plot(x, y / y[0], ["o-", "s-", "^-"][d - 1], ms=3, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("hop distance"); ax.set_ylabel("normalised error")
    ax.set_title("extended phase = Barooah scaling"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fig_barooah.pdf")); plt.close(fig)


def fig_network():
    """Fig 3: exact quenched-RGG rigidity — measured floppy density tracks the
    Maxwell line 1-z/2d and collapses at the isostatic edge z=2d (rank-based,
    exact). (The error magnitude itself is the eps-scaling story in fig_divergence;
    here we show the exact order parameter.)"""
    d, N = 2, 300
    zs = [2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 8, 10]
    rng = np.random.default_rng(SEED + d)
    za, ff = [], []
    for z in zs:
        radius = network.radius_for_degree(N, d, z)
        f_, zz = [], []
        for _ in range(8):
            pos, edges, deg = network.rgg(N, d, radius, rng)
            anchors = list(rng.choice(N, size=d + 1, replace=False))
            f, _, _ = network.rigidity_diagnostics(pos, edges, anchors, d)
            f_.append(f); zz.append(deg.mean())
        za.append(np.mean(zz)); ff.append(np.mean(f_))
    za = np.array(za)
    fig, ax1 = plt.subplots(figsize=(5, 3.6))
    ax1.plot(za, ff, "o-", label="measured floppy density")
    ax1.plot(za, np.maximum(0, 1 - za / (2 * d)), "k--", label=r"Maxwell $1-z/2d$")
    ax1.axvline(2 * d, ls=":", color="gray"); ax1.set_xlabel("mean degree z")
    ax1.set_ylabel(r"floppy density $F/dN$"); ax1.legend()
    ax1.set_title("rigidity transition (exact, rank-based)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fig_network.pdf")); plt.close(fig)


def fig_control():
    """Fig 4: GDOP control — under clustered geometry the perpendicular
    measurement cuts gamma far more than a redundant one."""
    fig, ax = plt.subplots(figsize=(5, 3.6))
    cones = [0.99, 0.97, 0.94, 0.9, 0.85, 0.8]
    d, m = 2, 3
    gc, gm, gp = [], [], []
    for cc in cones:
        r = control.geometric_control(d, m, cone_cos=cc, **KW)
        gc.append(r["gamma_clustered"]); gm.append(r["gamma_plus_clustered"])
        gp.append(r["gamma_plus_perp"])
    ang = np.degrees(np.arccos(cones))
    ax.plot(ang, gc, "o-", label="m clustered (baseline)")
    ax.plot(ang, gm, "s-", label="+1 redundant (clustered)")
    ax.plot(ang, gp, "^-", label="+1 perpendicular")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("geometry spread (deg)"); ax.set_ylabel(r"$\gamma$")
    ax.set_title("where to place the next measurement"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fig_control.pdf")); plt.close(fig)


def fig_physical_floor():
    """Fig: the PHYSICAL GDOP-optimism gap. Stationary median tr vs 1/A, where A is
    the strength of the weakest absolute-information injection (anchor/prior). Slope
    1 in the floppy phase (error Theta(1/A), unbounded as the anchor vanishes), slope
    0 in the rigid phase (A-independent, set by cooperation). This restates the
    earlier numerical-eps figure in a physical, deployment-relevant variable."""
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    A = np.array([1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7])
    for d, m, mk, lab in [(2, 3, "o-", r"$m=3<2d$ floppy"),
                          (2, 4, "s-", r"$m=4=2d$ isostatic"),
                          (2, 5, "^-", r"$m=5>2d$ rigid")]:
        meds = riccati.anchor_floor_curve(d, m, A, K=15000, seed=SEED)
        ax.loglog(1.0 / A, meds, mk, label=lab)
    ax.loglog(1.0 / A, 0.2 / A, "k:", lw=0.9, label=r"slope 1 ($\propto 1/A$)")
    ax.set_xlabel(r"inverse anchor/prior strength $1/A$")
    ax.set_ylabel(r"median tr$\,\Sigma_\infty$")
    ax.set_title(r"physical floor: floppy $\propto 1/A$, rigid bounded")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fig_physical_floor.pdf")); plt.close(fig)


def fig_kesten():
    """Fig: the bounded-phase stationary error is heavy-tailed with a Kesten index.
    Empirical complementary CDF (log-log) of tr(Sigma) in a rigid config, with a
    guide line of slope -kappa, kappa the root of E[M^kappa]=1 (measured, not
    assumed)."""
    d, m = 2, 5
    rng = np.random.default_rng(SEED)
    S = np.eye(d); acc = []
    K = 120000
    for k in range(K):
        U = random_directions(d, m, rng)
        S = riccati.hop_full(S, U, 0.0, riccati.SIGMA2)
        tr = float(np.trace(S))
        if k >= K // 5 and np.isfinite(tr):
            acc.append(tr)
    x = np.sort(np.asarray(acc)); n = len(x)
    ccdf = 1.0 - (np.arange(n) + 0.5) / n
    kappa = lyapunov.kesten_index(d, m, K=4000, n_real=40, seed=SEED)["kappa"]
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    ax.loglog(x, ccdf, ".", ms=2, alpha=0.35, label="empirical CCDF")
    lo, hi = int(0.80 * n), int(0.999 * n)
    xg = x[lo:hi]
    guide = ccdf[lo] * (xg / x[lo]) ** (-kappa)
    ax.loglog(xg, guide, "r-", lw=1.6, label=fr"slope $-\kappa$, $\kappa={kappa:.2f}$")
    ax.set_xlabel(r"stationary error tr$\,\Sigma$")
    ax.set_ylabel(r"$P(\mathrm{tr}\,\Sigma > x)$")
    ax.set_title(r"bounded-phase Kesten tail ($d{=}2,\,m{=}5$)")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fig_kesten.pdf")); plt.close(fig)


def fig_saturation_depth():
    """Fig: deep-cascade validity. Exact correlated-parent error (solid) vs the
    single-chain mean-field prediction (dashed) against depth K, in a bounded-width
    cascade. In the rigid phase the mean field SATURATES (the multiplicative cascade
    is bounded for m>=2d) while the exact error grows ~linearly -- the effective-
    resistance / shared-ancestor term the mean field omits (linear here in quasi-1D,
    log in 2D, bounded in 3D; cf. fig_barooah). The floppy mean field diverges."""
    Ks = list(range(2, 31, 2))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, d, configs in [(ax1, 2, [(3, "o", "C0", "m=3<2d floppy"),
                                     (5, "s", "C1", "m=5>2d rigid")]),
                           (ax2, 3, [(5, "o", "C0", "m=5<2d floppy"),
                                     (7, "s", "C1", "m=7>2d rigid")])]:
        for m, mk, col, lab in configs:
            rows = exact_cascade.exactness_vs_depth(d, m, Ks, width=8, n_net=8, seed=SEED)
            K = [r["K"] for r in rows]
            ex = [r["exact"] for r in rows]
            mf = [r["meanfield"] for r in rows]
            ax.semilogy(K, ex, mk + "-", color=col, ms=4, label=f"{lab} (exact)")
            ax.semilogy(K, mf, mk + "--", color=col, ms=3, mfc="none",
                        label=f"{lab} (mean field)")
        ax.set_xlabel("cascade depth K"); ax.set_ylabel(r"deep-node error tr$\,\Sigma_K$")
        ax.set_title(f"d={d}: exact grows, mean field saturates (rigid)")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fig_saturation_depth.pdf")); plt.close(fig)


def fig_gamma_continuous():
    """Fig: continuous resolution of the isostatic degree. The scale exponent
    gamma(x) at a fractional cooperative degree x crosses zero INSIDE (2d-1, 2d), so
    2d is the smallest integer in the bounded phase. The annealed bound
    log E[M] >= gamma certifies gamma<0 once it goes negative (E[M]<1)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, d in [(ax1, 2), (ax2, 3)]:
        xs = np.arange(2 * d - 1.5, 2 * d + 0.51, 0.25)
        gam, lam = [], []
        for i, x in enumerate(xs):
            g, _, la = lyapunov.exponents_frac(d, float(x), K=2000, n_real=16, seed=SEED + i)
            gam.append(g); lam.append(la)
        ax.plot(xs, gam, "o-", color="C0", label=r"$\gamma(x)=\mathbb{E}[\log M]$")
        ax.plot(xs, lam, "s--", color="C3", ms=3, label=r"$\lambda_{\rm ann}=\log\mathbb{E}[M]\geq\gamma$")
        ax.axhline(0, color="k", lw=0.6)
        ax.axvline(2 * d, ls=":", color="gray", label=f"Maxwell $2d={2*d}$")
        ax.axvspan(2 * d - 1, 2 * d, color="C0", alpha=0.07)
        ax.set_xlabel("continuous cooperative degree x"); ax.set_ylabel("scale exponent")
        ax.set_title(f"d={d}: sign change in (2d-1, 2d)")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fig_gamma_continuous.pdf")); plt.close(fig)


def _realized_error_quantiles(d, m, A, K=15000, seed=SEED, qs=(0.5, 0.95)):
    """Median and upper-quantile of the realized stationary tr(Sigma) of the full
    random cascade at anchor strength A (the quenched per-instance CRB)."""
    rng = np.random.default_rng(seed)
    S = np.eye(d); acc = []
    for k in range(K):
        U = random_directions(d, m, rng)
        S = riccati.hop_full(S, U, A, riccati.SIGMA2)
        tr = float(np.trace(S))
        if not np.isfinite(tr):
            tr = 1.0 / A
        if k >= K // 2:
            acc.append(tr)
    return [float(np.quantile(acc, q)) for q in qs]


def fig_gdop_three_curves():
    """Fig: the GDOP-optimism gap is annealed-vs-quenched, not a Cramer-Rao violation.
    Deterministic mean-geometry fixed point tr = d*s* (finite for all m>d) vs the
    realized random-cascade error (median and 95th percentile) at a weak anchor
    A=1e-6. Below the isostatic degree the deterministic curve stays finite while the
    realized ensemble diverges (Theta(1/A), heavy tailed); above 2d they agree."""
    d = 2
    A = 1e-6
    ms = list(range(d + 1, 2 * d + 3))
    s_det, med, q95 = [], [], []
    for m in ms:
        s_det.append(d * riccati.isotropic_fixed_point(d, m, 0.0, riccati.SIGMA2))
        mq, uq = _realized_error_quantiles(d, m, A, seed=SEED + m)
        med.append(mq); q95.append(uq)
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    ax.semilogy(ms, s_det, "s-", color="k", label=r"deterministic mean-geometry $d\,s^\ast$ (finite)")
    ax.semilogy(ms, med, "o-", color="C3", label=r"realized error, median ($A=10^{-6}$)")
    ax.semilogy(ms, q95, "^--", color="C1", label="realized error, 95th percentile")
    ax.axvline(2 * d, ls=":", color="gray", label=r"$m^\ast=2d$")
    ax.set_xlabel("cooperative degree m"); ax.set_ylabel(r"position error tr$\,\Sigma_\infty$")
    ax.set_title("mean-geometry finite, random ensemble divergent below 2d")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fig_gdop_three_curves.pdf")); plt.close(fig)


def generate_all():
    fig_degree(); print("  wrote fig_degree.pdf")
    fig_divergence(); print("  wrote fig_divergence.pdf")
    fig_physical_floor(); print("  wrote fig_physical_floor.pdf")
    fig_kesten(); print("  wrote fig_kesten.pdf")
    fig_barooah(); print("  wrote fig_barooah.pdf")
    fig_network(); print("  wrote fig_network.pdf")
    fig_control(); print("  wrote fig_control.pdf")
    fig_saturation_depth(); print("  wrote fig_saturation_depth.pdf")
    fig_gamma_continuous(); print("  wrote fig_gamma_continuous.pdf")
    fig_gdop_three_curves(); print("  wrote fig_gdop_three_curves.pdf")


if __name__ == "__main__":
    print("generating figures ->", FIGDIR)
    generate_all()
    print("done.")
