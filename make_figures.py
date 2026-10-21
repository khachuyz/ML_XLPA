"""Regenerate the two comparison figures used in the briefing.
Needs hcp_generator.py (v1) and hcp_generator_v2.py on the path."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hcp_generator as V1, hcp_generator_v2 as V2

# Figure 1: same parameters through both generators
g1 = V1.HCPPatternGenerator(); g2 = V2.HCPPatternGeneratorV2(kmin=3.0, kmax=9.6, n_out=3000)
p = (25, 0.2, 0.015, 10, 0.02, 0.01)
y1 = g1.generate(*p); y2 = g2.generate(*p)
msk = (g1.kappa_grid >= 3) & (g1.kappa_grid <= 9.6)
fig, ax = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True)
ax[0].plot(g1.kappa_grid[msk], y1[msk] / y1[msk].max(), color="C3")
ax[0].set_title("Current generator (hcp_generator.py)", fontsize=10)
ax[1].plot(g2.kappa_grid, y2 / y2.max(), color="C0")
ax[1].set_title("Corrected generator (hcp_generator_v2.py), same parameters", fontsize=10)
for r in g2.reflections:
    for a in ax: a.axvline(r[3], color="gray", lw=0.4, ls=":")
ax[1].set_xlabel(r"$\kappa$ [nm$^{-1}$]")
for a in ax: a.set_ylabel("norm. I")
fig.suptitle(r"$m$=25 nm, $\sigma$=0.2, $\rho$=0.015 nm$^{-2}$, $R^*$=10 nm, "
             r"$\alpha$=0.02, $\beta$=0.01   (dotted: $\kappa_{hkl}$)", fontsize=9)
fig.tight_layout(); fig.savefig("figures/fig_generator_compare.pdf")

# Figure 2: Fourier terms, v1 (dashed) vs v2 (solid)
L = np.linspace(0.01, 120, 1500)
fig, ax = plt.subplots(1, 3, figsize=(9, 2.7))
for s, c in [(0.1, "C0"), (0.4, "C1"), (0.7, "C2")]:
    ax[0].plot(L, V1.A_size(L, 25, s), c, ls="--")
    ax[0].plot(L, V2.A_size(L, 25, s), c, label=rf"$\sigma$={s}")
ax[0].set_title(r"Size term $A_S(L)$, $m$=25 nm", fontsize=9); ax[0].set_xlabel("L [nm]"); ax[0].legend(fontsize=7)
e = np.logspace(-2, 1, 300)
ax[1].semilogx(e, V1.wilkens_f(e), "C3--", label="current code")
ax[1].semilogx(e, V2.wilkens_f(e), "C0", label="Wilkens (1970)")
ax[1].set_title(r"Wilkens function $f(\eta)$", fontsize=9); ax[1].set_xlabel(r"$\eta$"); ax[1].legend(fontsize=7)
Lf = np.linspace(0, 150, 500)
ax[2].semilogy(Lf, np.abs(V1.A_fault_hcp(Lf, 1, 0, 1, .295, .468, 0.04, 0.02)), "C3--", label="current code")
ax[2].semilogy(Lf, V2.A_fault(Lf, 1, 0, 1, 4.459, 0.468, 0.04, 0.02), "C0", label="Warren HCP")
ax[2].axhline(1, color="k", lw=0.5)
ax[2].set_title(r"$|A_f(L)|$, (101), $\alpha$=.04, $\beta$=.02", fontsize=9); ax[2].set_xlabel("L [nm]"); ax[2].legend(fontsize=7)
fig.text(0.01, 0.01, "dashed = current code, solid = reference form", fontsize=7)
fig.tight_layout(); fig.savefig("figures/fig_terms.pdf")
print("figures written")
