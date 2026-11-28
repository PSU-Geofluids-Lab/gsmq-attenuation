"""
Demo 32 -- Melt texture: contiguity sets the strength, pocket shape sets the frequency.

Run (from the repository root):  python demos/32_melt_texture.py
Physics: in a partially molten rock the grain-boundary contiguity psi (solid-solid fraction of grain-boundary area)
fixes the drained skeleton moduli, K_sk = K_s psi^n, G_sk = G_s psi^n, with n calibrated to Takei's small-melt
softening dG/G = 4 phi. Relaxed limit: melt pressure equilibrated (Gassmann on the skeleton). Unrelaxed limit: every
pocket isolated and undrained. Their difference is the squirt relaxation strength; each pocket drains at
w_D(alpha) ~ alpha^3 K_m/eta_m (disk kernel), which places that strength in frequency. Key result: for IDENTICAL
pockets the bulk modulus has no relaxation (all pockets reach the same pressure: nothing to flow), so only SHEAR
relaxes; a spread of pocket compliance (aspect-ratio spread, or films + tubules) is needed for bulk squirt.
Everything is an exact GSM (positive retardation series), built by gsmq.texture.melt_squirt_gsm.
Parameters: the illustrative olivine + basaltic melt of config/params.toml [p2_texture].
Related: Paper 2 Section on melt texture and Fig. 8 (repro/paper2/fig08_texture.py); docs/models/mush_jf10.md.
Figure: demos/figs/32_melt_texture.png
"""
import pathlib, sys, warnings
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
from gsmq import texture as tx
from _plotstyle import save, plt, PAL, INK2

warnings.filterwarnings("ignore", category=UserWarning)
K_s, G_s, K_m, eta_m = 130e9, 80e9, 15e9, 100.0     # olivine grains, basaltic melt (bulk modulus, viscosity)
phi0 = 0.02

phi = np.linspace(0, 0.12, 241)
LAWS = [("equilibrium", "textural equilibrium (WHM12 fit)"), ("sqrt", "square-root form"), ("power", "power-law form")]
for law, lab in LAWS:
    print(f"{lab:32s}: psi(2%) = {float(tx.contiguity(0.02, law)):.3f}, calibrated n = {tx.calibrated_exponent(law):.3f}, "
          f"G_R/G_s(2%) = {float(tx.skeleton_moduli(K_s, G_s, 0.02, law=law)[1]) / G_s:.3f}")
print(f"uncalibrated n = 1.5 (equilibrium law): G_R/G_s(2%) = {float(tx.skeleton_moduli(K_s, G_s, 0.02, n_G=1.5)[1]) / G_s:.3f}")

f = np.logspace(-6, 9, 400); w = 2 * np.pi * f
cases = [("identical tubules, $\\alpha$ = 0.1", "identical tubules, alpha = 0.1", 0.1, 0.0, 0.0),
         ("tubules, spread $\\sigma_{\\ln\\alpha}$ = 1", "tubules, spread sigma_ln = 1", 0.1, 1.0, 0.0),
         ("films, $\\alpha$ = $10^{-3}$, $\\sigma_{\\ln\\alpha}$ = 1", "films, alpha = 1e-3, sigma_ln = 1", 1e-3, 1.0, 0.0),
         ("tubules + 30% films", "tubules (sigma_ln = 1) + 30% films", 0.1, 1.0, 0.3)]
sq = []
for lab, plain, al, sg, ff in cases:
    gK, gG, L = tx.melt_squirt_gsm(phi0, K_s, G_s, K_m, eta_m, al, sg, film_fraction=ff, aspect_film=1e-3,
                                   n_pop=31, n_modes=30)
    qS, qK = gG.Qinv(w), gK.Qinv(w)
    sq.append((lab, qS, qK))
    print(f"phi = 2%, {plain:36s}: K_U/K_R - 1 = {L['K_U']/L['K_R']-1:.2e}, "
          f"G_U/G_R - 1 = {L['G_U']/L['G_R']-1:.3f}; peak Q_S^-1 = {qS.max():.2e} at {f[qS.argmax()]:.2e} Hz, "
          f"peak Q_K^-1 = {qK.max():.2e}")

sig = np.linspace(0, 2.0, 21)
lim = [tx.melt_limits(phi0, K_s, G_s, K_m, aspect_median=0.1, sigma_ln_aspect=s, n_pop=41) for s in sig]
dK = np.array([L["K_U"] / L["K_R"] - 1 for L in lim]); dG = np.array([L["G_U"] / L["G_R"] - 1 for L in lim])
print(f"relaxation strength vs aspect-ratio spread (tubules): sigma = 0 -> K_U/K_R - 1 = {dK[0]:.1e}; "
      f"sigma = 1 -> {np.interp(1, sig, dK):.2e}; sigma = 2 -> {dK[-1]:.2e}")

# ================================================================ figure
fig, ax = plt.subplots(2, 2, figsize=(9.8, 7.2))
a = ax[0, 0]
for k, (law, lab) in enumerate(LAWS):
    a.plot(phi * 100, tx.contiguity(phi, law), color=PAL[k], label=lab)
a.set(xlabel=r"melt fraction $\phi$ (%)", ylabel=r"contiguity $\psi$", title="(a) contiguity laws", ylim=(0, 1.02))
a.legend(loc="upper right", fontsize=7)

a = ax[0, 1]
for k, (law, lab) in enumerate(LAWS):
    a.plot(phi * 100, tx.skeleton_moduli(K_s, G_s, phi, law=law)[1] / G_s, color=PAL[k],
           label=f"{lab}, calibrated n")
a.plot(phi * 100, 1 - 4 * phi, color="k", lw=0.9, ls=":", label=r"Takei / Paper 1: $1-4\phi$")
a.plot(phi * 100, tx.skeleton_moduli(K_s, G_s, phi, n_G=1.5)[1] / G_s, color=INK2, ls="--",
       label="equilibrium law, uncalibrated n = 1.5")
a.set(xlabel=r"melt fraction $\phi$ (%)", ylabel=r"relaxed shear modulus $G_R/G_s$",
      title="(b) skeleton (drained) shear modulus", ylim=(0, 1.02))
a.legend(loc="lower left", fontsize=7)

a = ax[1, 0]
a.axvspan(1e-3, 1.0, color="#eeeeea", lw=0, zorder=0)
a.text(3e-2, 2e-7, "seismic\nband", ha="center", fontsize=7, color=INK2)
for k, (lab, qS, qK) in enumerate(sq):
    a.loglog(f, np.maximum(qS, 1e-12), color=PAL[k], ls="-", label=lab)
    if qK.max() > 1e-8:
        a.loglog(f, qK, color=PAL[k], ls="--")
from matplotlib.lines import Line2D
h, l = a.get_legend_handles_labels()
h += [Line2D([], [], color=INK2, ls="-"), Line2D([], [], color=INK2, ls="--")]
l += [r"shear $Q_S^{-1}$", r"bulk $Q_K^{-1}$ (absent for identical pockets)"]
a.legend(h, l, loc="upper left", fontsize=6.8)
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title=rf"(c) melt squirt at $\phi$ = {phi0:.0%}",
      ylim=(1e-7, 1e3))

a = ax[1, 1]
a.semilogy(sig[1:], dK[1:], "o-", color=PAL[0], ms=4, label=r"bulk: $K_U/K_R-1$")
a.plot([0], [2e-5], "v", color=PAL[0], ms=7)
a.semilogy(sig, dG, "s--", color=PAL[1], ms=4, label=r"shear: $G_U/G_R-1$")
a.set(xlabel=r"aspect-ratio spread $\sigma_{\ln\alpha}$ (tubules, median $\alpha$ = 0.1)",
      ylabel="relaxation strength (dimensionless)", title=rf"(d) squirt strength vs pocket-shape spread, $\phi$ = {phi0:.0%}",
      ylim=(1e-5, 1))
a.text(0.06, 2.2e-5, rf"$\sigma$ = 0 (identical pockets): $K_U/K_R-1$ = {dK[0]:.0f} exactly", fontsize=7.5,
       color=INK2, va="center")
a.legend(loc="center right", fontsize=7)
fig.suptitle("Melt texture enters the GSM through strength (contiguity) and time (pocket shape) (gsmq.texture)",
             fontsize=10)
fig.tight_layout()
save(fig, "32_melt_texture")
