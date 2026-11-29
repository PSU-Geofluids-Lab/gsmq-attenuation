"""
Demo 30. Grain-scale squirt flow and cracked-rock moduli.

Run (from the repository root):  python demos/30_squirt_and_cracks.py
Physics: thin, compliant cracks are squeezed shut by a passing wave faster than their fluid can escape into the
stiffer pores ("squirt"). One penny crack drains through the disk-diffusion kernel Upsilon = 2 I1(g)/(g I0(g)),
g = sqrt(i w/w_D), whose partial fractions sum_n (4/j_n^2)/(1 + i w/(w_D j_n^2)) (j_n: zeros of J0) are a positive
retardation series, i.e. an EXACT GSM (gsmq.squirt.penny_gsm); a log-normal spread of aspect ratios broadens it.
The drainage rate scales as w_D ~ alpha^3 K_f/eta for thin cracks. In a rock with stiff pores + cracks the
Gurevich et al. (2010) modified frame with the Mavko-Jizba 4/15 rule makes squirt attenuate SHEAR as well as bulk.
The dry frame itself is softened by the cracks: dilute, self-consistent (O'Connell & Budiansky 1974, vanishing at
crack density 9/16) and differential-effective-medium estimates (gsmq.cracks).
Related: Paper 2 Section on squirt and Fig. 3 (repro/paper2/fig03_squirt.py), Fig. 7a; docs/theory_bulk.md;
API gsmq.squirt, gsmq.cracks. Parameters: the illustrative water-saturated sandstone of config/params.toml [p2_squirt].
Figure: demos/figs/30_squirt_and_cracks.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
from gsmq import squirt, cracks
from _plotstyle import save, plt, PAL, INK2

# ---------------------------------------------------------------- (a) the disk kernel as a GSM
M_U, M_R = 36e9, 30e9                          # unrelaxed / relaxed modulus of the kernel benchmark
x = np.logspace(-4, 5, 400)                    # w / w_D
one = squirt.penny_gsm(M_U, M_R, 1.0)
closed = squirt.penny_relaxation_modulus(x, M_U, M_R)
q_one, q_closed = one.Qinv(x), closed.imag / closed.real
nu_star = squirt.disk_peak_factor()
xf = np.logspace(0, 1.5, 3001); x_pk = xf[np.argmax(one.Qinv(xf))]     # fine grid for the peak position
print(f"one penny crack: GSM with {one.n_dof} modes vs closed Bessel form, max rel. diff in Q^-1 = "
      f"{np.max(np.abs(q_one / q_closed - 1)[x < 1e3]):.1e} (w/w_D < 1e3); peak Q^-1 = {q_one.max():.4f} at "
      f"w/w_D = {x_pk:.3f} (kernel peak factor nu* = {nu_star:.3f})")
spreads = [(s, squirt.distributed_penny_gsm(M_U, M_R, 1.0, s)) for s in (0.5, 1.0)]
for s, m in spreads:
    q = m.Qinv(x); hh = q >= q.max() / 2
    print(f"  log-normal aspect ratios, sigma_ln = {s}: peak Q^-1 = {q.max():.4f}, FWHM = "
          f"{np.log10(x[hh][-1] / x[hh][0]):.2f} decades (one crack: "
          f"{np.log10(x[q_one >= q_one.max()/2][-1] / x[q_one >= q_one.max()/2][0]):.2f})")

# ---------------------------------------------------------------- (b) coupled bulk + shear squirt
P = dict(K_dry=25e9, mu_dry=22e9, K_h=32e9, phi_c=1e-3, phi_s=0.05, aspect=1e-3, K_s=37e9)
f = np.logspace(0, 9, 400); w = 2 * np.pi * f
K, mu = squirt.squirt_moduli(w, K_f=2.2e9, eta=1e-3, **P)
qK, qS = K.imag / K.real, mu.imag / mu.real
print(f"coupled squirt (water, aspect 1e-3): Q_K^-1 peak {qK.max():.4f} at {f[qK.argmax()]:.2e} Hz, "
      f"Q_S^-1 peak {qS.max():.4f} at {f[qS.argmax()]:.2e} Hz, shear/bulk = {qS.max()/qK.max():.2f}")
print(f"  moduli low f -> high f: K {K.real[0]/1e9:.2f} -> {K.real[-1]/1e9:.2f} GPa, "
      f"mu {mu.real[0]/1e9:.2f} -> {mu.real[-1]/1e9:.2f} GPa")

# ---------------------------------------------------------------- (c) dry cracked moduli
K0, G0 = 60e9, 36e9
eps = np.linspace(0, 0.7, 141)
dry = {"dilute": cracks.dilute_dry(K0, G0, eps), "self-consistent": cracks.sc_dry(K0, G0, eps),
       "DEM": cracks.dem_dry(K0, G0, eps)}
for lab, (Kd, Gd) in dry.items():
    print(f"  dry {lab:15s}: at crack density 0.2, K/K0 = {np.interp(0.2, eps, Kd)/K0:.3f}, "
          f"G/G0 = {np.interp(0.2, eps, Gd)/G0:.3f}")

# ---------------------------------------------------------------- (d) where is the peak? w_D(alpha)
al = np.logspace(-5, 0, 300)
Ep = 120e9
fluids = [("water", 2.2e9, 1e-3), ("basaltic melt", 15e9, 100.0)]
for lab, Kf, eta in fluids:
    fp = nu_star * squirt.omega_diffusion(np.array([1e-3, 1e-2, 0.1]), eta, Ep, Kf) / (2 * np.pi)
    print(f"  squirt peak frequency ({lab}): alpha = 1e-3, 1e-2, 0.1 -> {fp[0]:.2e}, {fp[1]:.2e}, {fp[2]:.2e} Hz")

# ================================================================ figure
fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.0))
a = ax[0, 0]
a.loglog(x, q_one, color=PAL[0], label="one crack: GSM (200 modes)")
a.loglog(x[::20], q_closed[::20], "o", mfc="none", mec=INK2, ms=5, label="one crack: Bessel closed form")
for k, (s, m) in enumerate(spreads):
    a.loglog(x, m.Qinv(x), color=PAL[k + 1], ls=("--", ":")[k], label=rf"log-normal aspect ratios, $\sigma_{{\ln}}$ = {s}")
a.axvline(nu_star, color=INK2, lw=0.6, ls=":")
a.text(nu_star * 1.3, 0.15, r"$\nu^*$ (peak of $-$Im $\Upsilon$)", fontsize=7.5, color=INK2,
       math_fontfamily="cm")                     # Computer Modern: an Upsilon that does not read as Y
a.set(xlabel=r"normalised frequency $\omega/\omega_D$", ylabel=r"$Q^{-1}$",
      title=f"(a) disk-drainage kernel ($M_U$ = {M_U/1e9:g}, $M_R$ = {M_R/1e9:g} GPa)", ylim=(1e-6, 0.3))
a.legend(loc="lower right", fontsize=7)

a = ax[0, 1]
a.loglog(f, qK, color=PAL[0], label=r"bulk $Q_K^{-1}$")
a.loglog(f, qS, color=PAL[1], ls="--", label=r"shear $Q_S^{-1}$ (Mavko-Jizba 4/15)")
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title="(b) coupled squirt, water sandstone (aspect $10^{-3}$)",
      ylim=(1e-5, 0.3))
a.legend(loc="upper left", fontsize=7)

a = ax[1, 0]
for k, (lab, (Kd, Gd)) in enumerate(dry.items()):
    a.plot(eps, Kd / K0, color=PAL[k], ls="-", label=f"{lab}: $K/K_0$")
    a.plot(eps, Gd / G0, color=PAL[k], ls="--", label=f"{lab}: $G/G_0$")
a.axvline(cracks.SC_PERCOLATION, color=INK2, lw=0.6, ls=":")
a.text(cracks.SC_PERCOLATION + 0.01, 0.06, "SC moduli\nvanish at 9/16", fontsize=7.5, color=INK2)
a.set(xlabel=r"crack density $\varepsilon_c=N\langle a^3\rangle/V$", ylabel="dry modulus / intact modulus",
      title=f"(c) dry cracked moduli ($K_0$ = {K0/1e9:g}, $G_0$ = {G0/1e9:g} GPa)", ylim=(0, 1.05), xlim=(0, 0.7))
a.legend(loc="upper right", fontsize=6.8, ncol=1)

a = ax[1, 1]
for k, (lab, Kf, eta) in enumerate(fluids):
    a.loglog(al, nu_star * squirt.omega_diffusion(al, eta, Ep, Kf) / (2 * np.pi), color=PAL[k],
             label=f"{lab} ($K_f$ = {Kf/1e9:g} GPa, $\\eta$ = {eta:g} Pa s)")
    a.axvline(4 / np.pi * Kf / Ep, color=PAL[k], lw=0.7, ls=":")
a.axhspan(1e-3, 10, color="#eeeeea", lw=0, zorder=0)
a.text(2e-5, 0.03, "seismic band", fontsize=7.5, color=INK2)
a.text(0.97, 0.04, r"dotted: crossover $\alpha_c=(4/\pi)K_f/E'$", transform=a.transAxes, ha="right", fontsize=7,
       color=INK2)
a.set(xlabel=r"crack aspect ratio $\alpha$", ylabel="squirt loss-peak frequency (Hz)",
      title=r"(d) peak frequency $\nu^*\omega_D(\alpha)/2\pi$")
a.legend(loc="upper left", fontsize=7)
fig.suptitle("Squirt flow as exact GSMs, and dry crack-density moduli (gsmq.squirt, gsmq.cracks)", fontsize=10)
fig.tight_layout()
save(fig, "30_squirt_and_cracks")
