"""
Demo 26. One pair of potentials, every response function (a light version of Paper 1, Fig. 2).

Run (from the repository root):  python demos/26_readouts_one_potential.py
Physics: a linear GSM is fixed by its free energy Psi = 1/2 C_u eps^2 + eps B^T a + 1/2 a^T K a and dissipation
potential Phi = 1/2 adot^T H adot. The normal modes of K v = lambda H v give a relaxation spectrum (tau_n, Delta_n);
the Gibbs dual gives the creep (retardation) spectrum. Every laboratory or geophysical observable is then a
response function of that ONE object, never a re-fit: relaxation G(t), creep J(t), dispersion M'(f), Q^-1 = M''/M',
complex viscosity |eta*| = |M|/omega, the hysteresis-loop energy (dW / 2 pi W = Q^-1 exactly with W = 1/2 M' eps0^2),
and the tidal Love number k2 of a homogeneous incompressible sphere (correspondence principle).
Material: broadband olivine OlivineJF10 (Jackson & Faul 2010 bg_only + Maxwell) at the Paper-1 reference state
(1600 K, 4.7 GPa, 5 mm). Related: Paper 1 Section 2 and Fig. 2 (repro/paper1/fig02_readouts.py);
docs/models/olivine_jf10.md; API gsmq.readouts (response functions).
Figure: demos/figs/26_readouts_one_potential.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq import readouts as R
from _plotstyle import save, plt, PAL, INK2

YR = 3.15576e7                                   # Julian year [s]
m = gsmq.OlivineJF10(T=1600.0, P=4.7e9, d=5e-3, ntau=150)       # <- THE object; everything below reads it
G_U = m.C_u
tr, dJ, eta = m.retardation_spectrum()           # Gibbs dual: creep spectrum of the same potentials
tau_M = eta / G_U
print(f"OlivineJF10 (1600 K, 4.7 GPa, 5 mm): {m.n_dof} internal variables, G_U = {G_U/1e9:.1f} GPa, "
      f"eta_ss = {eta:.2e} Pa s, tau_M = {tau_M:.2e} s")

# --- consistency checks: sum rule (from the loss modulus alone) and matrix method vs spectral method
I, S, rel = R.loss_integral_sum_rule(m)
fq = np.logspace(-12, 2, 43)
dev = np.max(np.abs(R.modulus_matrix_route(m, 2 * np.pi * fq) / m.complex_modulus(2 * np.pi * fq) - 1))
print(f"sum rule (2/pi) int M'' dln w = {I/1e9:.3f} GPa vs sum Delta_n = {S/1e9:.3f} GPa (rel. diff {rel:.1e})")
print(f"M*(w): matrix method vs spectral method, max rel. diff {dev:.1e}")

# --- (b, c) step responses: spectral Prony sums vs time-stepped ODE of the evolution law
t_ode = np.concatenate([[0.0], np.logspace(-4, 15, 19 * 60 + 1)])
sig_ode, _ = R.forward_strain_ode(m, t_ode, lambda s: 1.0)              # unit strain step
eps_ode, _ = R.forward_stress_ode(m, t_ode, lambda s: G_U)              # stress step sigma = G_U
t = np.logspace(-4, 15, 400)
G_t = R.relaxation_modulus(m, t) / G_U
J_t = R.creep_compliance(m, t) * G_U
print(f"relaxation: ODE vs Prony max |diff|/G_U = {np.max(np.abs(sig_ode - R.relaxation_modulus(m, t_ode)))/G_U:.1e}; "
      f"creep: max rel diff = {np.max(np.abs(eps_ode / (R.creep_compliance(m, t_ode) * G_U) - 1)):.1e}")

# --- (d, e, f, h) frequency-domain response functions
f = np.logspace(-16, 2, 450); w = 2 * np.pi * f
Mp, q = m.M_prime(w) / G_U, m.Qinv(w)
eta_star = np.abs(R.complex_viscosity(m, w))
body = dict(rho=5514.0, radius=6.371e6)          # illustrative: Earth-sized homogeneous sphere of this material
k2 = R.love_k2_homogeneous(m, w, **body)
k2_el = 1.5 / (1 + 19 * G_U / (2 * body["rho"] * k2["g"] * body["radius"]))
for lab, fv in (("1 Hz", 1.0), ("M2 tide", 2.2366e-5), ("1 yr", 1 / YR)):
    wv = 2 * np.pi * fv
    kk = R.love_k2_homogeneous(m, wv, **body)
    print(f"  at {lab:8s}: Q^-1 = {m.Qinv(wv)[0]:.4f}, M'/G_U = {m.M_prime(wv)[0]/G_U:.3f}, "
          f"|eta*| = {np.abs(R.complex_viscosity(m, wv))[0]:.2e} Pa s, |k2| = {kk['abs'][0]:.3f}, "
          f"lag = {np.degrees(kk['lag_rad'][0]):.2f} deg")
print(f"k2 limits: elastic {k2_el:.3f} (high f), fluid 3/2 (low f); computed {k2['abs'][-1]:.3f}, {k2['abs'][0]:.3f}")

# --- (g) steady hysteresis loops and the exact energy identity
eps0 = 1e-6
loops = [("1 Hz", 1.0), ("1 yr", 1 / YR), (r"$f=1/(2\pi\tau_M)$", 1 / (2 * np.pi * tau_M))]
L = [R.hysteresis_loop(m, eps0, 2 * np.pi * fv) for _, fv in loops]
for (lab, _), h in zip(loops, L):
    print(f"  loop {lab.replace('$', '').replace(chr(92), ''):18s}: dW/(2 pi W) = {h['Qinv_energy']:.5f}, M''/M' = {h['Qinv_spectral']:.5f}, "
          f"loop area / int adot^T H adot dt - 1 = {h['dW_loop']/h['dW_diss']-1:+.1e}")

# ================================================================ figure
fig, ax = plt.subplots(2, 4, figsize=(13.0, 6.0))
a = ax[0, 0]
a.loglog(m.tau_n[:-1], m.Delta_n[:-1] / G_U, ".", color=PAL[0], ms=3, label=r"relaxation $\Delta_n/G_U$")
a.loglog(m.tau_n[-1:], m.Delta_n[-1:] / G_U, "o", color=PAL[0], ms=6, mfc="none", label="Maxwell mode")
a.loglog(tr, dJ * G_U, ".", color=PAL[1], ms=3, label=r"retardation $\delta J_n G_U$")
a.set(xlabel=r"mode time constant $\tau_n$ (s)", ylabel="mode strength (dimensionless)", title="(a) normal modes",
      ylim=(1e-6, 30))
a.legend(loc="upper left", fontsize=7)

sel = np.unique(np.searchsorted(t_ode, np.logspace(-3, 15, 25)))
a = ax[0, 1]
a.semilogx(t, G_t, color=PAL[0], label="Prony sum (spectrum)")
a.semilogx(t_ode[sel], sig_ode[sel] / G_U, "o", mfc="none", mec=INK2, ms=4, label="time-stepped ODE")
a.axvline(tau_M, color=INK2, lw=0.7, ls=":"); a.text(tau_M, 0.95, r" $\tau_M$", color=INK2, fontsize=8, va="top")
a.set(xlabel="time after strain step (s)", ylabel=r"$G(t)/G_U$", title="(b) stress relaxation", ylim=(0, 1.05))
a.legend(loc="lower left", fontsize=7)

a = ax[0, 2]
a.loglog(t, J_t, color=PAL[1], label="retardation Prony sum")
a.loglog(t_ode[sel], eps_ode[sel], "o", mfc="none", mec=INK2, ms=4, label="time-stepped ODE")
a.loglog(t[t > 1e12], t[t > 1e12] / tau_M, color=INK2, lw=0.8, ls=":", label=r"steady flow $t/\tau_M$")
a.set(xlabel="time after stress step (s)", ylabel=r"$J(t)\,G_U$", title="(c) creep", ylim=(0.8, 1e3))
a.legend(loc="upper left", fontsize=7)

a = ax[0, 3]
a.semilogx(f, Mp, color=PAL[2])
a.set(xlabel="frequency f (Hz)", ylabel=r"storage modulus $M'(f)/G_U$", title="(d) dispersion", ylim=(0, 1.05))

a = ax[1, 0]
a.loglog(f, q, color=PAL[3])
a.axvspan(1e-3, 1.0, color="#eeeeea", lw=0, zorder=0); a.text(3e-2, 2e-3, "lab\nband", ha="center", fontsize=7, color=INK2)
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}=M''/M'$", title="(e) attenuation", ylim=(1e-3, 30))

a = ax[1, 1]
a.loglog(f, eta_star, color=PAL[4], label=r"$|\eta^*|=|M^*|/\omega$")
a.axhline(eta, color=INK2, lw=0.8, ls=":", label=r"$\eta_{ss}=\Sigma\Delta_n\tau_n$")
a.loglog(f[f > 1e-6], G_U / w[f > 1e-6], color=INK2, lw=0.8, ls="--", label=r"elastic $G_U/\omega$")
a.set(xlabel="frequency f (Hz)", ylabel=r"$|\eta^*|$ (Pa s)", title="(f) complex viscosity")
a.legend(loc="lower left", fontsize=7)

a = ax[1, 2]
for (lab, _), h, c in zip(loops, L, PAL):
    x = np.append(h["eps"], h["eps"][0]) / eps0; y = np.append(h["sigma"], h["sigma"][0]) / (G_U * eps0)
    a.plot(x, y, color=c, lw=1.3, label=f"{lab}: $Q^{{-1}}$ = {h['Qinv_spectral']:.3f}")
a.set(xlabel=r"strain $\varepsilon/\varepsilon_0$", ylabel=r"stress $\sigma/(G_U\varepsilon_0)$",
      title=r"(g) hysteresis: area $=\pi M''\varepsilon_0^2$", xlim=(-1.1, 1.1), ylim=(-1.15, 1.6))
a.legend(loc="upper left", fontsize=7)

a = ax[1, 3]
a.semilogx(f, k2["abs"], color=PAL[5], label=r"$|k_2|$ (left axis)")
a.axhline(1.5, color=INK2, lw=0.7, ls=":"); a.axhline(k2_el, color=INK2, lw=0.7, ls=":")
a.text(1e-10, 1.45, "fluid limit 3/2", fontsize=7, color=INK2, va="top")
a.text(1e1, k2_el + 0.04, "elastic limit", fontsize=7, color=INK2, ha="right")
a.set(xlabel="forcing frequency f (Hz)", ylabel=r"$|k_2|$", title=r"(h) tidal Love number $k_2$ (illustrative body)",
      ylim=(0.2, 1.62))
b = a.twinx()
b.semilogx(f, np.degrees(k2["lag_rad"]), color=PAL[6], ls="--", label=r"lag $-\arg k_2$ (right axis)")
b.set_ylabel("tidal lag (degrees)", color=PAL[6]); b.spines["right"].set_visible(True); b.grid(False)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7, bbox_to_anchor=(1.0, 0.66))
fig.suptitle("One pair of potentials, every response function: OlivineJF10 at 1600 K, 4.7 GPa, 5 mm", fontsize=10)
fig.tight_layout()
save(fig, "26_readouts_one_potential")
