"""
Demo 16 -- The Andrade family as exact infinite GSM chains: Maxwell-Andrade (Tobie/Efroimsky compliance form),
pure Andrade (Mittag-Leffler relaxation), the pseudo-Andrade effective Maxwell body, Sundberg-Cooper, and a
gsmq re-drawing of Tobie et al. (2025) Fig. 3 (silicates).

Run (from the repository root):  python demos/16_andrade_family.py
Shows: (1) the GSM chain (retardation density C tau^alpha per d ln tau, geometric tail sums) reproduces
J*(w) = 1/G + beta Gamma(1+alpha)(i w)^-alpha + 1/(i w eta) and J(t) = 1/G + beta t^alpha + t/eta to ~1e-9;
(2) the relaxation spectrum is NOT a power law (pure Andrade: G(t) = G E_alpha(-c t^alpha)); (3) the beta <->
zeta map (beta G tau_M^alpha = zeta^-alpha); (4) the pseudo-Andrade Maxwell body matches the dissipation at
one tidal frequency only; (5) Sundberg-Cooper = Burgers + Andrade, one from_retardation call.
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq import rheology_library as rl
from _plotstyle import readout_figure, save, plt, PAL, INK2

G, ETA = 70e9, 1e20                      # T25 Fig. 3 silicates
tau_M = ETA / G
t = np.logspace(0, 13, 180)
f = np.logspace(-13, 1, 180)
w = 2 * np.pi * f

a2 = rl.AndradeCreepModel.from_tobie(G, ETA, 0.2)
a3 = rl.AndradeCreepModel.from_tobie(G, ETA, 0.3)
pure = rl.AndradeCreepModel(G, a3.beta, 0.3)                      # eta = inf
for m in (a2, a3):
    print(f"Maxwell-Andrade alpha={m.alpha}: {m.n_dof} internal variables; max |J*_GSM/J*_T25 - 1| = "
          f"{np.max(np.abs(m.compliance(w)/m.compliance_analytical(w)-1)):.1e}; J(t): "
          f"{np.max(np.abs(m.creep_function(t)/m.creep_analytical(t)-1)):.1e}; zeta = {m.zeta:.3f}")
g_ml = rl.andrade_relaxation_function(t[::12], G, pure.beta, 0.3)
print(f"pure Andrade G(t) vs Mittag-Leffler: max rel dev {np.max(np.abs(pure.relaxation_function(t[::12])/g_ml-1)):.1e}")
print("beta <-> zeta (Efroimsky 2012; T25 quote beta G tau_M^alpha = 0.1-10):")
for bn in (0.1, 1.0, 10.0):
    print(f"   beta G tau_M^alpha = {bn:5.1f}  ->  zeta = tau_A/tau_M = {bn ** (-1/0.3):.3g}  (alpha = 0.3)")

fig, ax = readout_figure(
    [dict(label=r"Maxwell-Andrade $\alpha$=0.2", model=a2, pub_J=a2.creep_analytical, pub_Jw=a2.compliance_analytical),
     dict(label=r"Maxwell-Andrade $\alpha$=0.3", model=a3, pub_J=a3.creep_analytical, pub_Jw=a3.compliance_analytical),
     dict(label=r"pure Andrade $\alpha$=0.3 ($\eta=\infty$)", model=pure, pub_J=pure.creep_analytical,
          pub_Jw=pure.compliance_analytical,
          pub_G=lambda tt: rl.andrade_relaxation_function(tt, G, pure.beta, 0.3))],
    t, f, r"Andrade (T25 silicates: G = 70 GPa, $\eta$ = 1e20 Pa s, $\beta = 1/(G\tau_M^\alpha)$)", every=10)
save(fig, "16_andrade", "andrade")

# spectra: retardation (power law) vs relaxation (Mittag-Leffler, not a power law)
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
dlnr = np.log(pure.tau_ret[2] / pure.tau_ret[1])
ax[0].loglog(pure.tau_ret[1:], pure.dJ_ret[1:] / dlnr * G, color=PAL[0], label=r"retardation $G_U\,\delta J/d\ln\tau$")
dln = np.gradient(np.log(pure.tau_n))
ax[0].loglog(pure.tau_n, pure.Delta_n / dln / G, color=PAL[1], label=r"relaxation $\Delta/(G_U\,d\ln\tau)$")
c = pure.beta * 0.8974706963062772 * G                             # beta Gamma(1.3) G
r = np.logspace(-14, 12, 300)
K = c / np.pi * r ** 0.3 * np.sin(0.3 * np.pi) / (r ** 0.6 + 2 * c * r ** 0.3 * np.cos(0.3 * np.pi) + c * c)
ax[0].loglog(1 / r, K, "o", ms=4, mfc="none", mec=PAL[1], markevery=12, label="Mittag-Leffler (exact)")
ax[0].set(xlabel=r"$\tau$ (s)", ylabel="density per $d\\ln\\tau$", title="(a) pure Andrade: two spectra",
          ylim=(1e-4, 1e3), xlim=(1e-8, 1e16))
ax[0].legend(loc="upper left")
Nlist = [2, 4, 8, 16]
errs = [np.max(np.abs((m := rl.AndradeCreepModel.from_tobie(G, ETA, 0.3, per_decade=pdn)).compliance(w)
                      / m.compliance_analytical(w) - 1)) for pdn in Nlist]
ax[1].semilogy(Nlist, errs, "o-", color=PAL[0])
ax[1].set(xlabel="modes per decade", ylabel=r"max $|J^*_{GSM}/J^*-1|$ ($10^{-13}$-10 Hz)",
          title="(b) grid density (window 1e-12-1e16 s)")
tmaxs = np.array([1e10, 1e12, 1e14, 1e16])
for lab, tails, col, mk in (("tail sums (default)", True, PAL[0], "o-"), ("plain truncation", False, PAL[1], "s--")):
    e = [np.max(np.abs((m := rl.AndradeCreepModel.from_tobie(G, ETA, 0.3, tau_max=tm, tails=tails)).compliance(w)
                       / m.compliance_analytical(w) - 1)) for tm in tmaxs]
    ax[2].loglog(tmaxs, e, mk, color=col, label=lab)
ax[2].set(xlabel=r"$\tau_{max}$ (s)", ylabel=r"max $|J^*_{GSM}/J^*-1|$", title="(c) window (10 modes/decade)")
ax[2].legend(loc="lower left")
fig.tight_layout()
save(fig, "16_andrade_spectra", "andrade_spectra")

# pseudo-Andrade contrast
w0 = 2 * np.pi / (12.42 * 3600.0)
pm = rl.pseudo_andrade_maxwell(a3, w0)
print(f"pseudo-Andrade at M2: eta_eff = {pm.eta:.2e} Pa s (vs eta = {ETA:.0e}); Im G ratio at M2 = "
      f"{pm.M_double_prime(np.array([w0]))[0]/a3.M_double_prime(np.array([w0]))[0]:.6f}, at 10x M2 = "
      f"{pm.M_double_prime(np.array([10*w0]))[0]/a3.M_double_prime(np.array([10*w0]))[0]:.3f}")
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.3))
ax[0].loglog(f, a3.M_double_prime(w) / 1e9, color=PAL[0], label="Andrade (GSM chain)")
ax[0].loglog(f, pm.M_double_prime(w) / 1e9, color=PAL[1], label=r"pseudo-Andrade Maxwell, $\eta_{eff}$ at M2")
ax[0].axvline(w0 / 2 / np.pi, color=INK2, lw=0.8, ls=":"); ax[0].text(w0 / 2 / np.pi * 1.3, 2e-6, "M2", color=INK2)
ax[0].set(xlabel="frequency f (Hz)", ylabel=r"loss modulus $\mathrm{Im}\,G$ (GPa)", ylim=(1e-7, 1e2),
          title="(a) same dissipation at one frequency")
ax[0].legend(loc="lower left")
tt = np.logspace(0, 9, 150)
ax[1].loglog(tt, a3.creep_function(tt) * G, color=PAL[0], label="Andrade: transient memory")
ax[1].loglog(tt, pm.creep_function(tt) * G, color=PAL[1], label="pseudo-Andrade: none")
ax[1].set(xlabel="time t (s)", ylabel=r"creep $J(t)\,G_U$", title="(b) different time-domain response")
ax[1].legend(loc="upper left")
fig.tight_layout()
save(fig, "16_pseudo_andrade", "pseudo_andrade")

# Sundberg-Cooper
sc = rl.SundbergCooperModel(G, ETA, G, 7e16, 0.3, a3.beta)
bu = gsmq.BurgersModel(G, G, ETA, 7e16)
print(f"Sundberg-Cooper: {sc.n_dof} internal variables; max |J*_GSM/J*_T25 - 1| = "
      f"{np.max(np.abs(sc.compliance(w)/sc.compliance_analytical(w)-1)):.1e}; J(t): "
      f"{np.max(np.abs(sc.creep_function(t)/sc.creep_analytical(t)-1)):.1e}")
fig, ax = readout_figure(
    [dict(label="Sundberg-Cooper", model=sc, pub_J=sc.creep_analytical, pub_Jw=sc.compliance_analytical),
     dict(label="Burgers part", model=bu, pub_J=bu.creep_analytical, pub_Jw=bu.compliance_analytical),
     dict(label=r"Maxwell-Andrade part ($\alpha$=0.3)", model=a3)],
    t, f, r"Sundberg-Cooper = Burgers + Andrade in series (T25 silicates: $G_{SC}$ = 70 GPa, $\eta_{SC}$ = 7e16 Pa s)",
    every=10)
save(fig, "16_sundberg_cooper", "sundberg_cooper")

# T25 Fig. 3 (silicates) redrawn from gsmq objects
P = np.logspace(2, 11, 200); wp = 2 * np.pi / P
zoo = [("Maxwell", gsmq.MaxwellModel(G, ETA)), ("Burgers", bu), (r"Andrade $\alpha$=0.2", a2),
       (r"Andrade $\alpha$=0.3", a3), ("Sundberg-Cooper", sc)]
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.4))
for k, (lab, m) in enumerate(zoo):
    M = m.complex_modulus(wp)
    ax[0].semilogx(P / 86400, M.real / 1e9, color=PAL[k], label=lab)
    ax[1].loglog(P / 86400, M.imag / 1e9, color=PAL[k], label=lab)
# Earth tidal Q with 1-sigma ranges (T25 Fig. 3 caption, p. 11): 12.42 h 295 +- 65 (Ray et al. 2001),
# 13.66 d 115 +- 30 (Ding et al. 2021), 27.5 d 85 +- 25 (Zou et al. 2024). Plotted as Im G ~ G/Q with G = 70 GPa.
eb = []
for Pq, Q, dQ in ((12.42 / 24, 295, 65), (13.66, 115, 30), (27.5, 85, 25)):
    eb.append(ax[1].errorbar(Pq, 70 / Q, yerr=[[70 / Q - 70 / (Q + dQ)], [70 / (Q - dQ) - 70 / Q]], fmt="D",
                             color=INK2, ms=4.5, capsize=2, lw=1))
ax[1].legend([eb[0]], ["Earth tidal Q (T25 Fig. 3): 70 GPa/Q"], loc="upper left", fontsize=6.8)
ax[0].set(xlabel="period (days)", ylabel=r"Re $G$ (GPa)", title="(a) storage (T25 Fig. 3, silicates)")
ax[1].set(xlabel="period (days)", ylabel=r"Im $G$ (GPa)", title="(b) loss", ylim=(1e-5, 1e2))
ax[0].legend(loc="lower left")
fig.tight_layout()
save(fig, "16_tobie_zoo", "tobie_zoo")
