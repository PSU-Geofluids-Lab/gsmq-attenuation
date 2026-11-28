"""
Demo 36 -- One spectrum at many temperatures, grain sizes and water contents; recovering E_a from data.

Run (from the repository root):  python demos/36_arrhenius_and_scaling.py
Physics: for a linear GSM, multiplying every relaxation time by one factor a is exact time-temperature
superposition: M(w; T) = M(a_T w; T_ref), so Q^-1(f; T) = Q^-1(a_T f; T_ref). Thermally activated mechanisms give
    a_T = exp[(E_a/R)(1/T - 1/T_ref)]                      (gsmq.arrhenius_shift; E_a includes P V* at pressure),
and similar power-law shifts model grain size, tau ~ d^m (gsmq.grainsize_shift), and water, tau ~ C_OH^-r
(gsmq.water_shift; the water sensitivity of olivine Q is debated). A uniform shift is exact only if every mode shares
the same scaling: in Jackson & Faul (2010) the band scales with d^1.19 but the Maxwell time with d^3, so a grain-size
shift is exact in the band and wrong at low frequency. Conversely gsmq.fit_arrhenius_spectrum fits ONE reference
spectrum and E_a jointly to Q^-1(f) measured at several temperatures, and predicts a held-out temperature.
Related: Paper 1 Section on scaling / inversion (third inverse problem of the SI); docs/models/olivine_jf10.md;
demos 06, 11; API gsmq.scaling, gsmq.learned.fit_arrhenius_spectrum.
Figure: demos/figs/36_arrhenius_and_scaling.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from _plotstyle import save, plt, PAL, INK2

P, d0, T_ref = 3e9, 5e-3, 1500.0
R_GAS = 8.314
Ea_eff = 303e3 + P * 10e-6                      # JF10 bg_only: E = 303 kJ/mol, V* = 10 cm^3/mol, so E + P V* at 3 GPa
ref = gsmq.OlivineJF10(T=T_ref, P=P, d=d0)
f = np.logspace(-12, 2, 350); w = 2 * np.pi * f
Ts = [1300.0, 1400.0, 1500.0, 1600.0, 1700.0]
print(f"reference: OlivineJF10 at {T_ref:g} K, {P/1e9:g} GPa, {d0*1e3:g} mm; effective E_a = E + P V* = {Ea_eff/1e3:.0f} kJ/mol")
shifted = {}
for T in Ts:
    aT = gsmq.arrhenius_shift(T, T_ref, Ea_R=Ea_eff / R_GAS)
    a0 = gsmq.arrhenius_shift(T, T_ref)          # default E_a/R (303 kJ/mol, pressure term omitted)
    direct = gsmq.OlivineJF10(T=T, P=P, d=d0)
    shifted[T] = (ref.Qinv(w, tau_scale=aT), direct.Qinv(w))
    print(f"  T = {T:g} K: a_T = {aT:.3e}; shifted vs direct max rel. diff {np.max(np.abs(shifted[T][0]/shifted[T][1]-1)):.1e}"
          f" (with the default P-free E_a: {np.max(np.abs(ref.Qinv(w, tau_scale=a0)/shifted[T][1]-1)):.2f})")

ds = [1e-3, 5e-3, 2e-2]
gs = {}
for d in ds:
    ad = gsmq.grainsize_shift(d, d_ref=d0, m=1.19)
    gs[d] = (ref.Qinv(w, tau_scale=ad), gsmq.OlivineJF10(T=T_ref, P=P, d=d).Qinv(w))
    band = (f > 1e-3) & (f < 1)
    print(f"  d = {d*1e3:g} mm: uniform shift (d/d0)^1.19 = {ad:.3f}; vs direct, max rel. diff in 1 mHz-1 Hz "
          f"{np.max(np.abs(gs[d][0][band]/gs[d][1][band]-1)):.1e}, at {f[0]:.0e} Hz {abs(gs[d][0][0]/gs[d][1][0]-1):.2f}")
waters = [50.0, 500.0, 5000.0]
wq = {c: ref.Qinv(w, tau_scale=gsmq.water_shift(c, C_OH_ref=50.0, r=1.0)) for c in waters}
for c in waters:
    print(f"  water C_OH = {c:g} ppm H/Si: tau shift {gsmq.water_shift(c):.3g}, Q^-1(1 Hz) = {np.interp(0, np.log10(f), wq[c]):.4f}")

# ---------------------------------------------------------------- joint inversion for one spectrum + E_a
f_obs = np.logspace(-3, 0, 8); w_obs = 2 * np.pi * f_obs
T_fit, T_hold = [1350.0, 1450.0, 1550.0, 1650.0], 1700.0
rng = np.random.default_rng(1)
q_obs = [gsmq.OlivineJF10(T=T, P=P, d=d0).Qinv(w_obs) * np.exp(0.03 * rng.standard_normal(f_obs.size)) for T in T_fit]
fit = gsmq.fit_arrhenius_spectrum(T_fit, w_obs, q_obs, T_ref=T_ref, tau_min=1e-3, tau_max=1e7, n_modes=25, smooth=0.03)
q_hold_true = gsmq.OlivineJF10(T=T_hold, P=P, d=d0).Qinv(w_obs)
q_hold_pred = fit["predict"](T_hold).Qinv(w_obs)
print(f"fit_arrhenius_spectrum (4 temperatures, 8 frequencies, 3% noise): E_a = {fit['Ea_kJ']:.1f} kJ/mol "
      f"(truth {Ea_eff/1e3:.0f}), rms ln misfit = {fit['rms_logQ']:.3f}; held-out {T_hold:g} K prediction: "
      f"max |ln(Q_pred/Q_true)| = {np.max(np.abs(np.log(q_hold_pred/q_hold_true))):.3f}")

# ================================================================ figure
fig, ax = plt.subplots(2, 2, figsize=(9.8, 7.0))
a = ax[0, 0]
for k, T in enumerate(Ts):
    a.loglog(f, shifted[T][0], color=PAL[k], label=f"{T:g} K")
    a.loglog(f[::25], shifted[T][1][::25], "o", mfc="none", mec=PAL[k], ms=4)
a.plot([], [], "o", mfc="none", mec=INK2, label="direct OlivineJF10(T)")
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$",
      title=f"(a) temperature: {T_ref:g} K spectrum shifted by $a_T$", ylim=(1e-3, 30))
a.legend(loc="upper right", fontsize=7, ncol=2)

a = ax[0, 1]
for k, d in enumerate(ds):
    a.loglog(f, gs[d][0], color=PAL[k], label=f"d = {d*1e3:g} mm, uniform shift $(d/d_0)^{{1.19}}$")
    a.loglog(f, gs[d][1], color=PAL[k], ls=":", lw=2.2)
a.plot([], [], color=INK2, ls=":", lw=2.2, label="direct (Maxwell time scales as $d^3$)")
a.axvspan(1e-3, 1.0, color="#eeeeea", lw=0, zorder=0)
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title=f"(b) grain size at {T_ref:g} K", ylim=(1e-3, 30))
a.legend(loc="upper right", fontsize=7)

a = ax[1, 0]
for k, c in enumerate(waters):
    a.loglog(f, wq[c], color=PAL[k], label=f"$C_{{OH}}$ = {c:g} ppm H/Si (shift {gsmq.water_shift(c):.3g})")
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title=r"(c) water: $\tau\propto C_{OH}^{-1}$ (flow-law route)",
      ylim=(1e-3, 30))
a.legend(loc="upper right", fontsize=7)

a = ax[1, 1]
ff = np.logspace(-4, 1, 150)
for k, (T, q) in enumerate(zip(T_fit, q_obs)):
    a.loglog(f_obs, q, "o", mfc="none", mec=PAL[k], ms=5)
    a.loglog(ff, fit["predict"](T).Qinv(2 * np.pi * ff), color=PAL[k], label=f"{T:g} K (fitted)")
a.loglog(ff, fit["predict"](T_hold).Qinv(2 * np.pi * ff), color=PAL[4], ls="--", label=f"{T_hold:g} K (predicted)")
a.loglog(f_obs, q_hold_true, "s", color=PAL[4], ms=4, label=f"{T_hold:g} K truth (held out)")
a.plot([], [], "o", mfc="none", mec=INK2, label="data, 3% noise")
a.text(0.03, 0.04, f"recovered $E_a$ = {fit['Ea_kJ']:.0f} kJ/mol (truth {Ea_eff/1e3:.0f})", transform=a.transAxes,
       fontsize=8, color=INK2)
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title="(d) joint fit: one spectrum + $E_a$ (fit_arrhenius_spectrum)",
      ylim=(5e-5, 3))
a.legend(loc="upper right", fontsize=6.8)
fig.suptitle("Relaxation-time scaling of one GSM spectrum, and recovering the activation energy (gsmq.scaling)",
             fontsize=10)
fig.tight_layout()
save(fig, "36_arrhenius_and_scaling")
