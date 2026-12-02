"""
Fig. 2 (proposed replacement) -- One potential, every read-out.

ONE object: broadband olivine (OlivineJF10, JF10 bg_only + Maxwell, exact GSM) at the Paper-1 reference
state of config/params.toml [jf10] (T_sens, P, d, ntau). It is built once; every panel is a read-out of
that object's matrices (K, H, B, C_u) or of the spectrum they generate, never a re-fit.

  (a) the potentials' normal modes: relaxation strengths Delta_n (density per ln tau), retardation
      strengths, the Maxwell mode; sum rule sum Delta_n = C_u - C_r (= C_u, a fluid)
  (b) stress relaxation G(t) after a strain step  -- spectral Prony sum (line) vs time-stepped ODE (dots)
  (c) creep J(t) after a stress step               -- retardation Prony sum (line) vs ODE (dots)
  (d) dispersion M'(f)/G_U and loss Q^-1(f), lab to GIA bands
  (e) complex viscosity |eta*(f)| -> eta_ss
  (f) tidal Love number k2 of an illustrative homogeneous incompressible Earth-sized sphere: |k2|, lag
  (g) steady stress-strain hysteresis loops at three frequencies; loop area = pi M'' eps0^2
  (h) energy budget over one cycle: work in = Delta Psi + dissipated;  dW/(2 pi W) = Q^-1
  (i) forward model: arbitrary strain history time-stepped from H adot + K a = -B eps (dots) vs
      Boltzmann superposition over the spectrum (line)

Output: build/fig02_readouts.{pdf,png,json}.  JSON holds every number for macros + consistency residuals.
"""
from __future__ import annotations
import json, pathlib, sys, time
try:
    import tomllib
except ModuleNotFoundError:                              # py<3.11
    import tomli as tomllib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402
from gsmq import readouts as R  # noqa: E402
import figstyle as fs  # noqa: E402

CFG = tomllib.loads((ROOT / "config" / "params.toml").read_text())
jc = CFG["jf10"]
T0, P0, d0 = jc["T_sens"], jc["P"], jc["d"]
F_M2 = CFG["tides"]["f_M2"]
YR = 3.15576e7                                           # Julian year [s]
# Illustrative body for the tidal read-out (panel f): homogeneous, incompressible, self-gravitating sphere
# of Earth's radius and mean density made entirely of the reference-state material (Kelvin's problem).
BODY = dict(rho=5514.0, radius=6.371e6)

fs.apply()
m = gsmq.OlivineJF10(T=T0, P=P0, d=d0, fit=jc["fit"], ntau=jc["ntau"])   # <- THE object
G_U = m.C_u
tr, dJ, eta = m.retardation_spectrum()
tau_M = eta / G_U
out = dict(state=dict(T_K=T0, P_Pa=P0, d_m=d0, fit=jc["fit"], ntau=jc["ntau"], n_dof=int(m.n_dof)),
           G_U_Pa=G_U, C_relax_Pa=m.C_relax, tau_L_s=m.tau_L, tau_H_s=m.tau_H, tau_M_s=tau_M, eta_ss_Pa_s=eta)
chk = {}

# ------------------------------------------------------------------ consistency checks on the object
chk["sum_rule_BKB_vs_sumDelta_rel"] = float(m._check_sum_rule())
I, S, r = R.loss_integral_sum_rule(m)
chk["KK_loss_integral_rel"] = r                          # (2/pi) int M'' dln w  vs  sum Delta_n
chk["eta_ss_sumDeltaTau_vs_input_rel"] = abs(float(np.sum(m.Delta_n * m.tau_n)) - m.eta_ss) / m.eta_ss
fq = np.logspace(-15, 2, 69)
Mm = R.modulus_matrix_route(m, 2 * np.pi * fq); Ms = m.complex_modulus(2 * np.pi * fq)
chk["M_matrix_vs_spectral_maxrel"] = float(np.max(np.abs(Mm - Ms) / np.abs(Ms)))
chk["M_times_J_minus_1_max"] = float(np.max(np.abs(Ms * (1 / G_U + np.sum(dJ[None] / (1 + 1j * 2 * np.pi * fq[:, None] * tr[None]), 1)
                                                         + 1 / (1j * 2 * np.pi * fq * eta)) - 1)))
chk["passivity_min_Mpp_over_Gu"] = float(np.min(m.M_double_prime(2 * np.pi * np.logspace(-18, 4, 2000))) / G_U)
out["sum_Delta_over_Gu"] = S / G_U
out["maxwell_mode"] = dict(tau_s=float(m.tau_n[-1]), Delta_over_Gu=float(m.Delta_n[-1] / G_U))

# ------------------------------------------------------------------ (b,c) step responses: spectral vs ODE
npd = 100                                                # ODE grid points per decade (TR-BDF2, 2nd order)
def grid(npd):
    return np.concatenate([[0.0], np.logspace(-6, 15.5, int(21.5 * npd) + 1)])
t_ode = grid(npd)
t0 = time.time()
sig_ode, _ = R.forward_strain_ode(m, t_ode, lambda s: 1.0)
eps_ode, _ = R.forward_stress_ode(m, t_ode, lambda s: G_U)             # stress step sigma = G_U
t_run = time.time() - t0
G_spec = R.relaxation_modulus(m, t_ode); J_spec = R.creep_compliance(m, t_ode) * G_U
sig2, _ = R.forward_strain_ode(m, grid(2 * npd), lambda s: 1.0)
chk["relax_ODE_vs_spectral_max_over_Gu"] = float(np.max(np.abs(sig_ode - G_spec)) / G_U)
chk["creep_ODE_vs_spectral_maxrel"] = float(np.max(np.abs(eps_ode - J_spec) / J_spec))
chk["relax_ODE_grid_convergence_ratio"] = float(np.max(np.abs(sig_ode - G_spec)) /
                                              np.max(np.abs(sig2 - R.relaxation_modulus(m, grid(2 * npd)))))
chk["ODE_points_per_decade"] = npd; chk["ODE_runtime_s"] = t_run

t = np.logspace(-4, 15.5, 800)
G = R.relaxation_modulus(m, t) / G_U
J = R.creep_compliance(m, t) * G_U
out["G_over_Gu"] = {f"{x:g}s": float(R.relaxation_modulus(m, [x])[0] / G_U) for x in (1.0, 1e3, YR, 1e3 * YR)}
out["J_Gu"] = {f"{x:g}s": float(R.creep_compliance(m, [x])[0] * G_U) for x in (1.0, 1e3, YR, 1e3 * YR)}

# ------------------------------------------------------------------ (d,e,f) frequency read-outs
f = np.logspace(-15, 2, 700); w = 2 * np.pi * f
Mp = m.M_prime(w) / G_U; q = m.Qinv(w)
eta_star = np.abs(R.complex_viscosity(m, w))
k2 = R.love_k2_homogeneous(m, w, **BODY)
k2_el = 1.5 / (1 + 19 * G_U / (2 * BODY["rho"] * k2["g"] * BODY["radius"]))
fpts = {"1Hz": 1.0, "0.01Hz": 0.01, "M2": F_M2, "1yr": 1 / YR, "1kyr": 1 / (1e3 * YR), "100kyr": 1 / (1e5 * YR)}
out["readouts_at"] = {}
for k, fv in fpts.items():
    wv = 2 * np.pi * fv; kk = R.love_k2_homogeneous(m, wv, **BODY)
    out["readouts_at"][k] = dict(f_Hz=fv, Qinv=float(m.Qinv(wv)[0]), Mprime_over_Gu=float(m.M_prime(wv)[0] / G_U),
                                 abs_eta_star_Pa_s=float(np.abs(R.complex_viscosity(m, wv))[0]),
                                 k2_abs=float(kk["abs"][0]), k2_lag_deg=float(np.degrees(kk["lag_rad"][0])),
                                 k2_Q=float(kk["Q_k"][0]))
out["k2"] = dict(body=BODY, g=k2["g"], elastic_limit=k2_el, fluid_limit=1.5,
                 max_lag_deg=float(np.degrees(k2["lag_rad"].max())), f_max_lag_Hz=float(f[np.argmax(k2["lag_rad"])]),
                 abs_at_fmin=float(k2["abs"][0]), abs_at_fmax=float(k2["abs"][-1]))
chk["k2_highf_vs_elastic_rel"] = abs(float(k2["abs"][-1]) - k2_el) / k2_el
chk["k2_lowf_vs_fluid_rel"] = abs(float(k2["abs"][0]) - 1.5) / 1.5
chk["k2_passive_min_minusImk2"] = float(k2["minus_imag"].min())
chk["eta_star_lowf_vs_eta_ss_rel"] = abs(eta_star[0] - eta) / eta

# ------------------------------------------------------------------ (g,h) hysteresis and energy
eps0 = 1e-6
loops = [("1 Hz", 1.0), ("1 yr", 1 / YR), (r"$1/(2\pi\tau_M)$", 1 / (2 * np.pi * tau_M))]
L = [R.hysteresis_loop(m, eps0, 2 * np.pi * fv, n=1440) for _, fv in loops]
out["loops"] = []
for (lab, fv), h in zip(loops, L):
    out["loops"].append(dict(label=lab, f_Hz=fv, Qinv=h["Qinv_spectral"], Mprime_over_Gu=float(h["M"].real / G_U),
                             dW_over_halfGuEps2=h["dW_loop"] / (0.5 * G_U * eps0 ** 2),
                             W_over_halfGuEps2=h["W"] / (0.5 * G_U * eps0 ** 2),
                             psi_max_over_W=h["psi_max"] / h["W"]))
    k = lab.replace("$", "").replace("\\", "")
    chk[f"energy_identity_rel[{k}]"] = abs(h["Qinv_energy"] - h["Qinv_spectral"]) / h["Qinv_spectral"]
    chk[f"loop_area_vs_dissipation_rel[{k}]"] = abs(h["dW_loop"] - h["dW_diss"]) / h["dW_theory"]
    chk[f"W_eq_2meanPsi_rel[{k}]"] = abs(h["W_mean2"] - h["W"]) / h["W"]
    chk[f"min_dissipation_rate[{k}]"] = float(h["diss_rate"].min())
hE = L[1]                                                # energy budget panel: the 1-yr cycle
dt = hE["t"][1] - hE["t"][0]
epsdot = -eps0 * hE["omega"] * np.sin(hE["omega"] * hE["t"])
W_in = np.concatenate([[0], np.cumsum(0.5 * (hE["sigma"][1:] * epsdot[1:] + hE["sigma"][:-1] * epsdot[:-1]) * dt)])
W_d = np.concatenate([[0], np.cumsum(0.5 * (hE["diss_rate"][1:] + hE["diss_rate"][:-1]) * dt)])
dPsi = hE["psi"] - hE["psi"][0]
chk["energy_balance_Win_minus_dPsi_minus_Wd_max_over_dW"] = float(np.max(np.abs(W_in - dPsi - W_d)) / hE["dW_theory"])

# ------------------------------------------------------------------ (i) forward model, arbitrary history
t_r, t_h, P_osc, t_end = 0.1 * YR, 2.0 * YR, 1.0 * YR, 6.0 * YR
def eps_hist(s):
    if s < t_r:
        return eps0 * s / t_r
    if s < t_h:
        return eps0
    return eps0 * (1.0 + 0.5 * np.sin(2 * np.pi * (s - t_h) / P_osc))
# fine grid (for both routes), refined near t=0 where the fast band modes act
ti = np.unique(np.concatenate([[0.0], np.logspace(-4, np.log10(t_end), 1500), np.linspace(0, t_end, 3001), [t_r, t_h]]))
sig_i_ode, _ = R.forward_strain_ode(m, ti, eps_hist)
eps_i = np.array([eps_hist(s) for s in ti])
sig_i_sp = R.boltzmann_stress_spectral(m, ti, eps_i)
chk["history_ODE_vs_spectral_max_over_GuEps0"] = float(np.max(np.abs(sig_i_ode - sig_i_sp)) / (G_U * eps0))
out["history"] = dict(t_ramp_yr=t_r / YR, t_hold_yr=t_h / YR, P_osc_yr=P_osc / YR, t_end_yr=t_end / YR,
                      sigma_over_GuEps0_end_ramp=float(np.interp(t_r, ti, sig_i_sp) / (G_U * eps0)),
                      sigma_over_GuEps0_end_hold=float(np.interp(t_h, ti, sig_i_sp) / (G_U * eps0)))
out["checks"] = chk

# =================================================================== figure
TB = {"seismic": (1e-3, 10.0), "tidal": (1e-6, 3e-5), "postseismic": (1e-9, 1e-6), "GIA": (1e-12, 1e-9)}


BAND2 = "#e2e1dc"                                   # darker tone: adjacent windows alternate BAND / BAND2
TONE = {"GIA": BAND2, "postseismic": fs.BAND, "tidal": BAND2, "seismic": fs.BAND}
LABEL_SHIFT = {"postseismic": 0.25}                   # keep the label clear of the tau_H line (time axis)


def fbands(ax):
    """Observation windows on a FREQUENCY axis, adjacent windows in alternating tones with white boundaries."""
    for k, (lo, hi) in TB.items():
        ax.axvspan(lo, hi, color=TONE[k], zorder=0, lw=0)
        for x in (lo, hi):
            ax.axvline(x, color="white", lw=0.6, zorder=0.5)


def tbands(ax, label=True, y=0.03, va="bottom"):
    """Observation windows on a TIME axis (t = 1/f of the frequency bands), tones as in fbands."""
    for k, (lo, hi) in TB.items():
        ax.axvspan(1 / hi, 1 / lo, color=TONE[k], zorder=0, lw=0)
        for x in (1 / hi, 1 / lo):
            ax.axvline(x, color="white", lw=0.6, zorder=0.5)
        if label:
            ax.text(np.sqrt(1 / (lo * hi)) * LABEL_SHIFT.get(k, 1.0), y, k, transform=ax.get_xaxis_transform(),
                    ha="center", va=va, rotation=90, fontsize=8, color=fs.MUTED)


def lab_bar(ax, y=0.985, time_axis=False, text=True):
    lo, hi = 1e-3, 1.0                                    # forced-oscillation band, periods 1-1000 s (JF10)
    if time_axis:
        lo, hi = 1.0, 1e3
    ax.plot([lo, hi], [y, y], transform=ax.get_xaxis_transform(), color=fs.SERIES[2], lw=2.2, solid_capstyle="butt",
            clip_on=False)
    if text:
        ax.text(hi * 2, y, "lab", transform=ax.get_xaxis_transform(), color=fs.SERIES[2], fontsize=8, va="center")


FW, FH = fs.WIDTH_2COL, 6.35   # height fits a GJI page with the caption
fig = plt.figure(figsize=(FW, FH))
gs = GridSpec(3, 3, figure=fig, left=0.105, right=0.975, top=0.965, bottom=0.07, wspace=0.42, hspace=0.62)
C0, C1, C2 = fs.SERIES[0], fs.SERIES[1], fs.SERIES[2]
DOT = dict(ls="none", marker="o", ms=2.6, mfc="none", mew=0.7)

# (a) spectrum
a = fig.add_subplot(gs[0, 0])
band = m.tau_n < 10 * m.tau_H
tb, db = fs.density_per_lntau(m.tau_n[band], m.Delta_n[band] / G_U)
trr, drr = fs.density_per_lntau(tr, dJ * G_U)
a.loglog(tb, db, color=C0, ls=fs.STYLES[0])
a.loglog(trr, drr, color=C1, ls=fs.STYLES[1])
tmx, dmx = m.tau_n[~band], m.Delta_n[~band] / G_U
a.vlines(tmx, 1e-6, dmx, color=C0, lw=1.2); a.plot(tmx, dmx, "o", color=C0, ms=3.5)
a.text(1e3, 5e-3, r"relaxation $\Delta_n/G_U$", fontsize=8, color=C0)
a.text(1e-2, 0.6, r"retardation $\delta J_n G_U$", fontsize=8, color=C1, ha="left")
a.annotate(f"Maxwell mode (discrete):\ntotal strength {dmx.sum():.2f}$\\,G_U$", (tmx[0], dmx[0]), xytext=(-3, 7), textcoords="offset points",
           ha="right", va="bottom", fontsize=8, color=fs.INK2)
a.text(0.19, 0.04, r"$\Sigma_n\Delta_n=\mathbf{B}^{T}\mathbf{K}^{-1}\mathbf{B}=C_u-C_r$" + "\n"
       + r"$C_u=G_U$, $C_r=0$ (fluid)" + "\n"
       + rf"sum-rule resid. {max(chk['sum_rule_BKB_vs_sumDelta_rel'], 1e-16):.0e}",
       transform=a.transAxes, fontsize=8, color=fs.INK2, va="bottom")
a.set(xlabel=r"time constant $\tau$ (s)", ylabel=r"strength per $\ln\tau$ (stem: total)", ylim=(1e-6, 40), xlim=(1e-3, 1e14),
      title="(a) normal modes")

# (b) relaxation
sel = np.unique(np.searchsorted(t_ode, np.logspace(-3, 15, 28)))
a = fig.add_subplot(gs[0, 1])
tbands(a)
a.semilogx(t, G, color=C0)
a.semilogx(t_ode[sel], sig_ode[sel] / G_U, color=C0, **DOT)
for tt, lab in ((m.tau_H, r"$\tau_H$"), (tau_M, r"$\tau_M$")):
    a.axvline(tt, color=fs.MUTED, lw=0.6, ls=":")
    a.text(tt, 0.93, lab, fontsize=8, color=fs.INK2, ha="right", va="top", transform=a.get_xaxis_transform())
lab_bar(a, time_axis=True)
a.set(xlabel="time after strain step (s)", ylabel=r"$G(t)/G_U$", ylim=(0, 1.05), xlim=(1e-4, 3e15),
      title="(b) stress relaxation")

# (c) creep
a = fig.add_subplot(gs[0, 2])
tbands(a, label=False)
a.loglog(t, J, color=C1, ls=fs.STYLES[1])
a.loglog(t_ode[sel], eps_ode[sel], color=C1, **DOT)
tt = np.logspace(12.5, 15.5, 10); a.loglog(tt, tt / tau_M, color=fs.MUTED, lw=0.8, ls=":")
a.text(10 ** 13.2, 60, r"$t/\tau_M$", fontsize=8, color=fs.INK2, ha="right")
for tt_, lab in ((m.tau_H, r"$\tau_H$"), (tau_M, r"$\tau_M$")):
    a.axvline(tt_, color=fs.MUTED, lw=0.6, ls=":")
    a.text(tt_, 0.93, lab, fontsize=8, color=fs.INK2, ha="right", va="top", transform=a.get_xaxis_transform())
a.text(1e-3, 1.25, r"$1/G_U$", fontsize=8, color=fs.INK2)
a.text(3e4, 3.0, r"$\approx 1/G_R^{\rm band}$", fontsize=8, color=fs.INK2)
lab_bar(a, time_axis=True)
a.set(xlabel="time after stress step (s)", ylabel=r"$J(t)\,G_U$", ylim=(0.9, 1e3), xlim=(1e-4, 3e15),
      title="(c) creep")

# (d) dispersion + loss, stacked (shared frequency axis)
sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.12)
a1 = fig.add_subplot(sub[0]); a2 = fig.add_subplot(sub[1], sharex=a1)
for a in (a1, a2):
    fbands(a)
    if a is a1:
        for nm, (lo, hi) in TB.items():
            a.text(np.sqrt(lo * hi), 0.03, {"postseismic": "post-\nseismic"}.get(nm, nm), transform=a.get_xaxis_transform(),
                   ha="center", va="bottom", rotation=90, fontsize=8, color=fs.MUTED, linespacing=0.9)
    lab_bar(a) if a is a1 else None
    a.axvline(F_M2, color=fs.MUTED, lw=0.6, ls=":")
a1.semilogx(f, Mp, color=fs.INK)
a1.set(ylabel=r"$M'/G_U$", ylim=(0, 1.08), title="(d) dispersion and loss", yticks=[0, 0.5, 1])
a1.tick_params(labelbottom=False)
a2.loglog(f, q, color=fs.INK)
a2.text(F_M2 * 1.6, 3.0, "M2", fontsize=8, color=fs.INK2, va="center")
a2.set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$", ylim=(1e-3, 10), xlim=(1e-15, 1e2))
a2.set_yticks([1e-3, 1e-2, 1e-1, 1])                    # no 10^1 label: it collided with the 0 of the panel above
a2.set_xticks([1e-15, 1e-10, 1e-5, 1])

# (e) complex viscosity
a = fig.add_subplot(gs[1, 1])
fbands(a)
a.loglog(f, eta_star, color=fs.INK)
a.axhline(eta, color=fs.MUTED, lw=0.6, ls=":")
a.text(1e-3, eta * 1.8, r"$\eta_{ss}=\Sigma_n\Delta_n\tau_n$", fontsize=8, color=fs.INK2, ha="center")
ff = np.logspace(-6, 2, 5); a.loglog(ff, G_U / (2 * np.pi * ff), color=fs.MUTED, lw=0.8, ls=":")
a.text(3e-2, G_U / (2 * np.pi * 3e-2) * 25, r"$G_U/\omega$", fontsize=8, color=fs.INK2)
a.set(xlabel="frequency (Hz)", ylabel=r"$|\eta^*|=|M^*|/\omega$ (Pa s)", xlim=(1e-15, 1e2), ylim=(1e9, 1e25),
      title="(e) complex viscosity")
a.set_xticks([1e-15, 1e-10, 1e-5, 1])

# (f) tidal Love number, stacked
sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 2], hspace=0.12)
a1 = fig.add_subplot(sub[0]); a2 = fig.add_subplot(sub[1], sharex=a1)
for a in (a1, a2):
    fbands(a)
    a.axvline(F_M2, color=fs.MUTED, lw=0.6, ls=":")
a1.semilogx(f, k2["abs"], color=fs.INK)
a1.axhline(1.5, color=fs.MUTED, lw=0.6, ls=":"); a1.axhline(k2_el, color=fs.MUTED, lw=0.6, ls=":")
a1.text(1e-14, 1.42, "fluid 3/2", fontsize=8, color=fs.INK2, va="top")
a1.text(3e1, k2_el + 0.06, "elastic", fontsize=8, color=fs.INK2, ha="right", va="bottom")
a1.set(ylabel=r"$|k_2|$", ylim=(0.35, 1.65), title=r"(f) Love number $k_2$ (illustrative)")
a1.tick_params(labelbottom=False)
a2.loglog(f, np.degrees(k2["lag_rad"]), color=fs.INK)
a2.set(xlabel="frequency (Hz)", ylabel=r"lag $-\arg k_2$ (°)", ylim=(1e-2, 1e2), xlim=(1e-15, 1e2))
a2.set_xticks([1e-15, 1e-10, 1e-5, 1])

# (g) hysteresis loops
a = fig.add_subplot(gs[2, 0])
cols = [C0, C1, C2]
for (lab, fv), h, c, ls in zip(loops, L, cols, fs.STYLES):
    x = np.append(h["eps"], h["eps"][0]) / eps0; y = np.append(h["sigma"], h["sigma"][0]) / (G_U * eps0)
    a.plot(x, y, color=c, ls=ls, lw=1.1, label=f"{lab}: $Q^{{-1}}$={h['Qinv_spectral']:.3f}")
a.legend(loc="upper left", fontsize=8, handlelength=2.2, borderaxespad=0.2, labelspacing=0.3)
a.set(xlabel=r"strain $\varepsilon/\varepsilon_0$", ylabel=r"stress $\sigma/(G_U\varepsilon_0)$", xlim=(-1.1, 1.1),
      ylim=(-1.15, 2.3), title="(g) hysteresis loops")
a.text(1.05, -1.1, r"loop area $=\pi M''\varepsilon_0^2$" + "\n" + r"slope $\approx M'/G_U$", fontsize=8, color=fs.INK2,
       va="bottom", ha="right")

# (h) energy budget over the 1-yr cycle
a = fig.add_subplot(gs[2, 1])
nrm = 0.5 * G_U * eps0 ** 2
ph = np.append(hE["phase"], 1.0)
def per(v): return np.append(v, v[0])
W_in_c = np.append(W_in, W_in[-1] + 0.5 * (hE["sigma"][-1] * epsdot[-1] + hE["sigma"][0] * epsdot[0]) * dt)
W_d_c = np.append(W_d, W_d[-1] + 0.5 * (hE["diss_rate"][-1] + hE["diss_rate"][0]) * dt)
a.plot(ph, per(hE["psi"]) / nrm, color=C0, ls=fs.STYLES[0], lw=1.1, label=r"free energy $\Psi$")
a.plot(ph, W_d_c / nrm, color=C1, ls=fs.STYLES[1], lw=1.1,
       label=r"dissipated, $\int\dot{\boldsymbol{\alpha}}^{T}\mathbf{H}\dot{\boldsymbol{\alpha}}\,dt$")
a.plot(ph, (W_in_c + hE["psi"][0]) / nrm, color=fs.INK, lw=0.8, ls=":", label=r"$\Psi(0)+\int\sigma\,d\varepsilon$")
a.legend(loc="upper left", fontsize=8, handlelength=2.2, borderaxespad=0.2, labelspacing=0.3)
a.text(0.02, 2.1, r"$\Delta W/2\pi W=$" + f"{hE['Qinv_energy']:.4f}\n" + r"$M''/M'=$" + f"{hE['Qinv_spectral']:.4f}"
       + "\n" + r"$W=2\langle\Psi\rangle=\frac{1}{2}M'\varepsilon_0^2$", fontsize=8, color=fs.INK2, va="top", ha="left")
a.set(xlabel=r"phase $t/T$ (1-yr cycle)", ylabel=r"energy / $\frac{1}{2}G_U\varepsilon_0^2$", xlim=(0, 1),
      ylim=(0, 3.4), title="(h) energy over one cycle")

# (i) forward model, arbitrary history
a = fig.add_subplot(gs[2, 2])
ty = ti / YR
a.plot(ty, eps_i / eps0, color=fs.MUTED, lw=0.8, ls=fs.STYLES[2])
a.plot(ty, sig_i_sp / (G_U * eps0), color=C0, lw=1.1)
k = np.unique(np.searchsorted(ti, np.linspace(0.05 * YR, t_end, 46)))
a.plot(ty[k], sig_i_ode[k] / (G_U * eps0), color=C0, **DOT)
from matplotlib.lines import Line2D  # noqa: E402
hi_ = [Line2D([], [], color=fs.MUTED, lw=0.8, ls=fs.STYLES[2]), Line2D([], [], color=C0, lw=1.1),
       Line2D([], [], color=C0, **DOT)]
a.legend(hi_, [r"imposed strain $\varepsilon/\varepsilon_0$",
               r"stress, $\int G(t-s)\,d\varepsilon(s)$",
               r"stress, ODE $\mathbf{H}\dot{\boldsymbol{\alpha}}+\mathbf{K}\boldsymbol{\alpha}=-\mathbf{B}\varepsilon$"],
         loc="upper left", fontsize=8, handlelength=2.0, frameon=True, framealpha=0.95, edgecolor=fs.GRID,
         borderaxespad=0.3, labelspacing=0.3)
a.set(xlabel="time (yr)", ylabel="normalised", xlim=(0, t_end / YR), ylim=(0, 3.3), title="(i) forward model, any history")
a.set_yticks([0, 0.5, 1, 1.5, 2])

(ROOT / "build").mkdir(exist_ok=True)
fig.savefig(ROOT / "build" / "fig02_readouts.pdf"); fig.savefig(ROOT / "build" / "fig02_readouts.png", dpi=200)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


(ROOT / "build" / "fig02_readouts.json").write_text(json.dumps(_clean(out), indent=1))
print(json.dumps(_clean(chk), indent=1))
