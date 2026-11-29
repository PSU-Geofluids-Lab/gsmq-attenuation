"""
Demo 35. Invert noisy Q(f) for an admissible spectrum: what the data window constrains, and what it does not.

Run (from the repository root):  python demos/35_synthetic_inversion_quick.py        (about 25 s: three nonlinear fits)
Physics: forward model -> data -> inversion -> response functions, with a KNOWN truth. Truth: broadband olivine
(OlivineJF10, 1600 K, 4.7 GPa, 5 mm). Data: Q^-1 at 13 frequencies in 1 mHz - 1 Hz (the laboratory / long-period
seismic band) with multiplicative log-normal noise of 1%, 5% and 20% (the same random draws scaled, so only the
amplitude differs). Inversion: gsmq.fit_admissible_spectrum, i.e. non-negative relaxation strengths Delta_n on a
fixed log-tau grid (1e-4 - 1e10 s) with total strength < C_u (admissible by construction), least squares in
ln Q^-1 plus a smoothness penalty proportional to the noise. Q^-1 fixes only Delta_n/C_u, so every response function is
normalised by C_u. Inside the window every fit reproduces the truth to about the noise; outside it (tides, years)
the fitted spectra are unconstrained and diverge, and so do the creep functions J(t) at long times: an admissible
fit is physically consistent, not automatically predictive. (The fitted models are also solids by construction,
sum Delta_n < C_u, with no steady viscosity; the truth reaches steady flow only beyond t ~ 1e12 s.)
Related: Paper 1 synthetic-inversion figure (repro/paper1/fig_synth_inversion.py, 50 draws per level);
docs/Q_to_potentials_primer.md; demos 08, 13; API gsmq.learned.fit_admissible_spectrum.
Figure: demos/figs/35_synthetic_inversion_quick.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq import readouts as R
from _plotstyle import save, plt, PAL, INK2

truth = gsmq.OlivineJF10(T=1600.0, P=4.7e9, d=5e-3, ntau=150)
f_obs = np.logspace(-3, 0, 13); w_obs = 2 * np.pi * f_obs
q_true_obs = truth.Qinv(w_obs)
xi = np.random.default_rng(2026).standard_normal(f_obs.size)     # common random numbers for all noise levels
levels = [0.01, 0.05, 0.20]
F = np.logspace(-10, 2, 300); W = 2 * np.pi * F
t = np.logspace(-2, 12, 200)
q_true = truth.Qinv(W)
J_true = R.creep_compliance(truth, t) * truth.C_u
fits = []
F_M2, F_YR = 2.2366e-5, 1 / 3.15576e7
for s in levels:
    q_obs = q_true_obs * np.exp(s * xi)
    m = gsmq.fit_admissible_spectrum(w_obs, q_obs, tau_min=1e-4, tau_max=1e10, n_modes=57, C_u=1.0,
                                     smooth=0.6 * s, seed=0)
    fits.append((s, q_obs, m))
    rms_in = np.sqrt(np.mean(np.log(m.Qinv(w_obs) / q_true_obs) ** 2))
    r = lambda fv: float(m.Qinv(np.array([2 * np.pi * fv]))[0] / truth.Qinv(np.array([2 * np.pi * fv]))[0])  # noqa: E731
    Jr = float(R.creep_compliance(m, [1e9])[0] * m.C_u / (R.creep_compliance(truth, [1e9])[0] * truth.C_u))
    print(f"noise {s:4.0%}: rms ln(Q_fit/Q_true) in window = {rms_in:.3f}; Q_fit/Q_true at 10 Hz = {r(10.0):.2g}, "
          f"M2 tide = {r(F_M2):.2g}, 1 yr = {r(F_YR):.2g}; J_fit/J_true at t = 1e9 s = {Jr:.2g}")

# ================================================================ figure
fig, ax = plt.subplots(2, 2, figsize=(9.8, 7.0))
a = ax[0, 0]
a.axvspan(f_obs[0], f_obs[-1], color="#eeeeea", lw=0, zorder=0)
a.loglog(F, q_true, color="k", lw=2.4, alpha=0.4, label="truth (OlivineJF10)")
for k, (s, q_obs, m) in enumerate(fits):
    a.loglog(F, m.Qinv(W), color=PAL[k], ls=("-", "--", ":")[k], label=f"admissible fit, {s:.0%} noise")
    a.loglog(f_obs, q_obs, "o", mfc="none", mec=PAL[k], ms=4)
a.plot([], [], "o", mfc="none", mec=INK2, label="noisy data (13 points)")
a.text(np.sqrt(f_obs[0] * f_obs[-1]), 0.9, "data\nwindow", transform=a.get_xaxis_transform(), ha="center",
       va="top", fontsize=7.5, color=INK2)
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title="(a) data, truth and fits", ylim=(1e-3, 30))
a.legend(loc="lower left", fontsize=7)

a = ax[0, 1]
a.axvspan(f_obs[0], f_obs[-1], color="#eeeeea", lw=0, zorder=0)
for k, (s, q_obs, m) in enumerate(fits):
    a.semilogx(F, m.Qinv(W) / q_true, color=PAL[k], ls=("-", "--", ":")[k], label=f"{s:.0%} noise")
a.axhline(1, color="k", lw=0.8)
for fv, lab in ((F_M2, "M2"), (F_YR, "1 yr")):
    a.axvline(fv, color=INK2, lw=0.6, ls=":"); a.text(fv * 1.3, 0.05, lab, fontsize=7.5, color=INK2)
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}_{fit}/Q^{-1}_{true}$", title="(b) inside vs outside the window",
      yscale="log", ylim=(0.03, 30))
a.legend(loc="upper right", fontsize=7)

a = ax[1, 0]
a.axvspan(1 / f_obs[-1], 1 / f_obs[0], color="#eeeeea", lw=0, zorder=0)
a.loglog(t, J_true, color="k", lw=2.4, alpha=0.4, label="truth")
for k, (s, q_obs, m) in enumerate(fits):
    a.loglog(t, R.creep_compliance(m, t) * m.C_u, color=PAL[k], ls=("-", "--", ":")[k], label=f"fit, {s:.0%} noise")
a.text(np.sqrt(1 / (f_obs[0] * f_obs[-1])), 0.45, "periods of\nthe data", transform=a.get_xaxis_transform(),
       ha="center", va="top", fontsize=7.5, color=INK2)
a.set(xlabel="time after a stress step t (s)", ylabel=r"creep compliance $J(t)\,C_u$",
      title="(c) predicted creep from the fitted spectra", ylim=(0.9, 1e3))
a.legend(loc="upper left", fontsize=7)

a = ax[1, 1]
dens = lambda m: m.Delta_n / m.C_u / np.gradient(np.log(m.tau_n))   # strength per unit ln(tau)  # noqa: E731
band = truth.tau_n < 1e11
tb = truth.tau_n[band]
a.loglog(tb, truth.Delta_n[band] / truth.C_u / np.gradient(np.log(tb)), ".", color="k", alpha=0.5, ms=4,
         label="truth (band modes; Maxwell mode off scale)")
for k, (s, q_obs, m) in enumerate(fits):
    a.loglog(m.tau_n, dens(m), color=PAL[k], ls=("-", "--", ":")[k], marker=".", ms=3,
             label=f"fit, {s:.0%} noise (57-mode grid)")
a.axvspan(1 / (2 * np.pi * f_obs[-1]), 1 / (2 * np.pi * f_obs[0]), color="#eeeeea", lw=0, zorder=0)
a.set(xlabel=r"relaxation time $\tau_n$ (s)", ylabel=r"strength per $\ln\tau$, $\Delta_n/(C_u\,\delta\ln\tau_n)$",
      title="(d) recovered relaxation spectra", ylim=(1e-5, 3))
a.legend(loc="lower right", fontsize=6.8)
fig.suptitle("Synthetic inversion with a known truth: admissible spectra from noisy Q(f)", fontsize=10)
fig.tight_layout()
save(fig, "35_synthetic_inversion_quick")
