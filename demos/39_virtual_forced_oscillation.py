"""
Demo 39. A virtual forced-oscillation experiment: measure Q in the time domain, compare with M''/M'.

Run (from the repository root):  python demos/39_virtual_forced_oscillation.py
Physics: a laboratory attenuation apparatus (e.g. Jackson & Faul 2010) applies a small sinusoidal torque/stress and
records the strain; Q^-1 is the tangent of the phase lag delta of strain behind stress, and the compliance amplitude
gives the modulus. Here the "sample" is the GSM itself: the evolution law H adot + (K - B B^T/C_u) a = -B sigma(t)/C_u
is time-stepped from rest under sigma(t) = sigma_0 sin(w t) (gsmq.readouts.forward_stress_ode, TR-BDF2), exactly as
an experiment would load it, including the start-up transient (with zero mean stress the Maxwell dashpot leaves only
a small strain offset, sigma_0/(w eta), plus slowly decaying long-period modes). After the transient,
strain = offset + slow drift + sigma_0 (J' sin w t + Im J* cos w t); a least-squares fit gives J*(w) and
tan(delta) = -Im J*/Re J*. This recovers the frequency-domain response function Q^-1 = M''/M' of the same object to the
accuracy of the time stepping and of the drift model; nothing is assumed about the spectrum.
Sample: OlivineJF10 at laboratory conditions (1473 K, 0.2 GPa, 13.4 um grains, the JF10 reference grain size),
periods 1-1000 s as in JF10.
Related: Paper 1 Section 2 (one potential, every response function) and Fig. 2(i); demos 21, 26; API gsmq.readouts.
Figure: demos/figs/39_virtual_forced_oscillation.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq import readouts as R
from _plotstyle import save, plt, PAL, INK2

sample = gsmq.OlivineJF10(T=1473.0, P=0.2e9, d=13.4e-6, ntau=100)
G_U = sample.C_u
tr, dJ, eta = sample.retardation_spectrum()
print(f"sample: OlivineJF10 at 1473 K, 0.2 GPa, 13.4 um: G_U = {G_U/1e9:.1f} GPa, Maxwell time eta/G_U = {eta/G_U:.3g} s")
sig0 = 1e6                                             # stress amplitude [Pa] (linear: the result does not depend on it)
periods = [1.0, 10.0, 100.0, 1000.0]
ncyc, ppc = 12, 400
meas = []
for Tp in periods:
    w = 2 * np.pi / Tp
    t = np.linspace(0.0, ncyc * Tp, ncyc * ppc + 1)
    eps, _ = R.forward_stress_ode(sample, t, lambda s, w=w: sig0 * np.sin(w * s))
    keep = t >= (ncyc - 6) * Tp                        # analyse the last 6 cycles
    tk = t[keep]; tc = (tk - tk.mean()) / Tp
    X = np.stack([np.sin(w * tk), np.cos(w * tk), np.ones_like(tk), tc, tc ** 2], 1)   # harmonics + drift model
    c = np.linalg.lstsq(X, eps[keep], rcond=None)[0]
    J_meas = (c[0] + 1j * c[1]) / sig0
    J_true = sample.compliance(np.array([w]))[0]
    q_meas, q_true = -J_meas.imag / J_meas.real, float(sample.Qinv(np.array([w]))[0])
    meas.append(dict(T=Tp, t=t, eps=eps, keep=keep, c=c, J=J_meas, Jt=J_true, q=q_meas, qt=q_true))
    print(f"period {Tp:6g} s: phase lag {np.degrees(np.arctan(q_meas)):6.3f} deg -> Q^-1 = {q_meas:.5f}; "
          f"M''/M' = {q_true:.5f} (rel. diff {q_meas/q_true-1:+.1e}); |J| G_U = {abs(J_meas)*G_U:.4f} "
          f"(spectral {abs(J_true)*G_U:.4f})")

# ================================================================ figure
fig, ax = plt.subplots(1, 3, figsize=(12.8, 3.9))
m = meas[3]; Tp = m["T"]; w = 2 * np.pi / Tp
a = ax[0]
a.plot(m["t"] / Tp, np.sin(w * m["t"]), color=PAL[0], lw=1.2, label=r"applied stress $\sigma/\sigma_0$")
a.plot(m["t"] / Tp, m["eps"] / (sig0 * abs(m["J"])), color=PAL[1], lw=1.2,
       label=r"recorded strain $\varepsilon/(\sigma_0|J|)$")
a.axvspan((ncyc - 6), ncyc, color="#eeeeea", lw=0, zorder=0)
a.text(ncyc - 3, 0.8, "fit window\n(last 6 cycles)", transform=a.get_xaxis_transform(), ha="center", fontsize=7.5, color=INK2)
a.set(xlabel=f"time (cycles of {Tp:g} s)", ylabel="normalised signal", title=f"(a) virtual experiment, period {Tp:g} s",
      ylim=(-1.3, 2.4))
a.legend(loc="upper left", fontsize=7)

a = ax[1]
for k, mm in enumerate(meas):
    ww = 2 * np.pi / mm["T"]; tk = mm["t"][mm["keep"]]; tc = (tk - tk.mean()) / mm["T"]
    osc = mm["eps"][mm["keep"]] - mm["c"][2] - mm["c"][3] * tc - mm["c"][4] * tc ** 2
    last = tk >= tk[-1] - mm["T"]
    a.plot(np.sin(ww * tk[last]), osc[last] * G_U / (sig0 * abs(mm["J"]) * G_U), color=PAL[k],
           label=f"{mm['T']:g} s: $Q^{{-1}}$ = {mm['q']:.4f}")
a.set(xlabel=r"stress $\sigma/\sigma_0$", ylabel=r"strain (drift removed) $/(\sigma_0|J|)$",
      title="(b) measured loops (last cycle)", xlim=(-1.1, 1.1), ylim=(-1.15, 1.6), xticks=[-1, -0.5, 0, 0.5, 1])
a.legend(loc="upper left", fontsize=7)

a = ax[2]
ff = np.logspace(-4, 1, 200)
a.loglog(ff, sample.Qinv(2 * np.pi * ff), color="k", lw=1.2, label=r"frequency domain $M''/M'$")
a.loglog([1 / mm["T"] for mm in meas], [mm["q"] for mm in meas], "o", mfc="none", mec=PAL[1], ms=8, mew=1.5,
         label=r"time domain: $\tan\delta$ from the fit")
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title="(c) measured vs spectral attenuation", ylim=(0.01, 0.5))
a.legend(loc="upper right", fontsize=7)
fig.suptitle("A virtual forced-oscillation experiment on OlivineJF10 at laboratory conditions", fontsize=10)
fig.tight_layout()
save(fig, "39_virtual_forced_oscillation")
