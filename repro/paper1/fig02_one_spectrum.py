"""
Fig. 2 -- One relaxation spectrum, three read-outs.
Broadband olivine (OlivineJF10, JF10 bg_only + Maxwell) at LVZ conditions (T = 1600 K, P = 4.7 GPa,
d = 5 mm): (a) the spectrum -- the absorption band as a density per ln tau (relaxation Delta and
retardation dJ; retardation times are longer) plus the single Maxwell relaxation mode that makes the
solid a fluid; (b) relaxation G(t)/G_U (strain step) and creep J(t) G_U (stress step) from the SAME
potentials; (c) Q^-1(f) with GIA, postseismic, tidal and seismic bands, the band edge tau_H and the
Maxwell time tau_M marked. Output: build/fig02_one_spectrum.{pdf,png}
"""
from __future__ import annotations
import pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
m = gsmq.OlivineJF10(T=1600.0, P=4.7e9, d=5e-3, ntau=150)
G_U = m.C_u
tr, dJ, eta = m.retardation_spectrum()
tau_M = eta / G_U                                   # Maxwell time eta/G_U

# analytic read-outs from the spectrum (exact; no ODE needed)
t = np.logspace(-4, 15, 700)
G = (m.C_relax + np.sum(m.Delta_n[None] * np.exp(-t[:, None] / m.tau_n[None]), axis=1)) / G_U
J = (1 / G_U + np.sum(dJ[None] * (1 - np.exp(-t[:, None] / tr[None])), axis=1) + t / eta) * G_U
f = np.logspace(-15, 2, 700); q = m.Qinv(2 * np.pi * f)

fig, ax = plt.subplots(1, 3, figsize=(fs.WIDTH_2COL, 2.45))
a = ax[0]
band = m.tau_n < 10 * m.tau_H                       # absorption-band modes; the rest is the Maxwell mode
tb, db = fs.density_per_lntau(m.tau_n[band], m.Delta_n[band] / G_U)
trr, drr = fs.density_per_lntau(tr, dJ * G_U)
a.loglog(tb, db, color=fs.SERIES[0], ls=fs.STYLES[0], label=r"relaxation $\Delta/G_U$")
a.loglog(trr, drr, color=fs.SERIES[1], ls=fs.STYLES[1], label=r"retardation $\delta J\,G_U$")
tmx, dmx = m.tau_n[~band], m.Delta_n[~band] / G_U
a.vlines(tmx, 1e-4, dmx, color=fs.SERIES[0], lw=1.2)
a.plot(tmx, dmx, "o", color=fs.SERIES[0], ms=4)
a.annotate(f"Maxwell mode\n({dmx.sum():.2f} $G_U$)", (tmx[0], dmx[0]), xytext=(-5, -6), textcoords="offset points",
           ha="right", va="top", fontsize=6, color=fs.INK2)
a.set(xlabel=r"time constant $\tau$ (s)", ylabel=r"weight per $\ln\tau$",
      title="(a) spectrum", ylim=(1e-4, 2))
a.legend(loc="lower right", fontsize=6, bbox_to_anchor=(1.0, 0.0))
a = ax[1]
a.semilogx(t, G, color=fs.SERIES[0], ls=fs.STYLES[0])
a.semilogx(t, np.clip(J, None, 3.2), color=fs.SERIES[1], ls=fs.STYLES[1])
a.text(3e-4, 0.82, r"relaxation $G(t)/G_U$ (strain step)", fontsize=6.5, color=fs.INK2, va="top")
a.text(3e-4, 1.45, r"creep $J(t)\,G_U$ (stress step)", fontsize=6.5, color=fs.INK2, va="bottom")
a.text(3e13, 2.9, "steady\nflow", fontsize=6, color=fs.INK2, ha="right", va="top")
for tt, lab in ((m.tau_H, r"$\tau_H$"), (tau_M, r"$\tau_M$")):
    a.axvline(tt, color=fs.MUTED, lw=0.6, ls=":")
    a.text(tt, 0.05, lab, fontsize=6.5, color=fs.MUTED, ha="right", va="bottom", transform=a.get_xaxis_transform())
a.set(xlabel="time after step (s)", ylabel="normalised response", ylim=(0, 3.2),
      title="(b) relaxation and creep")
a = ax[2]
fs.bands(a, ("GIA", "postseismic", "tidal", "seismic"), label_y=0.03, va="bottom")
for tt, lab in ((m.tau_H, r"$1/2\pi\tau_H$"), (tau_M, r"$1/2\pi\tau_M$")):
    fr = 1 / (2 * np.pi * tt)
    a.axvline(fr, color=fs.MUTED, lw=0.6, ls=":")
    a.text(fr, 0.97, lab, fontsize=6, color=fs.MUTED, ha="left", va="top", rotation=90,
           transform=a.get_xaxis_transform())
a.loglog(f, q, color=fs.INK)
a.set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$", title=r"(c) attenuation $Q^{-1}(f)$", ylim=(1e-4, 10))
fig.tight_layout(w_pad=1.0)
(ROOT / "build").mkdir(exist_ok=True)
fig.savefig(ROOT / "build" / "fig02_one_spectrum.pdf"); fig.savefig(ROOT / "build" / "fig02_one_spectrum.png", dpi=150)
print("ok", m.n_dof, "modes; tau_H =", m.tau_H, "tau_M =", tau_M)
