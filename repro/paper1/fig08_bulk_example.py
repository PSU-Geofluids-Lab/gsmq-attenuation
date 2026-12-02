"""
Fig. 8 -- The one bulk example of Paper 1: mesoscopic (drained-slab) flow in fluid-saturated crust.

Exact slab solution (White/Norris) vs its multi-mode GSM (Prony) expansion:
  (a) Q_K^-1(f) for H2O and CO2 (same frame, kappa = 1e-16 m^2, 1 m spacing): exact closed form (lines)
      and the GSM (markers) -- low-f omega^1 and high-f omega^-1/2 asymptotes follow;
  (b) bulk modulus dispersion K'(f) from drained (Gassmann-relaxed) to undrained (Gassmann);
  (c) permeability sweep: the peak moves one decade per decade of kappa (tau ~ L^2 eta/(kappa M)).
Numbers: build/numbers_paper1.tex (bulk*). Output: build/fig08_bulk_example.{pdf,png}
"""
from __future__ import annotations
import pathlib, sys, tomllib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
bc = tomllib.loads((ROOT / "config" / "params.toml").read_text())["bulk_example"]
W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731


def meso(fluid, kappa=None):
    fl = bc["fluids"][fluid]
    return gsmq.MesoscopicFlowModel(bc["K_dry"], bc["K_s"], bc["phi"], fl["K_f"], fl["eta_f"],
                                    bc["kappa"] if kappa is None else kappa, bc["L"])


f = np.logspace(-6, 2, 1601); fm = np.logspace(-5.5, 1.5, 15)
fig, ax = plt.subplots(1, 3, figsize=(fs.WIDTH_2COL, 2.45))
for k, (fluid, lab) in enumerate((("H2O", "H$_2$O"), ("CO2", "CO$_2$"))):
    m = meso(fluid); Me = m.modulus_exact(W(f))
    ax[0].loglog(f, Me.imag / Me.real, color=fs.SERIES[k], ls=fs.STYLES[k], label=lab)
    ax[0].loglog(fm, m.Qinv(W(fm)), "o", color=fs.SERIES[k], ms=3)
    ax[1].semilogx(f, Me.real / 1e9, color=fs.SERIES[k], ls=fs.STYLES[k], label=lab)
    ax[1].semilogx(fm, m.M_prime(W(fm)) / 1e9, "o", color=fs.SERIES[k], ms=3)
    ax[1].axhline(m.C_u / 1e9, color=fs.SERIES[k], lw=0.7, ls=":")            # undrained (Gassmann) K_u
    ax[1].text(1e-6, m.C_u / 1e9 + 0.2, rf"$K_u$ ({lab})", fontsize=8, color=fs.INK2, va="bottom")
ax[1].axhline(bc["K_dry"] / 1e9, color=fs.MUTED, lw=0.6, ls=":")
ax[1].text(1e2, bc["K_dry"] / 1e9 - 0.25, "drained frame $K_{dry}$", fontsize=8, color=fs.MUTED, va="top", ha="right")
ax[0].set(xlabel="frequency (Hz)", ylabel=r"$Q_K^{-1}$", title="(a) bulk attenuation", ylim=(1e-3, 30))
from matplotlib.lines import Line2D  # noqa: E402
ax[0].legend(handles=[Line2D([], [], color=fs.SERIES[0], label="H$_2$O"),
                      Line2D([], [], color=fs.SERIES[1], ls="--", label="CO$_2$"),
                      Line2D([], [], color=fs.MUTED, ls="-", label="lines: exact slab solution"),
                      Line2D([], [], color=fs.MUTED, marker="o", ls="none", ms=3, label="markers: GSM (Prony)")],
             loc="upper left", fontsize=8)
ax[1].set(xlabel="frequency (Hz)", ylabel=r"$K'$ (GPa)", title="(b) bulk-modulus dispersion", ylim=(23.8, 36.5))
ax[1].legend(loc="center left", fontsize=8)
for k, kap in enumerate(bc["kappa_sweep"]):
    m = meso("H2O", kap); Me = m.modulus_exact(W(f))
    ax[2].loglog(f, Me.imag / Me.real, color=fs.seq_ramp(4)[k + 1], lw=1.3)   # skip the lightest ramp step
    ax[2].plot([], [], color=fs.seq_ramp(4)[k + 1], lw=1.3, label=rf"$\kappa = 10^{{{int(round(np.log10(kap)))}}}$ m$^2$")
ax[2].legend(loc="upper right", fontsize=8)
ax[2].set(xlabel="frequency (Hz)", ylabel=r"$Q_K^{-1}$", title="(c) permeability sweep (H$_2$O)", ylim=(1e-3, 30))   # as (a); legend above the peaks
fig.tight_layout(w_pad=1.0)
fig.savefig(ROOT / "build" / "fig08_bulk_example.pdf"); fig.savefig(ROOT / "build" / "fig08_bulk_example.png", dpi=150)
print("ok")
