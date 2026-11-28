"""
Fig. 4 -- Master-curve (VBRc narrow-kernel) anelasticity vs admissible GSMs.

Pre-melting (Yamauchi & Takei 2016, VBRc xfit_premelt) at T/T_s = 0.85 and 0.98 and the master curve
(McCarthy et al. 2011, VBRc xfit_mxw), as functions of normalised period p = 1/(omega tau_M):
  (a) Q^-1: published narrow-kernel form, the SAME spectrum read as a true density ("exact"), and the
      closest admissible GSM ("calibrated": NNLS, J_U and Maxwell term fixed);
  (b) Q^-1 ratio to the published form: the exact-mode gap is the amplitude convention (sec factor,
      SI Step 4); the calibrated residual is the size of the Kramers-Kronig violation;
  (c) the same for |M|^(1/2) (the phase velocity differs from it only at O(Q^-2); see macro calibVmax).
Output: build/fig04_narrow_kernel.{pdf,png}; numbers in build/numbers_paper1.tex (premelt*, mxw*).
"""
from __future__ import annotations
import pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq.vbr_bridge import premelt_gsm, premelt_Jstar, mxw_gsm, mxw_Jstar, Qinv_from_Jstar  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
Gu, tm = 60e9, 1e9
p = np.logspace(-14, 2, 300); w = 1 / (p * tm)
cases = []
for Tn, lab in ((0.85, r"premelt $T/T_s$=0.85"), (0.98, r"premelt $T/T_s$=0.98")):
    J = premelt_Jstar(w, Gu, tm, Tn)
    cases.append((lab, J, premelt_gsm(Gu, tm, Tn, mode="exact"), premelt_gsm(Gu, tm, Tn)))
J = mxw_Jstar(w, Gu, tm)
cases.append(("master curve", J, mxw_gsm(Gu, tm, mode="exact"), mxw_gsm(Gu, tm)))

fig, ax = plt.subplots(1, 3, figsize=(fs.WIDTH_2COL, 2.5))
vdev = []                                                    # all plotted velocity departures (for the y-range of c)
for k, (lab, Jt, ex, ca) in enumerate(cases):
    c = fs.SERIES[k]
    qa, qe, qc = Qinv_from_Jstar(Jt), ex.Qinv(w), ca.Qinv(w)
    ax[0].loglog(p, qa, color=c, ls="-", lw=1.4)
    ax[0].loglog(p, qe, color=c, ls="--", lw=1.0)
    ax[0].loglog(p, qc, color=c, ls=":", lw=1.4)
    ax[1].semilogx(p, 100 * (qe / qa - 1), color=c, ls="--", lw=1.0)
    ax[1].semilogx(p, 100 * (qc / qa - 1), color=c, ls=":", lw=1.4)
    Va = 1 / np.sqrt(np.abs(Jt))                             # |M|^(1/2) up to sqrt(rho)
    for mdl, ls, lw in ((ex, "--", 1.0), (ca, ":", 1.4)):
        V = np.sqrt(np.abs(mdl.complex_modulus(w)))
        ax[2].semilogx(p, 100 * (V / Va - 1), color=c, ls=ls, lw=lw)
        vdev.append(100 * (V / Va - 1))
    ax[0].plot([], [], color=c, lw=4, label=lab)
for a in ax:
    a.axvspan(p[0], 1e-3, color=fs.BAND, zorder=0, lw=0)
ax[0].text(3e-6, 0.03, "seismic–tidal\n($p\\leq10^{-3}$)", transform=ax[0].get_xaxis_transform(), ha="center",
           fontsize=8, color=fs.MUTED)
ax[0].set(xlabel=r"normalised period $p = 1/(\omega\tau_M)$", ylabel=r"$Q^{-1}$", title="(a) Q$^{-1}$", ylim=(1e-4, 3))
ax[0].legend(loc="upper left", fontsize=8)
from matplotlib.lines import Line2D  # noqa: E402
ax[1].legend(handles=[Line2D([], [], color=fs.INK, ls="-", label="published (narrow kernel)"),
                      Line2D([], [], color=fs.INK, ls="--", lw=1.0, label="same spectrum, exact kernels"),
                      Line2D([], [], color=fs.INK, ls=":", label="closest admissible GSM")],
             loc="upper right", fontsize=8)
ax[1].set(xlabel=r"$p = 1/(\omega\tau_M)$", ylabel=r"$Q^{-1}$ / published $-$ 1 (%)", title="(b) departure in Q$^{-1}$",
          ylim=(-20, 85))
for a in ax[1:]:                                             # published vs itself: the solid lines are zero
    a.axhline(0, color=fs.INK, ls="-", lw=0.8, zorder=1.5)
vlo, vhi = float(np.min(vdev)), float(np.max(vdev))          # full range: no curve is clipped
ax[2].set(xlabel=r"$p = 1/(\omega\tau_M)$", ylabel=r"$V$ / published $-$ 1 (%)", title="(c) departure in velocity",
          ylim=(vlo - 0.08 * (vhi - vlo), vhi + 0.08 * (vhi - vlo)))
print("velocity departure range [%]:", vlo, vhi)
fig.tight_layout(w_pad=1.0)
fig.savefig(ROOT / "build" / "fig04_narrow_kernel.pdf"); fig.savefig(ROOT / "build" / "fig04_narrow_kernel.png", dpi=150)
print("ok")
