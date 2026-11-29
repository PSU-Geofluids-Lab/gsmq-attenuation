"""
Demo 23. VBRc anelastic methods and the Paper-1 olivine materials as GSMs (figures for docs/models).

Run (from the repository root):  python demos/23_vbrc_olivine.py
Shows: (a) OlivineJF10 (Jackson & Faul 2010 extended Burgers, VBRc eburgers_psp) vs the VBRc transcription
(markers) at three temperatures; (b) MushJF10 melt enhancement; (c) the McCarthy et al. (2011) master curve
(VBRc xfit_mxw): printed narrow-kernel formula (markers) vs the exact-density and closest-admissible GSMs;
(d) VBRc andrade_analytical (andrade_psp closed form) = AndradeCreepModel with beta = Beta/G_U; plus the four
response functions of OlivineJF10 (creep, relaxation, Q^-1, dispersion) from one pair of potentials.
The VBRc forms are the Python transcription in gsmq.vbr_reference, not VBRc itself.
"""
import pathlib, sys, warnings
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq import vbr_bridge as vb, vbr_reference as vr
from _plotstyle import readout_figure, save, plt, PAL, INK2

f = np.logspace(-4, 1, 120); w = 2 * np.pi * f
fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.0))
for k, T in enumerate((1473.0, 1573.0, 1673.0)):
    m = gsmq.OlivineJF10(T=T, P=0.2e9, d=1e-3, ntau=500)
    ref = vr.eburgers_vbrc(f, T, P_Pa=0.2e9, d_um=1000.0)
    ax[0, 0].loglog(f, m.Qinv(w), color=PAL[k], label=f"T = {T:.0f} K")
    ax[0, 0].plot(f[::12], ref["Qinv"][::12], "o", mfc="none", mec=PAL[k], ms=4.5)
    print(f"OlivineJF10 T={T:.0f} K vs VBRc eburgers transcription: max rel dev {np.max(np.abs(m.Qinv(w)/ref['Qinv']-1)):.1e}")
ax[0, 0].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title="(a) OlivineJF10 (d = 1 mm, 0.2 GPa)")
ax[0, 0].legend(loc="lower left")
for k, phi in enumerate((0.0, 0.01, 0.03)):
    mm = gsmq.MushJF10(phi=phi, T=1573.0, P=3e9, d=3e-3)
    ax[0, 1].loglog(f, mm.Qinv(w), color=PAL[k], label=rf"$\phi$ = {phi}")
ax[0, 1].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title="(b) MushJF10 (1573 K, 3 GPa, d = 3 mm)")
ax[0, 1].legend(loc="lower left")
Gu, tm = 60e9, 1e9
p = np.logspace(-14, 2, 120); wp = 1 / (p * tm)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ex, ca = vb.mxw_gsm(Gu, tm, mode="exact"), vb.mxw_gsm(Gu, tm)
ap = vb.Qinv_from_Jstar(vb.mxw_Jstar(wp, Gu, tm))
ax[1, 0].loglog(p, ca.Qinv(wp), color=PAL[0], label="closest-admissible GSM")
ax[1, 0].loglog(p, ex.Qinv(wp), color=PAL[1], ls="--", label="exact-density GSM")
ax[1, 0].plot(p[::10], ap[::10], "o", mfc="none", mec=INK2, ms=4.5, label="printed (narrow kernel)")
print(f"McCarthy master curve: calibrated misfit {ca.calib_misfit:.1%} (max, Q^-1), exact-density median "
      f"{np.median(np.abs(ex.Qinv(wp)/ap-1)):.0%} off")
ax[1, 0].set(xlabel=r"normalised period $p = 1/(\omega\tau_M)$", ylabel=r"$Q^{-1}$", title="(c) McCarthy (2011) master curve")
ax[1, 0].legend(loc="lower right", fontsize=6.8)
Beta, alpha, eta = 1e-4, 1 / 3, 1e20
fa = np.logspace(-10, 1, 120)
ra = vr.andrade_analytical_vbrc(fa, Gu, eta, alpha=alpha, Beta=Beta)
am = gsmq.AndradeCreepModel(Gu, Beta / Gu, alpha, eta=eta)
ax[1, 1].loglog(fa, am.Qinv(2 * np.pi * fa), color=PAL[0], label="AndradeCreepModel (GSM chain)")
ax[1, 1].plot(fa[::10], ra["Qinv"][::10], "o", mfc="none", mec=INK2, ms=4.5, label="VBRc andrade_analytical")
print(f"VBRc andrade_analytical vs GSM chain: max rel dev {np.max(np.abs(am.Qinv(2*np.pi*fa)/ra['Qinv']-1)):.1e}")
ax[1, 1].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title=r"(d) Andrade (VBRc, $\alpha$ = 1/3, Beta = 1e-4)")
ax[1, 1].legend(loc="lower left", fontsize=6.8)
fig.suptitle("VBRc anelastic methods and the Paper-1 olivine materials as GSMs", fontsize=10)
fig.tight_layout()
save(fig, "23_vbrc_olivine", "vbrc_olivine")

m = gsmq.OlivineJF10(T=1573.0, P=3e9, d=3e-3)
mm = gsmq.MushJF10(phi=0.02, T=1573.0, P=3e9, d=3e-3)
fig, ax = readout_figure([dict(label="OlivineJF10 (1573 K, 3 GPa, 3 mm)", model=m),
                          dict(label=r"MushJF10, $\phi$ = 0.02", model=mm)],
                         np.logspace(-2, 14, 160), np.logspace(-14, 2, 160),
                         "Broadband olivine: four response functions of one pair of potentials (extended Burgers chain)")
save(fig, "23_olivine_readouts", "olivine_readouts")
