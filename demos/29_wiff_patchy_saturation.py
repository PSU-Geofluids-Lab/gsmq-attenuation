"""
Demo 29. Wave-induced fluid flow (WIFF) and patchy saturation: the compressibility criterion.

Run (from the repository root):  python demos/29_wiff_patchy_saturation.py
Physics: a passing wave squeezes a heterogeneous saturated rock; where pore pressure builds up differently
(different fluids or frames) fluid flows between regions and dissipates energy. Strength = the gap between the
undrained-per-patch (unrelaxed) and pressure-equilibrated (relaxed) moduli; time = pressure diffusion over the
patch size, tau ~ L^2 eta S/kappa. The gap is set by the pore-pressure CONTRAST, so a compressible gas next to
water attenuates strongly while two water-saturated layers barely do (the compressibility criterion).
  (a) periodic layered stack (White/Norris), exact closed form vs finite differences (gsmq.poro)
  (b) the single drained slab as an exact GSM (gsmq.MesoscopicFlowModel, Prony sum vs closed form): both have
      Q^-1 ~ f at low f and ~ f^-1/2 at high f, not the Debye f^-1
  (c) Gassmann-Wood (fine mixing, low f) and Gassmann-Hill (coarse patches, high f) bounds vs water saturation,
      with the Johnson (2001) patchy model in between
  (d) Johnson patchy Q_K^-1 at S_w = 0.9 for gas, supercritical CO2 and oil as the second fluid
Related: Paper 2 Section on mesoscopic flow and Fig. 2 (repro/paper2/fig02_wiff.py); docs/theory_bulk.md;
API gsmq.poro, gsmq.MesoscopicFlowModel. Parameters are illustrative (a sandstone), not a calibration.
Figure: demos/figs/29_wiff_patchy_saturation.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq import poro
from _plotstyle import save, plt, PAL, INK2

K_s, K_dry, G_dry, phi, kappa = 37e9, 10e9, 9e9, 0.20, 1e-13     # quartz sandstone frame, permeability [m^2]
WATER = dict(K=2.25e9, eta=1e-3)
GAS = dict(K=0.05e9, eta=2e-5)          # methane-like gas at shallow reservoir pressure (illustrative)
CO2 = dict(K=0.3e9, eta=6e-5)           # supercritical CO2 (illustrative)
OIL = dict(K=1.2e9, eta=5e-3)
period, f_gas = 0.2, 0.1                # layer period [m] and volume fraction of the second layer

def layer(fl, K_d=K_dry, G_d=G_dry, ph=phi):
    return poro.PoroLayer.from_moduli(K_d, G_d, K_s, fl["K"], ph, kappa, fl["eta"])

f = np.logspace(-2, 5, 300); w = 2 * np.pi * f
stacks = [("gas layers in water (fluid contrast)", layer(GAS), layer(WATER)),
          ("water/water, soft/stiff frame (frame contrast)", layer(WATER, K_d=5e9, G_d=5e9), layer(WATER)),
          ("gas/gas, soft/stiff frame", layer(GAS, K_d=5e9, G_d=5e9), layer(GAS))]
fchk = np.logspace(-1, 4, 6)
res = []
for lab, L1, L2 in stacks:
    H = poro.layered_wiff_modulus(w, period, f_gas, L1, L2)
    Hfd, _ = poro.layered_wiff_fd(2 * np.pi * fchk, period, f_gas, L1, L2, N=1500)
    HR, HU = poro.layered_wiff_limits(f_gas, L1, L2)
    q = poro.Qinv(H)
    res.append((lab, q, poro.Qinv(Hfd)))
    dev = np.max(np.abs(Hfd / poro.layered_wiff_modulus(2 * np.pi * fchk, period, f_gas, L1, L2) - 1))
    print(f"{lab:48s}: H_U/H_R - 1 = {HU/HR-1:.4f}, peak Q_P^-1 = {q.max():.2e} at {f[q.argmax()]:.3g} Hz "
          f"(closed form vs finite differences: max rel. diff {dev:.1e})")

# single drained slab: water-saturated, drained at +/- L (half the water-layer thickness of the gas/water stack)
slab = gsmq.MesoscopicFlowModel(K_dry=K_dry, K_s=K_s, phi=phi, K_f=WATER["K"], eta_f=WATER["eta"], kappa=kappa,
                                L=0.5 * (1 - f_gas) * period)
q_slab, q_slab_exact = slab.Qinv(w), poro.Qinv(slab.modulus_exact(w))
print(f"MesoscopicFlowModel slab: {slab.n_dof} Debye modes; Prony vs closed form Q_K^-1: max rel. diff "
      f"{np.max(np.abs(q_slab / q_slab_exact - 1)):.1e}; peak {q_slab.max():.3f} at {f[q_slab.argmax()]:.3g} Hz")

# Gassmann-Wood and Gassmann-Hill bounds, Johnson patchy model
Sw = np.linspace(0, 1, 101)
K_GW = poro.gassmann_wood(K_dry, K_s, phi, Sw, WATER["K"], GAS["K"])
K_GH = poro.gassmann_hill(K_dry, K_s, phi, Sw, WATER["K"], GAS["K"], G_dry)
tauJ, zeta = 1.0, 1.0                    # Johnson time and shape parameter (patch size/geometry; illustrative)
wt = np.array([0.1, 1.0, 10.0]) / tauJ
KJ = np.array([[poro.johnson_patchy_modulus(ww, gw, gh, tauJ, zeta)[0] for gw, gh in zip(K_GW, K_GH)] for ww in wt])
i9 = np.argmin(abs(Sw - 0.9))
print(f"S_w = 0.9 (gas): K_GW = {K_GW[i9]/1e9:.2f} GPa, K_GH = {K_GH[i9]/1e9:.2f} GPa, K_dry = {K_dry/1e9:g} GPa")

x = np.logspace(-3, 4, 300)
fluids = [("gas", GAS), (r"supercritical CO$_2$", CO2), ("oil", OIL)]
jres = []
for lab, fl in fluids:
    gw = poro.gassmann_wood(K_dry, K_s, phi, 0.9, WATER["K"], fl["K"])
    gh = poro.gassmann_hill(K_dry, K_s, phi, 0.9, WATER["K"], fl["K"], G_dry)
    qJ = poro.Qinv(poro.johnson_patchy_modulus(x / tauJ, gw, gh, tauJ, zeta))
    jres.append((lab, qJ, gh / gw - 1))
    print(f"  Johnson, water + {lab.replace('$', '').replace('_', ''):22s} (K = {fl['K']/1e9:.2f} GPa) at S_w = 0.9: "
          f"K_GH/K_GW - 1 = {gh/gw-1:.4f}, peak Q_K^-1 = {qJ.max():.2e}")

# ================================================================ figure
fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.0))
a = ax[0, 0]
for k, (lab, q, qfd) in enumerate(res):
    a.loglog(f, q, color=PAL[k], label=lab)
    a.loglog(fchk, qfd, "o", mfc="none", mec=PAL[k], ms=5)
a.plot([], [], "o", mfc="none", mec=INK2, label="finite-difference check")
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q_P^{-1}$ of the layered stack",
      title=f"(a) periodic layers ({period:g} m period, {f_gas:.0%} second layer)", ylim=(1e-8, 1e2))
a.legend(loc="upper center", fontsize=7)

a = ax[0, 1]
a.loglog(f, q_slab, color=PAL[0], label="drained slab: GSM (200 Debye modes)")
a.loglog(f[::15], q_slab_exact[::15], "o", mfc="none", mec=INK2, ms=5, label="drained slab: closed form")
qg = res[0][1]
a.loglog(f, qg / qg.max() * q_slab.max(), color=PAL[1], ls="--", label="gas/water stack (rescaled to same peak)")
ff = np.logspace(-2, 0, 10); y0 = 4 * np.interp(1e-2, f, q_slab)      # guide lines, offset from the curves
a.loglog(ff, y0 * ff / ff[0], color=INK2, lw=0.9, ls=":"); a.text(0.012, y0 * 3, "slope 1", fontsize=7.5, color=INK2)
fh = np.logspace(3, 5, 10); y1 = 2.5 * np.interp(1e3, f, qg / qg.max() * q_slab.max())
a.loglog(fh, y1 * (fh / fh[0]) ** -0.5, color=INK2, lw=0.9, ls=":")
a.text(3e3, y1 * 1.3, "slope $-1/2$", fontsize=7.5, color=INK2)
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title="(b) slab as an exact GSM; asymptotic slopes",
      ylim=(1e-4, 1))
a.legend(loc="lower center", fontsize=7)

a = ax[1, 0]
a.plot(Sw, K_GW / 1e9, color=PAL[0], lw=2.2, label="Gassmann-Wood (uniform, low f)")
a.plot(Sw, K_GH / 1e9, color=PAL[1], lw=2.2, label="Gassmann-Hill (patchy, high f)")
for k, (ww, KK) in enumerate(zip(wt, KJ)):
    a.plot(Sw, KK.real / 1e9, color=PAL[2 + k], ls="--", lw=1.2, label=rf"Johnson, $\omega\tau$ = {ww*tauJ:g}")
a.axhline(K_dry / 1e9, color=INK2, lw=0.7, ls=":")
a.text(0.5, K_dry / 1e9 - 0.05, "dry frame $K_{dry}$", fontsize=7.5, color=INK2, va="top")
a.set(xlabel=r"water saturation $S_w$ (rest gas)", ylabel=r"bulk modulus $K'$ (GPa)", title="(c) saturation bounds",
      ylim=(9.5, 15.5))
a.legend(loc="upper left", fontsize=7)

a = ax[1, 1]
for k, (lab, qJ, gap) in enumerate(jres):
    a.loglog(x, qJ, color=PAL[k], label=f"water + {lab}: $K_{{GH}}/K_{{GW}}-1$ = {gap:.3f}")
a.set(xlabel=r"normalised frequency $\omega\tau_J$", ylabel=r"$Q_K^{-1}$",
      title=r"(d) Johnson patchy model, $S_w$ = 0.9: fluid compressibility", ylim=(1e-5, 0.3))
a.legend(loc="lower center", fontsize=7)
fig.suptitle("Mesoscopic wave-induced flow and patchy saturation (gsmq.poro)", fontsize=10)
fig.tight_layout()
save(fig, "29_wiff_patchy_saturation")
