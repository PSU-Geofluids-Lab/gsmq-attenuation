"""
Demo 33 -- Anisotropic attenuation: fine layering of attenuating layers, and aligned cracks.

Run (from the repository root):  python demos/33_anisotropy_layering.py
Physics: (1) A stack of layers much thinner than the wavelength behaves as a transversely isotropic (VTI) medium,
given by the Backus (1962) average. By the correspondence principle the average applies to the COMPLEX moduli of
viscoelastic layers, so a layering of melt-rich (MushJF10, 10% melt) and melt-poor (OlivineJF10) mantle gives
direction-dependent Q: the Christoffel equation at angle theta from the layer normal gives complex rho v^2 for qP,
qSV and SH, and Q^-1 = Im/Re of each. SH waves travelling along the layers average the shear moduli arithmetically
(Voigt, C66) while waves crossing the layers average compliances (Reuss, C44): the soft lossy layer dominates C44.
(2) Aligned penny cracks (normals along x3) add normal and tangential compliance (Schoenberg linear slip). Dry
cracks give strong P anisotropy (Thomsen epsilon); water in the cracks stiffens the normal compliance
(Brown-Korringa / anisotropic Gassmann) and removes most of epsilon, but not the shear anisotropy gamma.
Related: Paper 2 Section on fabric and Fig. 7 (repro/paper2/fig07_fabric.py); API gsmq.fabric.
Parameters: illustrative (config/params.toml [p2_fabric]).
Figure: demos/figs/33_anisotropy_layering.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq import fabric
from _plotstyle import save, plt, PAL, INK2

# ---------------------------------------------------------------- (1) layered mantle, Backus + Christoffel
T, P, d, K, frac_rich, rho = 1600.0, 3e9, 5e-3, 120e9, 0.3, 3300.0
rich = gsmq.MushJF10(phi=0.10, T=T, P=P, d=d)          # 10% melt layers
poor = gsmq.OlivineJF10(T=T, P=P, d=d)                 # melt-free layers
f0 = 0.02
mu_r, mu_p = rich.complex_modulus(2 * np.pi * np.array([f0]))[0], poor.complex_modulus(2 * np.pi * np.array([f0]))[0]
Cv = fabric.backus_vti([K, K], [mu_r, mu_p], [frac_rich, 1 - frac_rich])
th = np.linspace(0, np.pi / 2, 91)
Q = np.array([fabric.directional_Qinv(Cv, t) for t in th])
V = np.array([[1 / np.real(np.sqrt(rho / m)) for m in fabric.christoffel_vti(Cv, t)] for t in th])
print(f"layers at {f0} Hz: Q_S^-1 melt-rich = {mu_r.imag/mu_r.real:.4f}, melt-poor = {mu_p.imag/mu_p.real:.4f}")
print(f"  Backus stack (30% melt-rich): Q_SH^-1 along layers (90 deg) = {Q[-1, 2]:.4f}, across (0 deg) = {Q[0, 2]:.4f}; "
      f"Q_P^-1 0 deg = {Q[0, 0]:.4f}, 90 deg = {Q[-1, 0]:.4f}")
print(f"  V_SH 90 deg / V_SH 0 deg - 1 = {V[-1, 2] / V[0, 2] - 1:.3%} (shear-wave anisotropy from layering alone)")

f = np.logspace(-4, 1, 120); w = 2 * np.pi * f
mr, mp = rich.complex_modulus(w), poor.complex_modulus(w)
Qsh_along, Qsh_across = [], []
for a_, b_ in zip(mr, mp):
    C = fabric.backus_vti([K, K], [a_, b_], [frac_rich, 1 - frac_rich])
    Qsh_across.append(fabric.directional_Qinv(C, 0.0)[2]); Qsh_along.append(fabric.directional_Qinv(C, np.pi / 2)[2])

# ---------------------------------------------------------------- (2) aligned cracks, dry vs water-saturated
K0, G0, Kw = 60e9, 36e9, 2.2e9
phi_per_eps = 4 * np.pi * 1e-3 / 3            # crack porosity per unit crack density at aspect ratio 1e-3
es = np.linspace(0.005, 0.15, 30)
TD, TS = [], []
for e in es:
    Cd = fabric.aligned_crack_dry_vti(K0, G0, e)
    Cs = fabric.anisotropic_gassmann(Cd, K0, Kw, phi_per_eps * e)
    TD.append(fabric.thomsen(Cd)); TS.append(fabric.thomsen(Cs))
i1 = np.argmin(abs(es - 0.1))
print(f"aligned cracks, crack density 0.1: dry epsilon = {TD[i1]['epsilon']:.3f}, gamma = {TD[i1]['gamma']:.3f}; "
      f"water-saturated epsilon = {TS[i1]['epsilon']:.4f}, gamma = {TS[i1]['gamma']:.3f}")

# ================================================================ figure
fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.0))
deg = np.degrees(th)
a = ax[0, 0]
for k, lab in enumerate(("qP", "qSV", "SH")):
    a.plot(deg, Q[:, k] * 1e3, color=PAL[k], ls=("-", "--", ":")[k], label=f"$Q^{{-1}}$ {lab}")
a.axhline(mu_r.imag / mu_r.real * 1e3, color=INK2, lw=0.7, ls="-.")
a.text(45, mu_r.imag / mu_r.real * 1e3 * 1.03, "melt-rich layer $Q_S^{-1}$", fontsize=7, color=INK2, ha="center")
a.axhline(mu_p.imag / mu_p.real * 1e3, color=INK2, lw=0.7, ls="-.")
a.text(45, mu_p.imag / mu_p.real * 1e3 * 1.03, "melt-poor layer $Q_S^{-1}$", fontsize=7, color=INK2, ha="center")
a.set(xlabel=r"propagation angle from layer normal $\theta$ (degrees)", ylabel=r"$Q^{-1}\times10^{3}$",
      title=f"(a) Backus stack at {f0} Hz: directional attenuation", xlim=(0, 90), ylim=(3, 22))
a.legend(loc="center left", fontsize=7)

a = ax[0, 1]
for k, lab in enumerate(("qP", "qSV", "SH")):
    a.plot(deg, (V[:, k] / V[0, k] - 1) * 100, color=PAL[k], ls=("-", "--", ":")[k],
           label=f"{lab} ($V(0)$ = {V[0, k]/1e3:.2f} km/s)")
a.set(xlabel=r"propagation angle from layer normal $\theta$ (degrees)", ylabel=r"$V(\theta)/V(0)-1$ (%)",
      title=f"(b) Backus stack at {f0} Hz: phase-velocity anisotropy", xlim=(0, 90))
a.legend(loc="upper left", fontsize=7)

a = ax[1, 0]
a.loglog(f, np.array(Qsh_along), color=PAL[0], label=r"SH along layers ($\theta$ = 90°, $C_{66}$: Voigt)")
a.loglog(f, np.array(Qsh_across), color=PAL[1], ls="--", label=r"SH across layers ($\theta$ = 0°, $C_{44}$: Reuss)")
a.loglog(f, mr.imag / mr.real, color=INK2, lw=0.8, ls="-.", label="melt-rich layer alone")
a.loglog(f, mp.imag / mp.real, color=INK2, lw=0.8, ls=":", label="melt-poor layer alone")
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q_{SH}^{-1}$", title="(c) layering: SH attenuation vs frequency")
a.legend(loc="lower left", fontsize=7)

a = ax[1, 1]
a.plot(es, [t["epsilon"] for t in TD], color=PAL[0], label=r"$\epsilon$ (P anisotropy), dry")
a.plot(es, [t["epsilon"] for t in TS], color=PAL[0], ls="--", label=r"$\epsilon$, water-saturated")
a.plot(es, [t["gamma"] for t in TD], color=PAL[1], label=r"$\gamma$ (S anisotropy), dry")
a.plot(es, [t["gamma"] for t in TS], color=PAL[1], ls="--", lw=2.6, alpha=0.6, label=r"$\gamma$, water-saturated (= dry)")
a.set(xlabel=r"crack density $\varepsilon_c$ (aligned cracks, normals along $x_3$)", ylabel="Thomsen parameter",
      title=f"(d) aligned cracks ($K_0$ = {K0/1e9:g}, $G_0$ = {G0/1e9:g} GPa)")
a.legend(loc="upper left", fontsize=7)
fig.suptitle("Anisotropic attenuation from fine layering and aligned cracks (gsmq.fabric)", fontsize=10)
fig.tight_layout()
save(fig, "33_anisotropy_layering")
