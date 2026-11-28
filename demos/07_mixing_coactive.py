"""
Demo 07 — Heterogeneous rocks: co-active mechanisms + multiphase / melt / crack mixing.

Run (from the repository root):  python demos/07_mixing_coactive.py
Shows: the linear homogenization layer that lifts the single-RVE, single-mineral models to real
rocks. (a) CO-ACTIVE MECHANISMS -- several deformation mechanisms under one stress: strain rates add,
so the compliances add exactly (J''_tot = sum_k J''_k), built as one admissible Burgers chain. (b) MULTIMINERALIC mixing: complex Voigt/Reuss bracket the response and
Hashin-Shtrikman is the tighter estimate. (c) MELT/CRACK GEOMETRY: phi is not enough -- contiguity
(dihedral angle) and crack density set the modulus drop. Linear (seismic-Q) regime throughout.
"""
import numpy as np
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gsmq as gsm
from gsmq import mixing

w = 2 * np.pi * np.logspace(-6, 2, 240); f = w / (2 * np.pi)

# (a) CO-ACTIVE MECHANISMS under a common stress: strain rates add, so COMPLIANCES add ------------
bg = gsm.OlivineJF10(T=1600.0, P=3e9, d=5e-3)     # broadband olivine background (JF10 + Maxwell; a fluid)
disl = gsm.StandardLinearSolid(k1=20e9, k2=10e9, eta=3e9)       # a dislocation-type peak (seismic band)
squirt = gsm.StandardLinearSolid(k1=15e9, k2=8e9, eta=2e6)      # a faster melt-squirt peak
mechs = [bg, disl, squirt]
co = mixing.series_mechanisms(bg, [disl, squirt], name="olivine bg + dislocation + squirt")
Jparts = [m.compliance(w) - 1.0 / m.C_u for m in mechs]            # anelastic + viscous compliance of each
per = [np.imag(-Jp) for Jp in Jparts]                              # loss compliances -J''_k (e^{+iwt})
total = -np.imag(co.compliance(w) - 1.0 / co.C_u)
print("CO-ACTIVE MECHANISMS (common stress; one generalized Burgers chain):")
print(f"  {co.summary()}")
print(f"  admissible with a fluid backbone: C_relax = {co.C_relax:.1f}, all Delta_n >= 0 = {bool(np.all(co.Delta_n >= 0))}")
print(f"  additive loss-compliance check: max |J''_tot - sum_k J''_k| / max J'' = "
      f"{np.max(np.abs(total - sum(per))) / np.max(total):.2e}  (exact)")
qq = co.Qinv(w); loc = np.where((qq[1:-1] > qq[:-2]) & (qq[1:-1] > qq[2:]))[0] + 1
print(f"  local Q^-1 peaks at f = {', '.join(f'{f[i]:.1e}' for i in loc)} Hz on top of the broadband background")
print("  (a PARALLEL sum on one C_u -- common strain -- would need sum Delta <= C_u, which the fluid backbone"
      " already uses up: mixing.parallel_mechanisms warns)")

# (b) MULTIMINERALIC aggregate -- complex Voigt / Reuss / Hashin-Shtrikman ----------------------
ol = gsm.OlivineJF10(T=1600.0, P=3e9, d=5e-3)     # stiff phase
soft = gsm.StandardLinearSolid(k1=12e9, k2=6e9, eta=1e11)       # weaker/altered phase
frac = [0.8, 0.2]; Kbulk = [130e9, 25e9]
i1 = int(np.argmin(np.abs(f - 1.0)))                            # ~1 Hz index
MV = mixing.voigt([ol, soft], frac, w)
MR = mixing.reuss([ol, soft], frac, w)
HSu = mixing.hashin_shtrikman([ol, soft], Kbulk, frac, w, bound="upper")
HSl = mixing.hashin_shtrikman([ol, soft], Kbulk, frac, w, bound="lower")
print("\nMULTIMINERALIC mix (80% olivine / 20% weak phase), at ~1 Hz:")
print(f"  storage modulus M'  [GPa]:  Reuss {np.real(MR)[i1]/1e9:.1f}  <=  HS- {np.real(HSl)[i1]/1e9:.1f}"
      f"  <=  HS+ {np.real(HSu)[i1]/1e9:.1f}  <=  Voigt {np.real(MV)[i1]/1e9:.1f}")
print(f"  Q^-1 spread:  Voigt {mixing.Qinv_of(MV)[i1]:.4f}  ..  Reuss {mixing.Qinv_of(MR)[i1]:.4f}  "
      f"(geometry sets where in the bracket the rock sits)")

# (c) MELT / CRACK GEOMETRY -- phi alone is insufficient ----------------------------------------
print("\nMELT GEOMETRY (contiguity psi & skeleton modulus G_sk/G_s; lower dihedral angle = more wetting):")
for phi in (0.01, 0.05, 0.10):
    for th in (10.0, 40.0):
        psi = float(mixing.melt_contiguity(phi, th)); g = float(mixing.melt_skeleton_factor(phi, th))
        print(f"  phi={phi:.2f}, dihedral={th:2.0f} deg:  psi={psi:.2f},  G_sk/G_s={g:.2f}")
print("CRACK DENSITY (O'Connell-Budiansky dry shear reduction, nu0=0.25):")
for eps in (0.0, 0.1, 0.3):
    print(f"  crack density eps={eps:.1f}:  G_eff/G0 = {mixing.crack_density_modulus(1.0, 0.25, eps):.3f}")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import os
    os.makedirs(pathlib.Path(__file__).resolve().parent / "figs", exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["olivine background", "dislocation peak", "squirt peak"]
    for Mpp, lab in zip(per, labels):
        ax[0].loglog(f, Mpp * 1e9, lw=1.6, ls="--", label=lab)
    ax[0].loglog(f, total * 1e9, lw=2.6, c="k", label="total (= sum of channels)")
    ax[0].set_xlabel("frequency (Hz)"); ax[0].set_ylabel("loss compliance $-J''$ (1/GPa)")
    ax[0].set_title("(a) Co-active mechanisms: loss compliance adds"); ax[0].legend(fontsize=8)
    ax[1].fill_between(f, mixing.Qinv_of(MR), mixing.Qinv_of(MV), color="0.85", label="Voigt-Reuss bracket")
    ax[1].loglog(f, mixing.Qinv_of(HSu), lw=2, label="Hashin-Shtrikman +")
    ax[1].loglog(f, mixing.Qinv_of(HSl), lw=2, label="Hashin-Shtrikman -")
    ax[1].set_xlabel("frequency (Hz)"); ax[1].set_ylabel(r"$Q^{-1}$")
    ax[1].set_title("(b) Multimineralic: 80% olivine / 20% weak"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(pathlib.Path(__file__).resolve().parent / "figs" / "07_mixing_coactive.png", dpi=120)
    print("\nsaved demos/figs/07_mixing_coactive.png")
except Exception as e:
    print("(plot skipped:", e, ")")
