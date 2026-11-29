"""
Demo 19. Bulk Maxwell vs bulk SLS, and the isotropic GSM (shear GSM + bulk GSM; Tobie et al. 2025 eqs. 15-20).

Run (from the repository root):  python demos/19_bulk_maxwell_sls.py
Shows: (a, b) T25 eq. 19 bulk Maxwell K~(w) reproduced by the GSM (markers) and the admissible bulk SLS with the
same unrelaxed modulus and time; (c) K(t): the bulk Maxwell relaxes ALL volumetric stiffness (a bulk fluid), the
SLS keeps K_R; (d) T25 eq. 20 tidal dissipation, split into its shear and bulk parts, equals the time-averaged
dissipation rate D = adot^T H adot of the shear and bulk parts, computed from their (K, H, B) (markers).
Parameters are illustrative for a partially molten silicate (G = 40 GPa, eta = 1e18 Pa s; K = 100 GPa,
zeta = 1e16 Pa s; K_R = 60 GPa).
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq import rheology_library as rl
from _plotstyle import save, plt, PAL, INK2

K, zeta, KR = 100e9, 1e16, 60e9
bm = rl.bulk_maxwell(K, zeta)
bs = rl.bulk_sls(K, KR, zeta / K)
shear = rl.AndradeCreepModel.from_tobie(40e9, 1e18, 0.3, tau_min=1e-6, tau_max=1e16)
f = np.logspace(-11, -1, 160); w = 2 * np.pi * f
print(f"bulk Maxwell vs T25 eq. 19: max rel dev {np.max(np.abs(bm.complex_modulus(w)/bm.modulus_analytical(w)-1)):.1e}; "
      f"K(w->0) = {bm.M_prime(np.array([1e-16]))[0]:.2e} Pa (fluid); bulk SLS K_R = {bs.C_relax/1e9:.1f} GPa")

fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.0))
for k, (lab, m) in enumerate([("bulk Maxwell (T25 eq. 19)", bm), (r"bulk SLS, $K_R$ = 60 GPa", bs)]):
    ax[0, 0].semilogx(f, m.M_prime(w) / 1e9, color=PAL[k], label=lab)
    ax[0, 1].loglog(f, m.Qinv(w), color=PAL[k], label=lab)
    t = np.logspace(2, 10, 150)
    ax[1, 0].semilogx(t, rl.relaxation_function(m, t) / 1e9, color=PAL[k], label=lab)
Ma = bm.modulus_analytical(w)
ax[0, 0].plot(f[::10], Ma.real[::10] / 1e9, "o", mfc="none", mec=PAL[0], ms=4.5, label="T25 eq. 19 closed form")
ax[0, 1].plot(f[::10], (Ma.imag / Ma.real)[::10], "o", mfc="none", mec=PAL[0], ms=4.5)
ax[0, 0].set(xlabel="frequency f (Hz)", ylabel=r"Re $K$ (GPa)", title="(a) bulk storage modulus")
ax[0, 1].set(xlabel="frequency f (Hz)", ylabel=r"$Q_K^{-1}$", title="(b) bulk attenuation", ylim=(1e-4, 1e4))
ax[1, 0].set(xlabel="time t (s)", ylabel=r"$K(t)$ (GPa)", title="(c) volumetric relaxation (step in tr $\\varepsilon$)")
ax[0, 0].legend(loc="upper left")
eps = np.array([[1.0, 0.3, 0.0], [0.3, -0.4, 0.1], [0.0, 0.1, 0.6]]) * 1e-6    # real amplitude, tr = 1.2e-6
for k, (lab, bulk) in enumerate([("bulk Maxwell", bm), ("bulk SLS", bs)]):
    iso = rl.IsotropicGSM(shear, bulk)
    h_tot = np.array([iso.dissipation_rate(x, eps) for x in w[::4]])
    h_bulk = np.array([0.5 * x * iso.K(x)[0].imag * np.trace(eps) ** 2 for x in w[::4]])
    h_pot = np.array([iso.dissipation_from_potentials(x, eps) for x in w[::4]])
    ax[1, 1].loglog(f[::4], h_tot, color=PAL[k], label=f"eq. 20 total, {lab}")
    ax[1, 1].loglog(f[::4], h_bulk, color=PAL[k], ls="--", lw=1.2, label=f"eq. 20 bulk part, {lab}")
    ax[1, 1].plot(f[::16], h_pot[::4], "o", mfc="none", mec=PAL[k], ms=4.5)
    print(f"  {lab}: max |eq.20 / <adot H adot> - 1| = {np.max(np.abs(h_tot/h_pot-1)):.1e}")
ax[1, 1].set(xlabel="frequency f (Hz)", ylabel=r"$\langle\mathcal{D}\rangle$ (W m$^{-3}$)",
             title="(d) T25 eq. 20 (lines) = cycle-averaged $\\dot\\alpha^T H\\dot\\alpha$ (markers)")
ax[1, 1].legend(loc="lower right", fontsize=6.5)
fig.suptitle("Bulk Maxwell vs bulk SLS, and the isotropic GSM (Andrade in shear, Maxwell or SLS in bulk)", fontsize=10)
fig.tight_layout()
save(fig, "19_bulk_maxwell_sls", "bulk_isotropic")
