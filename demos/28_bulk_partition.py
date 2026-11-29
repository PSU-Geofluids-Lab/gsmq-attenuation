"""
Demo 28. How bulk and shear loss combine into Q_P: the exact partition.

Run (from the repository root):  python demos/28_bulk_partition.py
Physics: an isotropic medium dissipates energy independently in bulk and in shear, through K*(w) and mu*(w).
The P-wave modulus is M_P* = K* + (4/3) mu*, so with REAL-part weights
    Q_P^-1 = L_K Q_K^-1 + L_S Q_S^-1,    L_K = K'/M_P',  L_S = (4/3) mu'/M_P',  L_K + L_S = 1
holds EXACTLY (no low-loss expansion). Writing L_S = (4/3)(V_S/V_P)^2 with phase velocities adds an O(Q^-2) error.
In bulk: wave-induced (mesoscopic) pressure diffusion in a water-saturated sandstone slab
(gsmq.MesoscopicFlowModel, exact 200-mode GSM); in shear: a frequency-independent Q_S (an idealised
absorption band, not itself a finite GSM). The bulk share of Q_P^-1 peaks where the flow relaxes and grows with
V_P/V_S because L_K = 1 - (4/3)(V_S/V_P)^2.
Related: Paper 2 Section on the observation operator and Fig. 5 (repro/paper2/fig05_partition.py);
docs/theory_bulk.md; API gsmq.observation.
Figure: demos/figs/28_bulk_partition.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq.observation import observables, partition_weights, partition_velocity_form_error
from _plotstyle import save, plt, PAL, INK2

# illustrative water-saturated sandstone (not a calibration)
K_s, K_dry, phi = 37e9, 10e9, 0.20           # quartz grains, drained frame, porosity
K_w, eta_w, kappa, L = 2.25e9, 1e-3, 1e-13, 0.2   # water, permeability [m^2], drainage half-length [m]
mu0, Q_S, rho = 9e9, 30.0, 2300.0            # shear modulus, constant shear Q, density
bulk = gsmq.MesoscopicFlowModel(K_dry=K_dry, K_s=K_s, phi=phi, K_f=K_w, eta_f=eta_w, kappa=kappa, L=L)
print(f"MesoscopicFlowModel: K_dry = {K_dry/1e9:g} GPa -> Gassmann K_u = {bulk.C_u/1e9:.2f} GPa, "
      f"alpha_B = {bulk.alpha_B:.3f}, D = {bulk.D_hyd:.3g} m^2/s, tau_1 = {bulk.tau_1:.3g} s")

f = np.logspace(-1, 4, 300); w = 2 * np.pi * f
Kc = bulk.complex_modulus(w)
muc = mu0 * (1 + 1j / Q_S) * np.ones_like(w)
o = observables(Kc, muc, rho)
qK_contrib, qS_contrib = o["L_K"] * o["Qinv_K"], o["L_S"] * o["Qinv_S"]
resid = np.max(np.abs(qK_contrib + qS_contrib - o["Qinv_P"]) / o["Qinv_P"])
share = qK_contrib / o["Qinv_P"]
ipk = np.argmax(o["Qinv_K"])
print(f"partition identity Q_P^-1 = L_K Q_K^-1 + L_S Q_S^-1: max rel. residual {resid:.1e}")
print(f"Q_K^-1 peak {o['Qinv_K'][ipk]:.4f} at {f[ipk]:.2f} Hz; there Q_P^-1 = {o['Qinv_P'][ipk]:.4f}, "
      f"L_K = {o['L_K'][ipk]:.3f}, bulk share of Q_P^-1 = {share[ipk]:.1%}, V_P/V_S = {o['VpVs'][ipk]:.3f}")
err = partition_velocity_form_error(Kc, muc, rho)
print(f"velocity-form weights (4/3)(V_S/V_P)^2: max |error in Q_P^-1| = {np.max(np.abs(err)):.1e} "
      f"(= {np.max(np.abs(err) / o['Qinv_P']):.1%} of Q_P^-1)")

# bulk share vs V_P/V_S: vary the (real) shear modulus at the bulk loss peak
r = np.linspace(1.45, 2.6, 120)
Kpk = Kc[ipk]
mus = Kpk.real / (r ** 2 - 4.0 / 3.0)                  # Vp/Vs from real parts: r^2 = (K' + 4/3 mu')/mu'
share_r = []
for mu_r in mus:
    oo = observables(np.array([Kpk]), np.array([mu_r * (1 + 1j / Q_S)]), rho)
    share_r.append(float(oo["L_K"][0] * oo["Qinv_K"][0] / oo["Qinv_P"][0]))
LK_r, LS_r = partition_weights(Kpk.real + 0j * r, mus + 0j)
for rr in (1.6, 1.8, 2.2):
    print(f"  V_P/V_S = {rr}: L_K = {np.interp(rr, r, LK_r):.3f}, bulk share of Q_P^-1 at the peak = "
          f"{np.interp(rr, r, share_r):.1%}")

# ================================================================ figure
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
a = ax[0]
a.loglog(f, o["Qinv_K"], color=PAL[0], ls="--", label=r"bulk $Q_K^{-1}$ (mesoscopic flow)")
a.loglog(f, o["Qinv_S"], color=PAL[1], ls="--", label=rf"shear $Q_S^{{-1}}$ (constant, $Q_S$ = {Q_S:g})")
a.loglog(f, qK_contrib, color=PAL[0], label=r"$L_K Q_K^{-1}$")
a.loglog(f, qS_contrib, color=PAL[1], label=r"$L_S Q_S^{-1}$")
a.loglog(f, o["Qinv_P"], color="k", lw=2.4, alpha=0.35, label=r"$Q_P^{-1}$ = sum (exact)")
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title=r"(a) $Q_K^{-1}$, $Q_S^{-1}$ and their weighted contributions",
      ylim=(1e-4, 0.3))
a.legend(loc="lower left", fontsize=7)

a = ax[1]
a.semilogx(f, share, color=PAL[2], label=r"bulk share $L_K Q_K^{-1}/Q_P^{-1}$")
a.semilogx(f, o["L_K"], color=PAL[3], ls="--", label=r"weight $L_K=K'/M_P'$")
a.axvline(f[ipk], color=INK2, lw=0.7, ls=":")
a.text(f[ipk] * 1.2, 0.03, r"$Q_K^{-1}$ peak", fontsize=7.5, color=INK2)
a.set(xlabel="frequency f (Hz)", ylabel="fraction (dimensionless)", title="(b) bulk share of $Q_P^{-1}$ vs frequency",
      ylim=(0, 1))
a.legend(loc="upper left", fontsize=7)

a = ax[2]
a.plot(r, share_r, color=PAL[2], label=r"bulk share at the $Q_K^{-1}$ peak")
a.plot(r, LK_r, color=PAL[3], ls="--", label=r"$L_K=1-\frac{4}{3}(V_S/V_P)^2$")
a.plot(r, LS_r, color=PAL[4], ls=":", label=r"$L_S$")
a.set(xlabel=r"$V_P/V_S$ (varied through $\mu'$)", ylabel="fraction (dimensionless)",
      title=r"(c) bulk share vs $V_P/V_S$ (at the peak)", ylim=(0, 1), xlim=(r[0], r[-1]))
a.legend(loc="center right", fontsize=7)
fig.suptitle("Exact partition of P-wave attenuation into bulk and shear loss (gsmq.observation)", fontsize=10)
fig.tight_layout()
save(fig, "28_bulk_partition")
