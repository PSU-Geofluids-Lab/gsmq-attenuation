"""
Demo 21 -- Nonlinear dislocation back stress (Breithaupt et al. 2023; Hein et al. 2025) and its linear tangents.

Run (from the repository root):  python demos/21_dislocation_backstress.py
Shows: (a) Breithaupt Fig. 2 stress-reduction transients (forward creep for small drops, Bauschinger reverse
strain for large drops) from the nonlinear GSM (Psi = 1/2 E_U (eps - eps_p)^2 + sigma_rho^2/(2M), convex dual
dissipation potentials for glide and recovery); (b) at fixed bias, Q^-1 = tan(delta_1) barely depends on the
amplitude while the harmonic distortion grows with it; (c) the small-amplitude Q^-1(f) of the nonlinear model
equals the EXACT tangent GSM (a Burgers element); Hein's linearised back-stress SLS is its high-frequency limit;
(d) VBRc `backstress_linear` (Hein 2025) = gsmq.BackstressModel, a one-mode GSM, across stress.
Nonlinear integrations take ~1 min.
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq.dislocation import breithaupt_stress_dip_model
from gsmq.vbr_reference import backstress_linear_vbrc
from _plotstyle import save, plt, PAL, INK2

fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.0))
m0, sig0, sr0 = breithaupt_stress_dip_model()
t = np.linspace(0, 1000, 3000)
for k, red in enumerate((5, 30, 69, 79)):
    _, ep = m0.transient(t, lambda tt, r=red: sig0 * (1 - r / 100), sr0)
    ax[0, 0].plot(t, ep * 1e3, color=PAL[k], label=f"{red}% stress drop")
ax[0, 0].axhline(0, color=INK2, lw=0.6)
ax[0, 0].set(xlabel="time after reduction (s)", ylabel=r"plastic strain $\times 10^3$",
             title="(a) Breithaupt Fig. 2 set-up (1523 K; clipped at 4)", ylim=(-3, 4))
ax[0, 0].legend(loc="upper right", fontsize=6.8)

m = gsmq.DislocationCreep(T=1473.0, d=1e-3, large_grain=True)
amps = np.array([0.5, 2, 5, 10, 15]) * 1e6
res = [m.forced_oscillation_full(1e-3, a, 20e6, ncyc=30, ppc=300) for a in amps]
ax[0, 1].plot(amps / 1e6, [r["Qinv"] for r in res], "o-", color=PAL[0], label=r"$Q^{-1}=\tan\delta_1$")
ax[0, 1].plot(amps / 1e6, [r["THD"] for r in res], "s--", color=PAL[1], label="harmonic distortion (THD)")
ax[0, 1].set(xlabel=r"stress amplitude $\sigma_A$ (MPa)", ylabel=r"$Q^{-1}$ and THD (dimensionless)",
             title="(b) fixed bias 20 MPa, 1 mHz", yscale="log")
ax[0, 1].legend(loc="center left", fontsize=6.8)
print("amplitude sweep (bias 20 MPa, 1 mHz): (sigma_A MPa, Q^-1, THD) =",
      ", ".join(f"({a / 1e6:g}, {r['Qinv']:.4f}, {r['THD']:.1e})" for a, r in zip(amps, res)))

tg, sls = m.tangent_gsm(20e6), m.tangent_sls(20e6)
f = np.logspace(-7, 0, 150)
ax[1, 0].loglog(f, tg.Qinv(2 * np.pi * f), color=PAL[0], label="exact tangent GSM (Burgers)")
ax[1, 0].loglog(f, sls.Qinv(2 * np.pi * f), color=PAL[1], ls="--", label="Hein back-stress SLS")
fn = np.array([1e-5, 1e-4, 1e-3, 1e-2])
qn = [m.forced_oscillation_full(x, 0.4e6, 20e6, ncyc=40, ppc=400)["Qinv"] for x in fn]
ax[1, 0].plot(fn, qn, "o", mfc="none", mec=INK2, ms=5.5, label=r"nonlinear model, $\sigma_A$ = 0.4 MPa")
print("small-amplitude Q^-1: nonlinear", np.round(qn, 4), " tangent", np.round(tg.Qinv(2 * np.pi * fn), 4))
ax[1, 0].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title="(c) small amplitude: tangent GSM (bias 20 MPa)")
ax[1, 0].legend(loc="lower left", fontsize=6.8)

f2 = np.logspace(-4, 2, 120)
for k, s in enumerate((0.1, 1.0, 10.0)):
    bm = gsmq.BackstressModel(T=1400.0, sig_MPa=s, d=1e-3)
    ax[1, 1].loglog(f2, bm.Qinv(2 * np.pi * f2), color=PAL[k], label=rf"$\sigma$ = {s} MPa")
    ref = backstress_linear_vbrc(f2, 1400.0, sig_MPa=s, d_um=1000.0)
    ax[1, 1].plot(f2[::12], ref["Qinv"][::12], "o", mfc="none", mec=PAL[k], ms=4.5)
    print(f"  BackstressModel sigma={s} MPa vs VBRc backstress_linear: max rel dev "
          f"{np.max(np.abs(bm.Qinv(2*np.pi*f2)/ref['Qinv']-1)):.1e}")
ax[1, 1].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$",
             title="(d) VBRc backstress_linear (markers) = one-mode GSM")
ax[1, 1].legend(loc="lower left", fontsize=6.8)
fig.suptitle("Dislocation back stress: nonlinear GSM (Breithaupt 2023) and its linear tangents (Hein 2025)", fontsize=10)
fig.tight_layout()
save(fig, "21_dislocation_backstress", "dislocation_backstress")
