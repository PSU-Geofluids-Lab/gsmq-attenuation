"""
Demo 38. Seismic thermometry from one spectrum: velocity and Q are two observables of the same M*(w).

Run (from the repository root):  python demos/38_seismic_thermometry.py
Physics: the shear-wave phase velocity V = 1/Re sqrt(rho/M*(w)) and Q^-1 = M''/M' come from ONE complex modulus, so
a V_S -> T conversion always contains an attenuation model. The temperature derivative splits into an anharmonic
part (the unrelaxed modulus G_U(T) and density) and an anelastic part (the spectrum sliding with T); the classic
low-loss correction ln(V_U/V) ~ (1/2) cot(alpha pi/2) Q^-1 (power-law band) can be compared with the exact value.
Finally a synthetic observation (truth: OlivineJF10 at 1550 K, 3 GPa, 5 mm, f = 0.02 Hz) is inverted for T on a
grid with grain size marginalised (log-uniform, 1-30 mm), using V_S only, Q only, and both (joint, no double
counting because both come from one spectrum). Data errors: 0.5% in V_S, 10% in Q^-1; data are noise-free.
The posterior widths are set largely by the grain-size prior (V_S and Q trade T against d along different ridges);
the joint posterior is not guaranteed to be narrower than each single-datum marginal.
Related: Paper 1 thermometry section and figure (repro/paper1/thermometry_joint.py); API gsmq.thermometry.
Figure: demos/figs/38_seismic_thermometry.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq import thermometry as th
from _plotstyle import save, plt, PAL, INK2

P, d0, f0, T0 = 3e9, 5e-3, 0.02, 1550.0
mat = lambda T, P, d: gsmq.OlivineJF10(T=T, P=P, d=d, ntau=40)     # noqa: E731  (coarser band grid: faster)

Ts = np.arange(1300.0, 1751.0, 50.0)
dec = [th.dlnV_dT_decomposition(T, P, d0, f0, material=mat) for T in Ts]
for T, r in zip(Ts[::3], dec[::3]):
    print(f"T = {T:g} K: dlnV_S/dT = {r['total']*1e4:.3f}e-4 /K (anharmonic {r['anharmonic']*1e4:.3f}e-4, anelastic "
          f"{r['anelastic']*1e4:.3f}e-4; anelastic share {r['anelastic_fraction']:.0%}), Q^-1 = {r['Qinv']:.4f}")
alpha_pl = 0.257                                  # JF10 bg_only band exponent (power-law frequency dependence of Q)
corr = np.array([th.lowloss_velocity_correction(T, P, d0, f0, alpha_pl, material=mat) for T in Ts])
print(f"velocity correction ln(V_U/V) at {Ts[-1]:g} K: exact {corr[-1, 0]:.4f}, low-loss (1/2)cot(alpha pi/2)Q^-1 "
      f"{corr[-1, 1]:.4f}")

truth = mat(T0, P, d0)
V_obs = th.phase_velocity(truth, [f0], th.density(T0, P))[0]
Q_obs = float(truth.Qinv(2 * np.pi * np.array([f0]))[0])
grid = dict(T_grid=np.arange(1300.0, 1801.0, 10.0), d_grid=np.logspace(-3, np.log10(3e-2), 8), material=mat)
post = {r"$V_S$ only": th.invert_temperature(f0, P, Vs_obs=V_obs, sig_lnV=0.005, **grid),
        r"$Q^{-1}$ only": th.invert_temperature(f0, P, Qinv_obs=Q_obs, sig_lnQ=0.1, **grid),
        "joint": th.invert_temperature(f0, P, Vs_obs=V_obs, sig_lnV=0.005, Qinv_obs=Q_obs, sig_lnQ=0.1, **grid)}
print(f"synthetic datum at {f0} Hz: V_S = {V_obs:.1f} m/s, Q^-1 = {Q_obs:.4f} (truth T = {T0:g} K, d = {d0*1e3:g} mm)")
for k, r in post.items():
    print(f"  {k.replace('$', '').replace('^{-1}', '^-1'):10s}: T = {r['T_mean']:.0f} +/- {r['T_sd']:.0f} K "
          f"(grid {r['T_grid'].size} T x {r['d_grid'].size} d)")

# ================================================================ figure
fig, ax = plt.subplots(1, 3, figsize=(12.8, 3.9))
a = ax[0]
a.plot(Ts, [-r["total"] * 1e4 for r in dec], "o-", color="k", ms=3, label="total")
a.plot(Ts, [-r["anharmonic"] * 1e4 for r in dec], "s--", color=PAL[0], ms=3, label=r"anharmonic ($G_U(T)$, $\rho(T)$)")
a.plot(Ts, [-r["anelastic"] * 1e4 for r in dec], "^:", color=PAL[1], ms=3, label="anelastic (spectrum shift)")
a.set(xlabel="temperature T (K)", ylabel=r"$-\partial\ln V_S/\partial T$ ($10^{-4}$ K$^{-1}$)",
      title=f"(a) temperature sensitivity of $V_S$ at {f0} Hz, d = {d0*1e3:g} mm")
a.legend(loc="upper left", fontsize=7)

a = ax[1]
a.plot(Ts, corr[:, 0] * 100, color=PAL[2], label=r"exact $\ln(V_U/V)$")
a.plot(Ts, corr[:, 1] * 100, color=PAL[3], ls="--", label=rf"low-loss $\frac{{1}}{{2}}\cot(\alpha\pi/2)Q^{{-1}}$, $\alpha$ = {alpha_pl}")
a.set(xlabel="temperature T (K)", ylabel=r"anelastic velocity reduction (%)",
      title="(b) exact vs low-loss velocity correction")
a.legend(loc="upper left", fontsize=7)

a = ax[2]
for k, (lab, r) in enumerate(post.items()):
    a.plot(r["T_grid"], r["pT"] / np.trapezoid(r["pT"], r["T_grid"]), color=PAL[k + 4], ls=("-", "--", "-")[k],
           lw=(1.6, 1.6, 2.4)[k], label=f"{lab}: {r['T_mean']:.0f} $\\pm$ {r['T_sd']:.0f} K")
a.axvline(T0, color="k", lw=0.8, ls=":"); a.text(T0 + 8, 0.55, "truth", transform=a.get_xaxis_transform(), fontsize=7.5,
                                               va="top", color=INK2)
a.set(xlabel="temperature T (K)", ylabel=r"posterior density (K$^{-1}$)",
      title="(c) T from one datum, grain size marginalised")
a.legend(loc="upper left", fontsize=7)
fig.suptitle("Seismic thermometry with one relaxation spectrum (gsmq.thermometry, OlivineJF10, 3 GPa)", fontsize=10)
fig.tight_layout()
save(fig, "38_seismic_thermometry")
