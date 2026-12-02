"""
Paper 1 -- seismic thermometry from one spectrum (Fig. 7; synthetic, known truth).

Truth: OlivineJF10 (bg_only) at T=1550 K, P=3 GPa, d=5 mm, observed at f=0.02 Hz.
Temperature posteriors (grain size marginalised, log-uniform) from V_S only, Q only, and joint
(V_S and Q from ONE spectrum -> no double counting). Reported (review round 2 wording):
  * the (T, ln d) trade-off of each observable as a RIDGE SLOPE dT/dln d at fixed datum (V_S and Q have
    different slopes -- that, not a Fisher determinant, is why the joint case constrains d at all);
  * posterior T sd for three grain-size priors (the V-only and Q-only widths are prior-limited);
  * T bias from model error: a 0.5% G_U or 1% density error biases V_S temperatures but not Q
    (Q^-1 is a ratio: unaffected by G_U and rho);
  * T bias from an assumed grain size, and from using a 1 Hz law for 0.02 Hz data;
  * the anelastic share of dlnV_S/dT, and the exact vs low-loss (1/2 cot) velocity correction.
The data are noise-free (the posterior widths are the stated data errors, not a noise draw).

Outputs: build/thermometry_joint.json, build/fig_p1_thermometry.{pdf,png}
Run (from the repository root):  python repro/paper1/thermometry_joint.py
"""
from __future__ import annotations
import json, pathlib, sys
import numpy as np
from scipy.optimize import brentq

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402
from gsmq import thermometry as th  # noqa: E402
from gsmq import inversion as inv  # noqa: E402

T0, P, d0, f = 1550.0, 3.0e9, 5.0e-3, 0.02
NT = 120
w0 = 2 * np.pi * np.array([f])


def mdl(T, d=d0):
    return gsmq.OlivineJF10(T=T, P=P, d=d, ntau=NT)


def V_of(T, d=d0, ff=f):
    return th.phase_velocity(mdl(T, d), [ff], th.density(T, P))[0]


def Q_of(T, d=d0, ff=f):
    return float(mdl(T, d).Qinv(2 * np.pi * np.array([ff]))[0])


V0, q0 = V_of(T0), Q_of(T0)
Tg = np.arange(1200.0, 2001.0, 5.0)
dg = np.logspace(np.log10(0.1e-3), np.log10(1e-1), 73)          # 24 per decade; priors are sub-ranges

cases = {
    "V 0.5%": dict(Vs_obs=V0, sig_lnV=0.005),
    "V 1%": dict(Vs_obs=V0, sig_lnV=0.01),
    "Q 10%": dict(Qinv_obs=q0, sig_lnQ=0.10),
    "Q 20%": dict(Qinv_obs=q0, sig_lnQ=0.20),
    "V 1% + Q 20%": dict(Vs_obs=V0, sig_lnV=0.01, Qinv_obs=q0, sig_lnQ=0.20),
    "V 0.5% + Q 10%": dict(Vs_obs=V0, sig_lnV=0.005, Qinv_obs=q0, sig_lnQ=0.10),
}
# model grids once (same forward model as gsmq.thermometry.invert_temperature, vectorised over cases)
VG = np.empty((dg.size, Tg.size)); QG = np.empty_like(VG)
for i, d in enumerate(dg):
    for j, T in enumerate(Tg):
        mm = mdl(T, d)
        VG[i, j] = th.phase_velocity(mm, [f], th.density(T, P))[0]; QG[i, j] = mm.Qinv(w0)[0]


def _ll(Vs_obs=None, sig_lnV=None, Qinv_obs=None, sig_lnQ=None):
    ll = np.zeros_like(VG)
    if Vs_obs is not None:
        ll -= 0.5 * ((np.log(VG) - np.log(Vs_obs)) / sig_lnV) ** 2
    if Qinv_obs is not None:
        ll -= 0.5 * ((np.log(QG) - np.log(Qinv_obs)) / sig_lnQ) ** 2
    return ll


full = {k: dict(loglik=_ll(**v)) for k, v in cases.items()}
PRIORS = {"0.1-100 mm": (0.1e-3, 1e-1), "1-30 mm": (1e-3, 3e-2), "3-10 mm": (3e-3, 1e-2)}


def marg(ll, prior):
    g = inv.grid_posterior(ll, Tg, dg, prior, normalize="marginal")     # gsmq.inversion
    return dict(T_mean=g["T_mean"], T_sd=g["T_sd"], lnd_sd=g["lnd_sd"],
                lnd_sd_prior=float(np.log(prior[1] / prior[0]) / np.sqrt(12))), g["pT"], g["p"]


posteriors = {pl: {k: marg(v["loglik"], pr)[0] for k, v in full.items()} for pl, pr in PRIORS.items()}

# ridge slopes at fixed datum (the physics of the trade-off)
def T_fix(target, which, d, ff=f, scaleV=1.0):
    g = (lambda T: V_of(T, d, ff) * scaleV - target) if which == "V" else (lambda T: Q_of(T, d, ff) - target)
    return brentq(g, 1200, 2000)


ridge = {k: (T_fix(tgt, k, 12e-3) - T_fix(tgt, k, 2e-3)) / np.log(6.0) for k, tgt in (("V", V0), ("Q", q0))}
# model error: interpret the true V (or Q) with a perturbed G_U / density
bias_model = {
    "V, G_U +0.5%": T_fix(V0, "V", d0, scaleV=np.sqrt(1.005)) - T0,
    "V, rho +1%": T_fix(V0, "V", d0, scaleV=1 / np.sqrt(1.01)) - T0,
    "Q, G_U or rho error": 0.0,          # Q^-1 = M''/M' is independent of G_U scaling and rho
}
bias_d = {"assume d=2 mm (V)": T_fix(V0, "V", 2e-3) - T0, "assume d=12 mm (V)": T_fix(V0, "V", 12e-3) - T0,
          "assume d=2 mm (Q)": T_fix(q0, "Q", 2e-3) - T0, "assume d=12 mm (Q)": T_fix(q0, "Q", 12e-3) - T0,
          "1 Hz law for 0.02 Hz V_S": T_fix(V0, "V", d0, ff=1.0) - T0}
# check: Q is exactly invariant to a G_U rescaling (ratio observable)
m = mdl(T0); m2 = gsmq.GSMModel.from_retardation(m.J_U / 1.005, m.dJ_ret / 1.005, m.tau_ret, m.eta_ss * 1.005)
q_inv_check = float(abs(m2.Qinv(w0)[0] / m.Qinv(w0)[0] - 1))

share = {int(T): th.dlnV_dT_decomposition(T, P, d0, f) for T in (1300.0, 1400.0, 1500.0, 1600.0, 1700.0)}
corr = {int(T): th.lowloss_velocity_correction(T, P, d0, f, alpha=0.257) for T in (1300.0, 1500.0, 1700.0)}

out = dict(truth=dict(T=T0, P=P, d=d0, f=f, Vs=float(V0), Qinv=q0),
           posteriors=posteriors["1-30 mm"], posteriors_by_prior=posteriors,
           ridge_dT_dlnd=ridge, T_bias_model_error_K=bias_model, T_bias_K=bias_d,
           Q_invariance_to_GU_scaling=q_inv_check,
           note=("Each single datum fixes a ridge in (T, ln d); V_S and Q ridges have different slopes, so the "
                 "joint posterior constrains d only where they cross. Widths depend on the d prior "
                 "(posteriors_by_prior). Q is immune to G_U and density errors; V_S is not."),
           anelastic_share={k: v for k, v in share.items()},
           lowloss_vs_exact={k: dict(exact=v[0], lowloss=v[1]) for k, v in corr.items()})
(ROOT / "build").mkdir(exist_ok=True)
(ROOT / "build" / "thermometry_joint.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k not in ("anelastic_share",)}, indent=1))

# ------------------------------------------------------------------ figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E401,E402
import figstyle as fs  # noqa: E402
fs.apply()
fig, ax = plt.subplots(1, 3, figsize=(fs.WIDTH_2COL, 2.5))
a = ax[0]
Ts = sorted(share)
a.plot(Ts, [-share[T]["anharmonic"] * 1e4 for T in Ts], color=fs.SERIES[0], ls=fs.STYLES[0], marker="o", ms=3)
a.plot(Ts, [-share[T]["total"] * 1e4 for T in Ts], color=fs.SERIES[1], ls=fs.STYLES[1], marker="s", ms=3)
a.text(1500, -share[1500]["anharmonic"] * 1e4 - 0.07, "anharmonic", fontsize=8, color=fs.INK2, ha="center", va="top")
a.text(1530, -share[1500]["total"] * 1e4 + 0.12, "total (anharmonic + anelastic)", fontsize=8, color=fs.INK2,
       ha="center", va="bottom", rotation=17)
for T in (Ts[0], Ts[-1]):
    a.annotate(f"{100*share[T]['anelastic_fraction']:.0f}%", (T, -share[T]["total"] * 1e4),
               xytext=(0, 5), textcoords="offset points", fontsize=8, color=fs.SERIES[1], ha="center", va="bottom")
a.text(0.97, 0.04, "% = anelastic share", transform=a.transAxes, ha="right", fontsize=8, color=fs.MUTED)
a.set(xlabel="T (K)", ylabel=r"$-\partial\ln V_S/\partial T$ ($10^{-4}$ K$^{-1}$)",
      title="(a) V$_S$ temperature sensitivity", ylim=(0, 1.8))
a = ax[1]
for k, (key, col, ls) in enumerate((("V 0.5%", 0, 0), ("Q 10%", 2, 1), ("V 0.5% + Q 10%", 1, 2))):
    _, pT, _ = marg(full[key]["loglik"], PRIORS["1-30 mm"])
    sd = posteriors["1-30 mm"][key]["T_sd"]
    a.plot(Tg, pT / pT.max(), color=fs.SERIES[col], ls=fs.STYLES[ls], label=f"{key} (σ={sd:.0f} K)")
a.axvline(T0, color=fs.MUTED, lw=0.6, ls=":")
a.set(xlabel="T (K)", ylabel="posterior (normalised)", title="(b) T from V, Q, joint", xlim=(1350, 1800),
      ylim=(0, 1.55), yticks=[0, 0.5, 1])
a.legend(loc="upper center", fontsize=8, ncol=1)
a = ax[2]
for key, col, ls in (("V 0.5%", 0, "-"), ("Q 10%", 2, "--"), ("V 0.5% + Q 10%", 1, "-.")):
    _, _, p = marg(full[key]["loglik"], PRIORS["0.1-100 mm"])
    # highest-posterior-density regions enclosing 95 and 68 % (gsmq.inversion.hpd_contour_levels); cells have equal
    # measure in (T, ln d) (uniform T step, log-spaced d, prior uniform in T and ln d)
    lv, pr = inv.hpd_contour_levels(p, (0.95, 0.68))
    a.contour(Tg, dg * 1e3, p, levels=lv, colors=[fs.SERIES[col]], linestyles=[ls],
              linewidths=[0.55 if q_ > 0.9 else 1.3 for q_ in pr])
a.plot(T0, d0 * 1e3, "*", color=fs.INK, ms=8)
a.set_yscale("log"); a.set(xlabel="T (K)", ylabel="grain size d (mm)", xlim=(1350, 1800), ylim=(0.1, 100),
                           title="(c) 68, 95% regions, wide prior")
a.plot([], [], color=fs.INK2, lw=1.3, label="68%"); a.plot([], [], color=fs.INK2, lw=0.55, label="95%")
a.legend(loc="upper left", fontsize=8, handlelength=1.8)
a.text(0.97, 0.04, f"dT/dln d at\nfixed datum:\nV$_S$ {ridge['V']:.0f} K, Q {ridge['Q']:.0f} K", transform=a.transAxes,
       ha="right", va="bottom", fontsize=8, color=fs.INK2, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
_bb = dict(fc="white", ec="none", alpha=0.85, pad=0.5)
a.text(1360, 0.13, "V$_S$", color=fs.INK2, fontsize=8, bbox=_bb); a.text(1360, 0.5, "Q", color=fs.INK2, fontsize=8, bbox=_bb)
fig.tight_layout(w_pad=1.0)
fig.savefig(ROOT / "build" / "fig_p1_thermometry.pdf"); fig.savefig(ROOT / "build" / "fig_p1_thermometry.png", dpi=150)
