"""
Paper 1 -- inversion example 1 (Fig. 3): what Q^-1(f) alone constrains (synthetic, known truth).

Truth: broadband olivine (JF10 bg_only extended Burgers + Maxwell) at T=1573 K, P=3 GPa, d=5 mm.
Data: Q^-1 at 12 frequencies in 0.005-0.1 Hz (surface-wave band), 5% (1-sigma, log) noise.

(a) FORM inversion (no state variables): admissible spectrum Delta_n >= 0 on a fixed log-tau grid,
    C_u = 1 (Q^-1 is a ratio: only Delta_n/C_u is identifiable -- exact by construction, not a test).
    Findings reported (review round 2 wording):
      * the data are fitted equally well for every smoothing weight; the recovered spectrum is not
        unique, and OUTSIDE the sensitivity window it is set by the regulariser (spread vs smoothing
        reported, not a single number);
      * the tidal (M2) Q predicted from an in-band fit is a distribution over noise and regulariser --
        reported as quantiles of Q^-1_pred/Q^-1_true, not one draw.
(b) STATE inversion (T, d), JF10 forward model, grid posterior, log-uniform d prior 1-30 mm.
      * seismic band -> T-d ridge, slope m_a R T^2/(E+PV*); the T posterior width is the ridge slope x
        the prior width of ln d (prior-limited), shown by varying the prior;
      * M2 does not break the ridge because Q^-1(M2) varies only a few % along it (reported directly);
      * truth near the prior edge -> biased posterior mean (reported).

Outputs: build/fig_p1_inversion_identifiability.{pdf,png}, build/inversion_identifiability.json
Run (from the repository root):  python repro/paper1/inversion_identifiability.py
"""
from __future__ import annotations
import json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402,F401
from gsmq import vbr_reference as vr  # noqa: E402
from gsmq.learned import fit_admissible_spectrum  # noqa: E402
from gsmq import inversion as inv  # noqa: E402

rng = np.random.default_rng(42)
W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731
F_M2 = 2.2366e-5

TRUTH = dict(T=1573.0, P=3.0e9, d=5.0e-3)
f_obs = np.logspace(np.log10(0.005), np.log10(0.1), 12)
sig_log, sig_m2 = 0.05, 0.10
f_all = np.concatenate([f_obs, [F_M2]])


def q_jf10(T, d, f, P=TRUTH["P"]):
    return vr.eburgers_vbrc(np.asarray(f, float), T, P, d * 1e6, fit="bg_only", ntau=300)["Qinv"]


q_true_all = q_jf10(TRUTH["T"], TRUTH["d"], f_all)
q_true, q_m2_true = q_true_all[:-1], q_true_all[-1]
q_obs = q_true * np.exp(sig_log * rng.standard_normal(q_true.size))
q_m2_obs = q_m2_true * np.exp(sig_m2 * rng.standard_normal())

# ------------------------------------------------------------------ (a) form inversion
TAU_GRID = dict(tau_min=1e-3, tau_max=1e7, n_modes=40)
win = (1 / (2 * np.pi * f_obs.max()), 1 / (2 * np.pi * f_obs.min()))
SMOOTH = (3e-3, 3e-2, 3e-1)
n_boot = 100
form = {}
import os, pickle  # noqa: E401,E402
_cache = os.environ.get("ID_INV_CACHE")          # optional pickle of (form, Q grid): figure iteration only
_cached = pickle.loads(pathlib.Path(_cache).read_bytes()) if _cache and pathlib.Path(_cache).exists() else None
for sm in (() if _cached else SMOOTH):
    S_in, S_out, m2pred, chi2, dens = [], [], [], [], []
    for b in range(n_boot):
        qb = q_true * np.exp(sig_log * rng.standard_normal(q_true.size))   # independent noise draws
        m = fit_admissible_spectrum(W(f_obs), qb, C_u=1.0, smooth=sm, seed=b, **TAU_GRID)
        tau = m.tau_n
        inb = (tau >= win[0]) & (tau <= win[1])
        S_in.append(m.Delta_n[inb].sum()); S_out.append(m.Delta_n[~inb].sum())
        m2pred.append(float(m.Qinv(W([F_M2]))[0]) / q_m2_true)
        chi2.append(float(np.mean(((np.log(m.Qinv(W(f_obs))) - np.log(qb)) / sig_log) ** 2)))
        dens.append(m.Delta_n / np.log(tau[1] / tau[0]))
    S_in, S_out, m2pred = map(np.array, (S_in, S_out, m2pred))
    form[sm] = dict(relsd_in=float(S_in.std() / S_in.mean()), relsd_out=float(S_out.std() / S_out.mean()),
                    m2_ratio_q16=float(np.percentile(m2pred, 16)), m2_ratio_med=float(np.median(m2pred)),
                    m2_ratio_q84=float(np.percentile(m2pred, 84)), chi2_per_datum=float(np.median(chi2)),
                    tau=tau.tolist(), dens_q=np.percentile(np.array(dens), [16, 50, 84], axis=0).tolist())

# ------------------------------------------------------------------ (b) (T, d) grid posterior
Tg = np.linspace(1250.0, 1950.0, 141)
dg = np.logspace(np.log10(0.3e-3), np.log10(1e-1), 61)          # superset; priors are sub-ranges
if _cached:
    form, Q = _cached
else:
    Q = np.array([[q_jf10(T, d, f_all) for T in Tg] for d in dg])     # (nd, nT, nf+1)
    if _cache:
        pathlib.Path(_cache).write_bytes(pickle.dumps((form, Q)))


def loglik(qo, qm2=None):
    ll = inv.lnQ_loglik(Q[..., :-1], qo, sig_log)
    if qm2 is not None:
        ll = ll - 0.5 * ((np.log(Q[..., -1]) - np.log(qm2)) / sig_m2) ** 2
    return ll


def post_T(ll, d_prior=(1e-3, 3e-2)):
    g = inv.grid_posterior(ll, Tg, dg, d_prior, normalize="marginal")      # p scaled to max 1 (contours below)
    return g["T_mean"], g["T_sd"], g["p"]


ll_s, ll_t = loglik(q_obs), loglik(q_obs, q_m2_obs)
muS, sdS, pS = post_T(ll_s)
muT, sdT, pT_ = post_T(ll_t)
sel = (dg >= 1e-3) & (dg <= 3e-2)
ridge_T, slope = inv.ridge_line(ll_s, Tg, dg, sel)
# Q^-1(M2) along the seismic ridge (d in the prior range)
qm2_ridge = np.array([Q[i, np.argmax(ll_s[i]), -1] for i in np.where(sel)[0]])
m2_ridge_var = float(qm2_ridge.max() / qm2_ridge.min() - 1)
# prior dependence of the T posterior width
prior_sd = {}
for lab, dp in (("0.3-100 mm", (0.3e-3, 1e-1)), ("1-30 mm", (1e-3, 3e-2)), ("3-10 mm", (3e-3, 1e-2))):
    prior_sd[lab] = dict(T_sd=post_T(ll_s, dp)[1], ridge_x_prior=inv.prior_limited_sd(slope, dp))
# truth near the prior edge (noise-free data): bias of the posterior mean
edge = {}
for lab, (Tt, dt) in (("T=1450 K, d=1.2 mm", (1450.0, 1.2e-3)), ("T=1700 K, d=25 mm", (1700.0, 25e-3))):
    mu = post_T(loglik(q_jf10(Tt, dt, f_obs)))[0]
    edge[lab] = dict(T_true=Tt, T_mean=mu, bias=mu - Tt)

out = dict(truth=TRUTH, d_prior_mm=[1.0, 30.0], f_obs_Hz=[float(x) for x in f_obs], sig_log=sig_log,
           sensitivity_window_s=[float(w) for w in win],
           form_by_smoothing={str(k): {kk: vv for kk, vv in v.items() if kk not in ("tau", "dens_q")}
                              for k, v in form.items()},
           T_seismic_only_mean=muS, T_seismic_only_sd=sdS, T_with_M2_mean=muT, T_with_M2_sd=sdT,
           ridge_dT_dlnd=slope, M2_Qinv_variation_along_ridge=m2_ridge_var,
           T_sd_by_prior=prior_sd, prior_edge_bias=edge)
(ROOT / "build").mkdir(exist_ok=True)
(ROOT / "build" / "inversion_identifiability.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ------------------------------------------------------------------ figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E401,E402
import figstyle as fs  # noqa: E402
fs.apply()
fig, ax = plt.subplots(1, 3, figsize=(fs.WIDTH_2COL, 2.5))
a = ax[0]
ff = np.logspace(-6, 1, 200)
fs.bands(a, ("tidal", "seismic"))
a.loglog(ff, q_jf10(TRUTH["T"], TRUTH["d"], ff), color=fs.INK, lw=1.2)
a.annotate("truth (JF10)", (ff[185], q_jf10(TRUTH["T"], TRUTH["d"], ff[185:186])[0]), xytext=(0, -10),
           textcoords="offset points", fontsize=8, color=fs.INK2, ha="center", va="top")
for k, sm in enumerate(SMOOTH):
    m = fit_admissible_spectrum(W(f_obs), q_obs, C_u=1.0, smooth=sm, seed=0, **TAU_GRID)
    a.loglog(ff, m.Qinv(W(ff)), color=fs.SERIES[k], ls=fs.STYLES[k + 1], lw=1.1, label=f"fit, $w$ = {sm:g}")
a.loglog(f_obs, q_obs, "o", color=fs.INK, ms=3, zorder=5, label="data (5%)")
a.set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$", title="(a) in-band fits, extrapolated")
a.legend(loc="lower left", fontsize=8, handlelength=2.2)
a.set_ylim(1e-5, 30); a.set_xlim(2e-7, 20)   # room below the curves for the legend, above them for the band labels
a = ax[1]
a.axvspan(*win, color=fs.BAND, zorder=0, lw=0)
for k, sm in enumerate(SMOOTH):
    tq = np.array(form[sm]["tau"]); lo_, md_, hi_ = map(np.array, form[sm]["dens_q"])
    a.fill_between(tq, lo_, hi_, color=fs.SERIES[k], alpha=0.18, lw=0)
    a.loglog(tq, np.maximum(md_, 1e-6), color=fs.SERIES[k], ls=fs.STYLES[k + 1], lw=1.1)
m_tr = gsmq.OlivineJF10(T=TRUTH["T"], P=TRUTH["P"], d=TRUTH["d"], ntau=300)     # same law as the data (bg_only)
band_tr = m_tr.tau_n < 10 * m_tr.tau_H                                          # absorption band (Maxwell mode off scale)
tb, db = fs.density_per_lntau(m_tr.tau_n[band_tr], m_tr.Delta_n[band_tr] / m_tr.C_u)
a.loglog(tb[1:-1], db[1:-1], color=fs.INK, lw=1.3, zorder=4)                   # drop half-weight quadrature end nodes
a.annotate("truth", (tb[len(tb) // 2], db[len(tb) // 2]), xytext=(-4, 6), textcoords="offset points",
           fontsize=8, color=fs.INK, ha="right", va="bottom")
a.set_ylim(1e-4, 2)
a.set(xlabel=r"relaxation time $\tau$ (s)", ylabel=r"$\Delta_n/C_u$ per $\ln\tau$",
      title="(b) recovered spectra (68%)")
a.text(np.sqrt(win[0] * win[1]), 0.97, "sensitivity\nwindow", transform=a.get_xaxis_transform(),
       ha="center", va="top", fontsize=8, color=fs.MUTED)
a = ax[2]
# highest-posterior-density regions enclosing 95 and 68 % of the 2-D posterior (gsmq.inversion.hpd_contour_levels);
# cells have equal measure in (T, ln d): T uniform, d log-spaced, prior uniform in T and in ln d
for pp, c_, ls_ in ((pS, fs.SERIES[0], "-"), (pT_, fs.SERIES[1], "--")):
    lv, pr = inv.hpd_contour_levels(pp, (0.95, 0.68))
    a.contour(Tg, dg * 1e3, pp, levels=lv, colors=[c_], linestyles=[ls_],
              linewidths=[0.6 if q_ > 0.9 else 1.4 for q_ in pr], alpha=0.9)
a.plot(TRUTH["T"], TRUTH["d"] * 1e3, "*", color=fs.INK, ms=8)
a.axhspan(1, 30, color=fs.BAND, zorder=0, lw=0)
a.set_yscale("log"); a.set(xlabel="T (K)", ylabel="grain size d (mm)", ylim=(0.3, 60), xlim=(1450, 1750),
                           title="(c) T–d ridge (68, 95%)")
a.plot([], [], color=fs.SERIES[0], label="seismic band"); a.plot([], [], color=fs.SERIES[1], ls="--", label="+ M$_2$")
a.plot([], [], color=fs.INK2, lw=1.4, label="68%"); a.plot([], [], color=fs.INK2, lw=0.6, label="95%")
a.legend(loc="upper left", fontsize=8, ncol=2, columnspacing=0.8, handlelength=1.8)
_v = 100 * m2_ridge_var                                    # same 2-significant-figure rounding as the macro \nIdMTwoRidgeVar
_vs = f"{_v:.{max(1 - int(np.floor(np.log10(_v))), 0)}f}"
a.text(0.97, 0.04, f"Q$^{{-1}}$(M$_2$) varies {_vs}%\nalong the ridge", transform=a.transAxes,
       ha="right", va="bottom", fontsize=8, color=fs.INK2)
a.text(1745, 1.08, "d prior", fontsize=8, color=fs.MUTED, ha="right", va="bottom")
fig.tight_layout(w_pad=1.0)
fig.savefig(ROOT / "build" / "fig_p1_inversion_identifiability.pdf")
fig.savefig(ROOT / "build" / "fig_p1_inversion_identifiability.png", dpi=150)
