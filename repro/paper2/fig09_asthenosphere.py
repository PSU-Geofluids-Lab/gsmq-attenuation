"""
Paper 2, Fig. 9 -- bulk attenuation in the asthenosphere: which bulk mechanism fits Durek & Ekstrom (1995)?

Durek & Ekstrom (1995, GRL 22:2309) inverted radial-mode, normal-mode and long-period surface-wave Q for Q_mu(r) and
Q_kappa(r) and found a bulk-to-shear dissipation ratio of ~30 per cent in the asthenosphere (abstract; no error bar).
We compare that ratio, in the band of the radial modes D&E95 used ([p2_asthenosphere].f_band), with two bulk mechanisms
at Paper 1's LVZ reference state (T = [tides].T, P = [jf10].P, d = [jf10].d):
  (a) adiabatic melting-freezing (gsmq.bulk_mechanisms.phase_change_bulk, parameters [p2_phase]) with reaction
      times 10^2-10^3 s; its strength is scaled by the volume fraction x of the layer that sits at its solidus;
  (b) melt squirt between tubules and grain-boundary films (gsmq.texture.melt_squirt_gsm, parameters [p2_texture]);
and Q_S from Paper 1's partially molten olivine model (gsmq.MushJF10, the Paper-1 material class).
Panels: (a) Q_K^-1(f) of the mechanisms and Q_S^-1(f); (b) the ratio Q_K^-1/Q_S^-1 with the observed ratio;
(c) the band-maximum ratio of melting-freezing against the reaction time, for x = 1, 0.1, 0.01.
Parameters: config/params.toml [p2_asthenosphere] (+ [p2_phase], [p2_texture], [real_data], [tides], [jf10]).
ILLUSTRATIVE. Output: build/p2_fig09_asthenosphere.{pdf,png,json}
"""
from __future__ import annotations
import json, pathlib, sys, tomllib, warnings
import numpy as np
from scipy.optimize import brentq
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402
from gsmq import texture  # noqa: E402
from gsmq.bulk_mechanisms import phase_change_bulk  # noqa: E402
import figstyle as fs  # noqa: E402

warnings.filterwarnings("ignore")
fs.apply()
CF = tomllib.loads((ROOT / "config" / "params.toml").read_text())
A, PH, TX, RD = CF["p2_asthenosphere"], CF["p2_phase"], CF["p2_texture"], CF["real_data"]
T, P, d = CF["tides"]["T"], CF["jf10"]["P"], CF["jf10"]["d"]
f = np.logspace(np.log10(A["f_range"][0]), np.log10(A["f_range"][1]), 300); w = 2 * np.pi * f
fb = np.array(A["f_band"]); inband = (f >= fb[0]) & (f <= fb[1]); fc = float(np.sqrt(fb[0] * fb[1]))
obs = A["obs_ratio"]; tol = A["ratio_tol"]
QK_obs = obs / RD["Q_QL6"]                          # implied Q_K^-1 level: ratio x Q_mu^-1 (QL6)


def QS_model(phi):
    return gsmq.MushJF10(phi=phi, T=T, P=P, d=d)


def phase(tau, x=1.0):
    return phase_change_bulk(PH["K_U"], PH["dv"], PH["dphi_dT"], PH["clapeyron"], tau, thermal="adiabatic", T=PH["T"],
                             alpha=PH["alpha_T"], rho=PH["rho"], c_p=PH["c_p"], dS=PH["dS"], fraction=x)


def squirt(phi, eta):
    gK, gG, _ = texture.melt_squirt_gsm(phi, TX["K_s"], TX["G_s"], TX["K_melt"], eta, TX["aspect_tubule"],
                                        TX["sigma_ln_aspect"], film_fraction=TX["film_fraction"],
                                        aspect_film=TX["aspect_film"])
    return gK, gG


def SQLS(phi, eta):
    """line style of a film-squirt case (same in panels a and b)"""
    if eta != max(A["eta_melt"]):
        return fs.STYLES[2]
    return fs.STYLES[A["phi_list"].index(phi)]


QS = {phi: QS_model(phi).Qinv(w) for phi in A["phi_list"]}
phi0 = A["phi_list"][0]
out = dict(QK_obs=QK_obs, obs_ratio=obs, f_band=fb.tolist(), f_centre=fc, state=dict(T=T, P=P, d=d),
           QS_band={f"{p:g}": [float(1 / QS[p][inband].max()), float(1 / QS[p][inband].min())] for p in QS})
fig, ax = plt.subplots(1, 3, figsize=(fs.WIDTH_2COL, 3.35))
for a in ax[:2]:
    a.axvspan(fb[0], fb[1], color=fs.BAND, lw=0, zorder=0)
# (a) spectra ----------------------------------------------------------------------------------------
a = ax[0]
a.loglog(f, QS[phi0], color=fs.INK2, lw=1.1, label=rf"$Q_S^{{-1}}$, Paper I ($\phi$ = {100 * phi0:g}%)")
ramp = fs.seq_ramp(len(A["tau_pc"]) + 1)[1:]
out["phase"] = {}
for k, tau in enumerate(A["tau_pc"]):
    q = phase(tau).Qinv(w)
    a.loglog(f, q, color=fs.SERIES[1], ls=fs.STYLES[k], lw=1.2,
             label=rf"melting–freezing, $\tau$ = {tau:g} s")
    r = q / QS[phi0]
    out["phase"][f"{tau:g}"] = dict(ratio_band=[float(r[inband].min()), float(r[inband].max())],
                                    QK_band=[float(q[inband].min()), float(q[inband].max())])
out["squirt"] = {}
for k, phi in enumerate(A["phi_list"]):
    for j, eta in enumerate(A["eta_melt"]):
        gK, gG = squirt(phi, eta)
        q = gK.Qinv(w); qs = gG.Qinv(w); r = q / QS[phi]
        if eta == max(A["eta_melt"]) or phi == max(A["phi_list"]):
            a.loglog(f, q, color=fs.SERIES[0], ls=SQLS(phi, eta), lw=1.2,
                     label=rf"film squirt, $\phi$ = {100 * phi:g}%, $\eta$ = {eta:g} Pa s")
        ic = int(np.argmin(abs(f - fc)))
        out["squirt"][f"phi{phi:g}_eta{eta:g}"] = dict(
            QK_peak=float(q.max()), f_peak=float(f[q.argmax()]), ratio_centre=float(r[ic]),
            ratio_band=[float(r[inband].min()), float(r[inband].max())],
            QS_squirt_share_centre=float(qs[ic] / QS[phi][ic]))
a.hlines(QK_obs, fb[0], fb[1], color=fs.INK, lw=2.2)
a.annotate("observed", (fb[0], QK_obs), xytext=(-3, 0), textcoords="offset points", fontsize=8, color=fs.INK2,
           va="center", ha="right")
a.set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$", ylim=(1e-5, 1), xlim=(f[0], f[-1]), title="(a) bulk and shear loss")
HANDLES, LABELS = a.get_legend_handles_labels()
# (b) ratio ------------------------------------------------------------------------------------------
a = ax[1]
for k, tau in enumerate(A["tau_pc"]):
    a.loglog(f, phase(tau).Qinv(w) / QS[phi0], color=fs.SERIES[1], ls=fs.STYLES[k], lw=1.2)
for k, phi in enumerate(A["phi_list"]):
    gK, _ = squirt(phi, max(A["eta_melt"]))
    a.loglog(f, gK.Qinv(w) / QS[phi], color=fs.SERIES[0], ls=SQLS(phi, max(A["eta_melt"])), lw=1.2)
gK, _ = squirt(max(A["phi_list"]), min(A["eta_melt"]))
a.loglog(f, gK.Qinv(w) / QS[max(A["phi_list"])], color=fs.SERIES[0], ls=SQLS(max(A["phi_list"]), min(A["eta_melt"])), lw=1.2)
a.fill_between(fb, obs / tol, obs * tol, color=fs.MUTED, alpha=0.35, lw=0)
a.hlines(obs, fb[0], fb[1], color=fs.INK, lw=1.4)
a.annotate("observed", (fb[0], obs), xytext=(-3, 0), textcoords="offset points", fontsize=8, color=fs.INK2,
           va="center", ha="right")   # Durek & Ekstrom (1995): named in the caption
a.text(1.2e-4, 40, "melting–freezing", fontsize=8, color=fs.SERIES[1], va="center")
a.text(1.2e-4, 6e-2, "film squirt", fontsize=8, color=fs.SERIES[0])   # above the squirt curves
a.set(xlabel="frequency (Hz)", ylabel=r"$Q_K^{-1}/Q_S^{-1}$", ylim=(1e-3, 1e2), xlim=(f[0], f[-1]),
      title="(b) bulk-to-shear ratio")
# (c) reaction-time window -----------------------------------------------------------------------------
a = ax[2]
taus = np.logspace(np.log10(A["tau_scan"][0]), np.log10(A["tau_scan"][1]), 400)
wb = 2 * np.pi * np.logspace(np.log10(fb[0]), np.log10(fb[1]), 25)
QSb = QS_model(phi0).Qinv(wb)
rmax = {}
# x is encoded by an orange light->dark ramp with solid lines and direct labels, so that the line styles of (a, b),
# which there encode the reaction time tau, are not reused for a different quantity
xramp = fs.seq_ramp(len(A["x_solidus"]), lo="#f29a68", hi="#8f2f0b")[::-1]     # darkest for the largest x
for k, x in enumerate(A["x_solidus"]):
    rm = np.array([np.max(phase(t, x).Qinv(wb) / QSb) for t in taus])
    rmax[x] = rm
    a.loglog(taus, rm, color=xramp[k], ls="-", lw=1.3)
    ip = int(np.argmax(rm))
    a.annotate(f"x = {x:g}", (taus[ip], rm[ip]), xytext=(4, 1), textcoords="offset points", fontsize=8,
               color=fs.INK2, ha="left", va="bottom")
a.axvspan(min(A["tau_pc"]), max(A["tau_pc"]), color=fs.BAND, lw=0, zorder=0)
a.fill_between(taus, obs / tol, obs * tol, color=fs.MUTED, alpha=0.35, lw=0)
a.axhline(obs, color=fs.INK, lw=1.0)
a.set(xlabel=r"reaction time $\tau$ (s)", ylabel=r"band maximum of $Q_K^{-1}/Q_S^{-1}$", ylim=(1e-3, 1e2),
      xlim=(taus[0], taus[-1]), title="(c) reaction-time window")
# admissible reaction times (x = 1): band-maximum ratio <= obs * tol
r1 = rmax[1.0]; ok = r1 <= obs * tol
lo = taus[:np.argmax(r1)][ok[:np.argmax(r1)]]; hi = taus[np.argmax(r1):][ok[np.argmax(r1):]]
out["phase_window_x1"] = dict(tau_short_max=float(lo.max()) if lo.size else None,
                              tau_long_min=float(hi.min()) if hi.size else None, ratio_peak=float(r1.max()))


def x_needed(tau, target):
    """Largest solidus volume fraction x with band-maximum ratio equal to `target`."""
    g = lambda lx: np.max(phase(tau, 10 ** lx).Qinv(wb) / QSb) - target  # noqa: E731
    try:
        return float(10 ** brentq(g, -6, 0))
    except ValueError:
        return 1.0


# the same criterion as the reaction-time window (band maximum <= obs x tol), and the central value for reference
out["x_max"] = {f"{t:g}": x_needed(t, obs * tol) for t in A["tau_pc"]}
out["x_max_central"] = {f"{t:g}": x_needed(t, obs) for t in A["tau_pc"]}


def phi_needed(eta):
    """Melt fraction at which the film-squirt ratio at the band centre equals the observed ratio."""
    wc = np.array([2 * np.pi * fc])
    g = lambda p: float(squirt(p, eta)[0].Qinv(wc)[0] / QS_model(p).Qinv(wc)[0]) - obs  # noqa: E731
    try:
        return float(brentq(g, 2e-3, 0.08, xtol=1e-5))
    except ValueError:
        return None


out["phi_needed"] = {f"{e:g}": phi_needed(e) for e in A["eta_melt"]}
fig.tight_layout(w_pad=0.8, rect=(0, 0.19, 1, 1))
fig.legend(HANDLES, LABELS, loc="lower center", ncol=3, fontsize=8, handlelength=2.6, columnspacing=1.2,
           bbox_to_anchor=(0.5, 0.0))
fig.savefig(ROOT / "build" / "p2_fig09_asthenosphere.pdf"); fig.savefig(ROOT / "build" / "p2_fig09_asthenosphere.png", dpi=200)
(ROOT / "build" / "p2_fig09_asthenosphere.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
