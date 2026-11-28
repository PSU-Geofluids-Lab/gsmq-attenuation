"""
Paper 1 -- inversion example 2 (real data): in-situ temperature of the upper-mantle LVZ (80-220 km)
from the radial shear attenuation of PREM (Q_mu = 80) and QL6 (Q_mu = 70), long-period band.

Forward model: OlivineJF10 (JF10 bg_only + Maxwell, exact GSM) at P = 4.7 GPa (150 km).
Data: ONE band-level Q_mu^-1 per model, compared with the model Q^-1 geometric-averaged over f_band,
log-sd sig_lnQ (ASSUMED: neither model reports uncertainties). Grain size log-uniform on d_prior_mm.
Outputs: T posterior (mean, sd, 5-95%), the (T, d) ridge, T at fixed d = 3/10 mm, and the
PREM-vs-QL6 difference. build/inversion_ql6_prem.json, build/fig_p1_inversion_ql6_prem.pdf
"""
from __future__ import annotations
import json, pathlib, sys, tomllib
import numpy as np
from scipy.optimize import brentq

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import gsmq  # noqa: E402
from gsmq import inversion as inv  # noqa: E402

C = tomllib.loads((ROOT / "config" / "params.toml").read_text())["real_data"]
f = np.logspace(np.log10(C["f_band"][0]), np.log10(C["f_band"][1]), C["n_f"])
w = 2 * np.pi * f
Tg = np.arange(*C["T_grid"])
dg = np.logspace(np.log10(C["d_prior_mm"][0] * 1e-3), np.log10(C["d_prior_mm"][1] * 1e-3), 25)

Qgrid = np.empty((dg.size, Tg.size, f.size))
for i, d in enumerate(dg):
    for j, T in enumerate(Tg):
        Qgrid[i, j] = gsmq.OlivineJF10(T=T, P=C["P"], d=d, ntau=100).Qinv(w)


def posterior(Qobs):
    # ONE datum: the radial model gives a single band-level Q, so compare it with the band-averaged
    # (geometric-mean) model Q^-1 and one sigma. (Copying Q to n_f frequencies with independent
    # errors would shrink the effective sigma by sqrt(n_f) and penalise the model's f^-alpha slope.)
    lnQmod = np.log(Qgrid).mean(axis=2)
    ll = -0.5 * ((lnQmod - np.log(1 / Qobs)) / C["sig_lnQ"]) ** 2
    g = inv.grid_posterior(ll, Tg, dg, None, normalize="marginal")     # gsmq.inversion
    lo, hi = float(np.interp(0.05, g["cdf"], Tg)), float(np.interp(0.95, g["cdf"], Tg))
    return dict(T_mean=g["T_mean"], T_sd=g["T_sd"], T_5=lo, T_95=hi,
                ridge_dT_dlnd=inv.ridge_line(ll, Tg, dg)[1]), g["p"], g["pT"]


def T_at(d, Qobs, fref=None):
    fref = np.sqrt(f[0] * f[-1]) if fref is None else fref
    return brentq(lambda T: gsmq.OlivineJF10(T=T, P=C["P"], d=d, ntau=100).Qinv(
        2 * np.pi * np.array([fref]))[0] - 1 / Qobs, 1300, 2100)


out = {}
figdata = {}
for name, Q in (("PREM", C["Q_PREM"]), ("QL6", C["Q_QL6"])):
    s, p, pT = posterior(Q)
    s.update({f"T_at_d{int(dm)}mm": T_at(dm * 1e-3, Q) for dm in (3, 10)})
    out[name] = s; figdata[name] = (p, pT)
# calibration sensitivity: JF10 bg_peak (different alpha, E, peak) at d = 5 mm
for name, Q in (("PREM", C["Q_PREM"]), ("QL6", C["Q_QL6"])):
    fref = np.sqrt(f[0] * f[-1])
    out[name]["T_at_d5mm_bg_only"] = T_at(5e-3, Q)
    out[name]["T_at_d5mm_bg_peak"] = brentq(lambda T: gsmq.OlivineJF10(T=T, P=C["P"], d=5e-3, fit="bg_peak", ntau=100).Qinv(
        2 * np.pi * np.array([fref]))[0] - 1 / Q, 1300, 2100)
out["config"] = C
out["note"] = ("In-situ temperatures; T prior truncated at the dry solidus (melt-free model). sig_lnQ is assumed. The spread is dominated by the grain-size "
               "prior (T-d ridge); absolute T is conditional on the JF10 calibration and dry, melt-free olivine.")
(ROOT / "build").mkdir(exist_ok=True)
(ROOT / "build" / "inversion_ql6_prem.json").write_text(json.dumps(out, indent=1))
np.savez(ROOT / "build" / "inversion_ql6_prem_post.npz", Tg=Tg, dg=dg,
         **{f"p_{k}": v[0] for k, v in figdata.items()}, **{f"pT_{k}": v[1] for k, v in figdata.items()})
print(json.dumps({k: v for k, v in out.items() if k != "config"}, indent=1))

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, col in (("PREM", "C0"), ("QL6", "C3")):
        p, pT = figdata[name]
        ax[0].plot(Tg, pT / pT.max(), color=col, label=f"{name} (Q={C['Q_'+name]:.0f})")
        ax[1].contour(Tg, dg * 1e3, p, levels=[0.14, 0.61], colors=col)
    ax[0].set(xlabel="in-situ T (K)", ylabel="posterior (norm.)", title="(a) LVZ temperature, d marginalised")
    ax[0].legend(fontsize=8)
    ax[1].set_yscale("log"); ax[1].set(xlabel="in-situ T (K)", ylabel="grain size (mm)",
                                       title="(b) T–d ridge (1σ, 2σ)")
    fig.tight_layout(); fig.savefig(ROOT / "build" / "fig_p1_inversion_ql6_prem.pdf")
except ImportError:
    pass
