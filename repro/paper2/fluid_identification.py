"""
Paper 2, SI figure -- identifying the pore fluid from bulk attenuation when the fluid, the permeability, the drainage
length and the frame are all unknown (the engineering question raised for Paper I, Fig. 10).

Synthetic Q_K^-1(f) and K'(f) from the exact drained slab (gsmq.fluid_id, same model as Paper I Fig. 10), fitted
with wide priors by adaptive importance sampling. Four cases: water with Q_K^-1 only; water with Q_K^-1 and K';
water with both plus porosity and frame modulus from logs; CO2 with Q_K^-1 and K', without and with logs.
  (a) Q_K^-1 data and the posterior predictive (median, 16-84 per cent) for water and CO2 (case Q + K');
  (b) K'(f) data and the posterior predictive;
  (c) posterior of the fluid bulk modulus K_f for the four cases, with the true values;
  (d) posterior of log10(kappa) and of log10 of the diffusion time L^2/D, each relative to its true value (water,
      Q + K'): the time is fixed by the data, the permeability is not.
Config: [p2_fluid_id] in config/params.toml.
Output: build/p2_figS_fluid_id.{pdf,png}, build/p2_fluid_id.json, build/numbers_p2_fluid_id.tex
"""
from __future__ import annotations

import json
import pathlib
import sys
import tomllib

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq import fluid_id as F  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
C = tomllib.loads((ROOT / "config" / "params.toml").read_text())["p2_fluid_id"]
OUT = ROOT / "build"


def priors(logs=False):
    p = dict(K_dry=("u", *C["prior_K_dry"]), K_s=("fixed", C["truth_H2O"]["K_s"]), phi=("u", *C["prior_phi"]),
             K_f=("logu", *C["prior_K_f"]), eta_f=("logu", *C["prior_eta_f"]), kappa=("logu", *C["prior_kappa"]),
             L=("logu", *C["prior_L"]))
    if logs:
        p["phi"] = ("norm", *C["logs_phi"], *C["prior_phi"])
        p["K_dry"] = ("norm", *C["logs_K_dry"], *C["prior_K_dry"])
    return p


def main():
    f = np.logspace(np.log10(C["f_band"][0]), np.log10(C["f_band"][1]), C["n_f"])
    data = {fl: F.synthetic_data(f, C[f"truth_{fl}"], C["sig_lnQ"], C["sig_K"], seed=C["seed_data"])
            for fl in ("H2O", "CO2")}
    cases = {"W_Q": ("H2O", False, False), "W_QK": ("H2O", True, False), "W_QK_logs": ("H2O", True, True),
             "C_QK": ("CO2", True, False), "C_QK_logs": ("CO2", True, True)}
    post = {}
    for name, (fl, use_K, logs) in cases.items():
        q, k = data[fl]
        kw = dict(K_obs=k, sig_K=C["sig_K"]) if use_K else {}
        post[name] = F.posterior(f, q, C["sig_lnQ"], priors(logs), n=C["n_samples"], n_iter=C["n_iter"],
                                 seed=C["seed_post"], **kw)
        print(f"{name}: ESS {post[name]['ess']:.0f}")

    # ---- summaries
    res = {"f": f.tolist(), "cases": {}}
    for name, (fl, _, _) in cases.items():
        s, w = post[name]["samples"], post[name]["weights"]
        tr = C[f"truth_{fl}"]
        tauD = F.diffusion_time(*[s[n] for n in F.NAMES]); tauD_t = float(F.diffusion_time(*[tr[n] for n in F.NAMES]))
        res["cases"][name] = dict(
            fluid=fl, ess=post[name]["ess"],
            K_f_q=(F.wquantile(s["K_f"], w, [0.025, 0.16, 0.5, 0.84, 0.975]) / 1e9).tolist(),
            P_Kf_gt_1GPa=float(np.sum(w[s["K_f"] > 1e9])),
            log_kappa_q=np.log10(F.wquantile(s["kappa"], w, [0.16, 0.5, 0.84])).tolist(),
            log_tauD_rel_q=np.log10(F.wquantile(tauD, w, [0.16, 0.5, 0.84]) / tauD_t).tolist(),
            log_tauD_true=float(np.log10(tauD_t)))
    (OUT / "p2_fluid_id.json").write_text(json.dumps(res, indent=1))

    r = res["cases"]
    def w68(qs):
        return qs[2] - qs[0]
    M = {
        "FidFlo": (C["f_band"][0], "low end of the data band [Hz]"), "FidFhi": (C["f_band"][1], "high end [Hz]"),
        "FidNf": (C["n_f"], "number of frequencies"), "FidSigQ": (100 * C["sig_lnQ"], "noise in ln Q_K^-1 [%]"),
        "FidSigK": (100 * C["sig_K"], "noise in K' [%]"),
        "FidKfTrueW": (C["truth_H2O"]["K_f"] / 1e9, "true K_f, water [GPa]"),
        "FidKfTrueC": (C["truth_CO2"]["K_f"] / 1e9, "true K_f, CO2 [GPa]"),
        "FidKappaLo": (np.log10(C["prior_kappa"][0]), "prior log10 kappa low"),
        "FidKappaHi": (np.log10(C["prior_kappa"][1]), "prior log10 kappa high"),
        "FidLlo": (C["prior_L"][0], "prior L low [m]"), "FidLhi": (C["prior_L"][1], "prior L high [m]"),
        "FidKfLoQ": (r["W_Q"]["K_f_q"][1], "K_f 16th pct, water, Q only [GPa]"),
        "FidKfHiQ": (r["W_Q"]["K_f_q"][3], "K_f 84th pct, water, Q only [GPa]"),
        "FidKfLoQK": (r["W_QK"]["K_f_q"][1], "K_f 16th pct, water, Q+K [GPa]"),
        "FidKfHiQK": (r["W_QK"]["K_f_q"][3], "K_f 84th pct, water, Q+K [GPa]"),
        "FidKfLoLogs": (r["W_QK_logs"]["K_f_q"][1], "K_f 16th pct, water, Q+K+logs [GPa]"),
        "FidKfHiLogs": (r["W_QK_logs"]["K_f_q"][3], "K_f 84th pct, water, Q+K+logs [GPa]"),
        "FidKfLoC": (r["C_QK"]["K_f_q"][1], "K_f 16th pct, CO2, Q+K [GPa]"),
        "FidKfHiC": (r["C_QK"]["K_f_q"][3], "K_f 84th pct, CO2, Q+K [GPa]"),
        "FidKfLoClogs": (r["C_QK_logs"]["K_f_q"][1], "K_f 16th pct, CO2, Q+K+logs [GPa]"),
        "FidKfHiClogs": (r["C_QK_logs"]["K_f_q"][3], "K_f 84th pct, CO2, Q+K+logs [GPa]"),
        "FidPwaterClogs": (r["C_QK_logs"]["P_Kf_gt_1GPa"], "P(K_f > 1 GPa), CO2 truth, Q+K+logs"),
        "FidPwaterW": (r["W_QK"]["P_Kf_gt_1GPa"], "P(K_f > 1 GPa), water truth, Q+K"),
        "FidPwaterC": (r["C_QK"]["P_Kf_gt_1GPa"], "P(K_f > 1 GPa), CO2 truth, Q+K"),
        "FidKappaW": (w68(r["W_QK"]["log_kappa_q"]), "68% width of log10 kappa, water Q+K [decades]"),
        "FidTauW": (w68(r["W_QK"]["log_tauD_rel_q"]), "68% width of log10 L^2/D, water Q+K [decades]"),
        "FidEssMin": (min(c["ess"] for c in r.values()), "smallest effective sample size"),
    }

    def fmt(v):
        v = float(v)
        if 0 < abs(v) < 1e-3:
            return r"<10^{-3}"
        if abs(v) >= 100 or v == int(v):
            return f"{v:.0f}"
        if abs(v) >= 1:
            return f"{v:.1f}"
        return f"{v:.2g}"
    lines = ["% AUTO-GENERATED by repro/paper2/fluid_identification.py -- do not edit."]
    lines += [rf"\newcommand{{\p{k}}}{{\ensuremath{{{fmt(v)}}}}}  % {d}" for k, (v, d) in M.items()]
    (OUT / "numbers_p2_fluid_id.tex").write_text("\n".join(lines) + "\n")

    # ---- figure
    fd = np.logspace(-4, 2, 300)
    fig, ax = plt.subplots(1, 4, figsize=(fs.WIDTH_2COL, 2.6), gridspec_kw=dict(wspace=0.6))
    rng = np.random.default_rng(11)
    for k, (fl, lab, mk) in enumerate((("H2O", "H$_2$O", "o"), ("CO2", "CO$_2$", "s"))):
        name = "W_QK" if fl == "H2O" else "C_QK"
        s, w = post[name]["samples"], post[name]["weights"]
        idx = rng.choice(w.size, size=400, p=w)
        Km = F.slab_modulus(fd, *[s[n][idx] for n in F.NAMES])
        qm, km = Km.imag / Km.real, Km.real / 1e9
        for a, arr in ((ax[0], qm), (ax[1], km)):
            lo, md, hi = np.percentile(arr, [16, 50, 84], axis=0)
            a.fill_between(fd, lo, hi, color=fs.SERIES[k], alpha=0.25, lw=0)
            a.plot(fd, md, color=fs.SERIES[k], ls=fs.STYLES[k], lw=1.2, label=lab)
        q, kk = data[fl]
        ax[0].plot(f, q, mk, color=fs.SERIES[k], ms=3, mfc="white", mew=0.8)
        ax[1].plot(f, kk / 1e9, mk, color=fs.SERIES[k], ms=3, mfc="white", mew=0.8)
    ax[0].set(xscale="log", yscale="log", xlabel="frequency (Hz)", ylabel=r"$Q_K^{-1}$", title="(a) bulk attenuation",
              ylim=(1e-3, 1), xlim=(5e-4, 20), xticks=[1e-3, 1e-1, 1e1])
    ax[1].set(xscale="log", xlabel="frequency (Hz)", ylabel=r"$K'$ (GPa)", title="(b) bulk modulus", xlim=(5e-4, 20),
              xticks=[1e-3, 1e-1, 1e1])
    ax[0].legend(loc="lower center", fontsize=8)
    bins = np.linspace(np.log10(C["prior_K_f"][0]), np.log10(C["prior_K_f"][1]), 70)
    cen = 0.5 * (bins[1:] + bins[:-1])
    for k, (name, lab) in enumerate((("W_Q", r"H$_2$O, $Q_K^{-1}$"), ("W_QK", r"H$_2$O, $Q_K^{-1}+K'$"),
                                     ("W_QK_logs", "H$_2$O, + logs"), ("C_QK", r"CO$_2$, $Q_K^{-1}+K'$"),
                                     ("C_QK_logs", "CO$_2$, + logs"))):
        s, w = post[name]["samples"], post[name]["weights"]
        h, _ = np.histogram(np.log10(s["K_f"]), bins=bins, weights=w, density=True)
        co2 = name.startswith("C_")
        col = (fs.SERIES[1] if name == "C_QK" else "#9c3d12") if co2 else fs.seq_ramp(4)[k + 1]
        ax[2].plot(10 ** cen / 1e9, h / h.max(), color=col, ls=fs.STYLES[1] if co2 else fs.STYLES[0], lw=1.2, label=lab)
    for fl, col in (("H2O", fs.SERIES[0]), ("CO2", fs.SERIES[1])):
        ax[2].axvline(C[f"truth_{fl}"]["K_f"] / 1e9, color=col, lw=0.8, ls=":")
    ax[2].set(xscale="log", xlabel=r"fluid bulk modulus $K_f$ (GPa)", ylabel="posterior (scaled)",
              title=r"(c) fluid", xlim=(0.02, 3), ylim=(0, 2.1), xticks=[0.03, 0.1, 0.3, 1, 3], xticklabels=["0.03", "0.1", "0.3", "1", "3"])
    ax[2].legend(loc="upper left", fontsize=8, handlelength=1.4, ncol=1, borderaxespad=0.2, frameon=True,
                 framealpha=1, edgecolor="none")
    s, w = post["W_QK"]["samples"], post["W_QK"]["weights"]
    tr = C["truth_H2O"]
    tauD = F.diffusion_time(*[s[n] for n in F.NAMES]); tauD_t = F.diffusion_time(*[tr[n] for n in F.NAMES])
    b2 = np.linspace(-3, 3, 61); c2 = 0.5 * (b2[1:] + b2[:-1])
    for k, (x, lab) in enumerate(((np.log10(s["kappa"] / tr["kappa"]), r"permeability $\kappa$"),
                                  (np.log10(tauD / tauD_t), r"diffusion time $L^2/D$"))):
        h, _ = np.histogram(x, bins=b2, weights=w, density=True)
        ax[3].plot(c2, h / h.max(), color=fs.SERIES[k + 2], ls=fs.STYLES[k], lw=1.2, label=lab)
    ax[3].axvline(0, color=fs.MUTED, lw=0.7, ls=":")
    ax[3].set(xlabel=r"$\log_{10}$(value / true)", ylabel="posterior (scaled)", title=r"(d) what H$_2$O data fix",
              ylim=(0, 1.6))
    ax[3].legend(loc="upper left", fontsize=8, handlelength=1.4, borderaxespad=0.2)
    fig.savefig(OUT / "p2_figS_fluid_id.pdf", bbox_inches="tight"); fig.savefig(OUT / "p2_figS_fluid_id.png", dpi=150,
                                                                                 bbox_inches="tight")
    print(json.dumps({k: {kk: v[kk] for kk in ("K_f_q", "P_Kf_gt_1GPa", "log_kappa_q", "log_tauD_rel_q", "ess")}
                      for k, v in res["cases"].items()}, indent=1))


if __name__ == "__main__":
    main()
