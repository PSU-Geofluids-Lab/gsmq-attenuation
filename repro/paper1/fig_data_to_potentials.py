"""
Paper 1 -- fitting the potentials to data (main-text Fig. datafit; SYNTHETIC ONLY, known truth).

One material, two kinds of laboratory data, three fits (gsmq.fit, admissible by construction):
  (A) a creep-and-recovery record (stress control)          -> fit_stress_controlled: absolute moduli
  (B) Q^-1 at laboratory periods                             -> fit_frequency (Q only): Delta_n/C_u only
  (B') the same Q^-1 together with the storage modulus G'    -> fit_frequency(M_prime=...): absolute moduli
Truth: broadband olivine (gsmq.OlivineJF10) at the [p1_datafit] state of config/params.toml, inside the JF10
calibration. Each fit is propagated exactly to Q^-1(f), G'(f) and the creep compliance J(t); an ensemble
(parametric bootstrap x three smoothing weights) shows what noise and penalty weight move.

Outputs: build/fig_datafit.{pdf,png,json}, build/numbers_datafit.tex (macros \\nDf...).
Run (from the repository root):  python repro/paper1/fig_data_to_potentials.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import tomllib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "repro"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import figstyle as fs  # noqa: E402
from gsmq import examples as X  # noqa: E402
from gsmq import fit as F  # noqa: E402
from gsmq.readouts import creep_compliance  # noqa: E402

CFG = tomllib.loads((ROOT / "config" / "params.toml").read_text())["p1_datafit"]
TWO_PI = 2 * np.pi
OUT = ROOT / "build"


def latex_num(v, sig=2):
    if v == 0 or not math.isfinite(v):
        return str(v)
    e = math.floor(math.log10(abs(v)))
    if -2 <= e < 4:
        return f"{v:.{max(sig - 1 - e, 0)}f}"
    return f"{v / 10**e:.{sig - 1}f}\\times10^{{{e}}}"


def main():
    C = CFG
    creep = X.olivine_creep_recovery(T=C["T"], P=C["P"], d=C["d"], sigma0=C["sigma0"], t_hold=C["t_hold"],
                                     t_end=C["t_end"], noise_frac=C["noise_frac"], seed=C["seed_creep"])
    lab = X.olivine_Q_lab(T=C["T"], P=C["P"], d=C["d"], periods=np.logspace(np.log10(C["period_band"][0]),
                          np.log10(C["period_band"][1]), C["n_q"]), sig_lnQ=C["sig_lnQ"], sig_lnG=C["sig_lnG"],
                          seed=C["seed_q"])
    truth = creep["truth"]
    G_U = truth.C_u

    rA = F.fit_stress_controlled(creep["t"], creep["stress"], creep["strain"], noise=creep["noise"])
    rB = F.fit_frequency(lab["f"], lab["Qinv"], sigma_lnQ=C["sig_lnQ"])
    rC = F.fit_frequency(lab["f"], lab["Qinv"], M_prime=lab["M_prime"], sigma_lnQ=C["sig_lnQ"],
                         sigma_lnM=C["sig_lnG"])

    f = np.logspace(-7, 2, 181)
    t = np.logspace(-2, 8, 161)
    w = TWO_PI * f
    q_true, Gp_true, J_true = truth.Qinv(w), truth.M_prime(w), creep_compliance(truth, t)
    ens = {}
    for key, r in (("A", rA), ("B", rB)):
        ens[key] = r.ensemble_readouts(f=f, t=t, n_boot=C["n_boot"], seed=7)

    # ---- numbers
    def ratio_at(r, ff):
        return float(r.model.Qinv(TWO_PI * ff)[0] / truth.Qinv(TWO_PI * ff)[0])

    def J_ratio(r, tt, normalised):
        Jr = creep_compliance(r.model, np.array([tt]))[0]
        Jt = creep_compliance(truth, np.array([tt]))[0]
        return float(Jr / (Jt * G_U) if normalised else Jr / Jt)

    loA, hiA = rA.window
    fin = np.logspace(np.log10(1 / (TWO_PI * hiA)) + 0.5, np.log10(1 / (TWO_PI * loA)) - 1.0, 25)
    inA = float(np.max(np.abs(rA.model.Qinv(TWO_PI * fin) / truth.Qinv(TWO_PI * fin) - 1)))
    loB, hiB = rB.window
    fin_b = np.logspace(np.log10(1 / (TWO_PI * hiB)), np.log10(1 / (TWO_PI * loB)), 25)
    inB = float(np.max(np.abs(rB.model.Qinv(TWO_PI * fin_b) / truth.Qinv(TWO_PI * fin_b) - 1)))
    fl, fh = C["f_pred"]
    td, ty = C["t_pred"]
    eta_true = float(np.sum(truth.Delta_n * truth.tau_n))
    eta_A = float(np.sum(rA.model.Delta_n * rA.model.tau_n)) if rA.model.C_relax == 0 else float("inf")
    num = dict(
        T=C["T"], P_GPa=C["P"] / 1e9, d_um=C["d"] * 1e6, sigma_MPa=C["sigma0"] / 1e6, t_hold=C["t_hold"],
        t_end=C["t_end"], noise_pct=100 * C["noise_frac"], n_t=int(creep["t"].size),
        chi2_A=rA.chi2_red, GU_true_GPa=G_U / 1e9, GU_A_GPa=rA.model.C_u / 1e9,
        GU_A_err_pct=100 * abs(rA.model.C_u / G_U - 1), win_A_tau=[loA, hiA],
        win_A_f=[1 / (TWO_PI * hiA), 1 / (TWO_PI * loA)], Q_in_A_maxerr_pct=100 * inA,
        n_q=int(lab["f"].size), per_lo=C["period_band"][0], per_hi=C["period_band"][1],
        sig_lnQ_pct=100 * C["sig_lnQ"], sig_lnG_pct=100 * C["sig_lnG"], Q_in_B_maxerr_pct=100 * inB,
        GU_C_err_pct=100 * abs(rC.model.C_u / G_U - 1), GU_C_GPa=rC.model.C_u / 1e9,
        Qratio_A_lo=ratio_at(rA, fl), Qratio_B_lo=ratio_at(rB, fl), Qratio_A_hi=ratio_at(rA, fh),
        Qratio_B_hi=ratio_at(rB, fh),
        Jratio_A_day=J_ratio(rA, td, False), Jratio_B_day=J_ratio(rB, td, True),
        Jratio_A_yr=J_ratio(rA, ty, False), Jratio_B_yr=J_ratio(rB, ty, True),
        eta_true=eta_true, eta_A=eta_A, eta_ratio_A=eta_A / eta_true, tauM_true=eta_true / G_U,
        lam_A=rA.smooth, lam_B=rB.smooth, chi2_B=rB.chi2_red, modes_A=int(rA.model.tau_n.size),
        modes_B=int(rB.model.tau_n.size),
    )
    (OUT / "fig_datafit.json").write_text(json.dumps(num, indent=1))

    M = {
        "DfT": (num["T"], None, "temperature [K]"), "DfP": (num["P_GPa"], 2, "pressure [GPa]"),
        "DfD": (num["d_um"], None, "grain size [um]"), "DfSig": (num["sigma_MPa"], 2, "creep stress [MPa]"),
        "DfThold": (num["t_hold"], None, "hold time [s]"), "DfTend": (num["t_end"], None, "record length [s]"),
        "DfNoisePct": (num["noise_pct"], 1, "strain noise, per cent of elastic strain"),
        "DfNt": (num["n_t"], None, "samples in the creep record"),
        "DfChiA": (num["chi2_A"], 2, "creep fit chi^2 per datum"),
        "DfGuTrue": (num["GU_true_GPa"], 3, "true G_U [GPa]"),
        "DfGuErrA": (num["GU_A_err_pct"], 1, "|G_U fit/true - 1| from the creep record [%]"),
        "DfWinAfLo": (num["win_A_f"][0], 2, "creep window, low f [Hz]"),
        "DfWinAfHi": (num["win_A_f"][1], 2, "creep window, high f [Hz]"),
        "DfQinA": (num["Q_in_A_maxerr_pct"], 2, "max |Q ratio - 1| inside the creep window [%]"),
        "DfNq": (num["n_q"], None, "number of Q^-1 data"),
        "DfPerLo": (num["per_lo"], None, "shortest period [s]"), "DfPerHi": (num["per_hi"], None, "longest period [s]"),
        "DfSigQ": (num["sig_lnQ_pct"], None, "noise in ln Q^-1 [%]"), "DfSigG": (num["sig_lnG_pct"], None, "noise in ln G' [%]"),
        "DfQinB": (num["Q_in_B_maxerr_pct"], 2, "max |Q ratio - 1| inside the Q window, Q-only fit [%]"),
        "DfGuErrC": (num["GU_C_err_pct"], 2, "|G_U fit/true - 1| from Q^-1 and G' [%]"),
        "DfQloA": (num["Qratio_A_lo"], 2, "Q^-1 fit/true at f_pred[0], creep fit"),
        "DfQloB": (num["Qratio_B_lo"], 2, "Q^-1 fit/true at f_pred[0], Q-only fit"),
        "DfQhiA": (num["Qratio_A_hi"], 2, "Q^-1 fit/true at f_pred[1], creep fit"),
        "DfQhiB": (num["Qratio_B_hi"], 2, "Q^-1 fit/true at f_pred[1], Q-only fit"),
        "DfJdayA": (num["Jratio_A_day"], 2, "J(1 day) fit/true, creep fit"),
        "DfJdayB": (num["Jratio_B_day"], 2, "J(1 day) C_u fit / J G_U true, Q-only fit"),
        "DfJyrA": (num["Jratio_A_yr"], 2, "J(1 yr) fit/true, creep fit"),
        "DfJyrB": (num["Jratio_B_yr"], 2, "J(1 yr) C_u fit / J G_U true, Q-only fit"),
        "DfEtaTrue": (num["eta_true"], 2, "true steady viscosity [Pa s]"),
        "DfEtaRatioA": (num["eta_ratio_A"], 2, "steady viscosity fit/true, creep fit"),
        "DfTauMTrue": (num["tauM_true"], 2, "true Maxwell time [s]"),
        "DfFlo": (fl, None, "low read-out frequency [Hz]"), "DfFhi": (fh, None, "high read-out frequency [Hz]"),
    }
    lines = ["% AUTO-GENERATED by repro/paper1/fig_data_to_potentials.py -- do not edit.\n"]
    for k, (v, sig, note) in M.items():
        if sig is None:
            v = float(v)
            lx = f"{int(round(v))}" if abs(v - round(v)) < 1e-9 and abs(v) < 1e6 else latex_num(v, 2)
            if v < 1 and v > 0:
                lx = latex_num(v, 1)
        else:
            lx = latex_num(float(v), sig)
        lines.append(f"\\newcommand{{\\n{k}}}{{\\ensuremath{{{lx}}}}}  % {note}\n")
    (OUT / "numbers_datafit.tex").write_text("".join(lines))

    # ---- figure
    fs.apply()
    cA, cB, cC = fs.SERIES[0], fs.SERIES[1], fs.SERIES[2]
    fig, ax = plt.subplots(2, 2, figsize=(fs.WIDTH_2COL, 0.66 * fs.WIDTH_2COL))
    a, b, c, d = ax.ravel()

    # (a) the record
    tt, ee, ef = creep["t"], creep["strain"], rA.data["fitted"]
    a.plot(tt, ee * 1e6, ".", color=fs.MUTED, ms=1.6, label="record (noise %.1f%%\nof elastic)" % num["noise_pct"])
    a.plot(tt, ef * 1e6, "-", color=cA, lw=1.2, label="fitted GSM (A)")
    a.set_xlabel("time $t$ (s)")
    a.set_ylabel(r"strain ($10^{-6}$)")
    a.set_title("(a) creep and recovery record", loc="left")
    a.legend(loc="lower left", bbox_to_anchor=(0.04, 0.02))
    ins = a.inset_axes([0.60, 0.42, 0.37, 0.30])
    ins.plot(tt, (ee - ef) * 1e6, ".", color=fs.MUTED, ms=1.0)
    ins.axhline(0, color=fs.INK2, lw=0.6)
    ins.set_title(r"residual ($10^{-6}$)", fontsize=8, loc="left", fontweight="normal")
    ins.tick_params(labelsize=8)
    ins.grid(False)

    # (b) spectra, cumulative relaxed fraction
    def cum(m, norm):
        o = np.argsort(m.tau_n)
        return m.tau_n[o], np.cumsum(m.Delta_n[o]) / norm

    for (m, norm, col, ls, lab_) in ((truth, G_U, fs.INK, "-", "truth"), (rA.model, rA.model.C_u, cA, "--", "(A) creep record"),
                                     (rB.model, 1.0, cB, "-.", r"(B) $Q^{-1}$ only"),
                                     (rC.model, rC.model.C_u, cC, ":", r"(B$'$) $Q^{-1}$ and $G'$")):
        x, y = cum(m, norm)
        x, y = np.append(x, 1e8), np.append(y, y[-1])     # flat beyond the slowest mode
        b.step(x, y, where="post", color=col, ls=ls, lw=1.3, label=lab_)
    b.axvspan(loA, hiA, color=cA, alpha=0.08, lw=0)
    b.axvspan(loB, hiB, color=cB, alpha=0.10, lw=0)
    b.set_xscale("log")
    b.set_xlim(1e-3, 1e8)
    b.set_ylim(0, 1.02)
    b.set_xlabel(r"relaxation time $\tau$ (s)")
    b.set_ylabel(r"$\sum_{\tau_n\leq\tau}\Delta_n/C_u$")
    b.set_title("(b) relaxation spectrum (cumulative)", loc="left")
    b.legend(loc="upper left")

    # (c) Q^-1(f)
    c.fill_between(f, ens["A"]["Qinv"][0], ens["A"]["Qinv"][2], color=cA, alpha=0.25, lw=0)
    c.fill_between(f, ens["B"]["Qinv"][0], ens["B"]["Qinv"][2], color=cB, alpha=0.25, lw=0)
    c.loglog(f, q_true, "-", color=fs.INK, lw=1.2, label="truth")
    c.loglog(f, rA.model.Qinv(w), "--", color=cA, lw=1.3, label="(A) from the creep record")
    c.loglog(f, rB.model.Qinv(w), "-.", color=cB, lw=1.3, label=r"(B) from $Q^{-1}$ only")
    c.loglog(lab["f"], lab["Qinv"], "o", mfc="none", mec=fs.INK, ms=3.2, mew=0.8, label=r"$Q^{-1}$ data")
    c.axvspan(*num["win_A_f"], color=cA, alpha=0.08, lw=0)
    c.axvspan(1 / (TWO_PI * hiB), 1 / (TWO_PI * loB), color=cB, alpha=0.10, lw=0)
    c.set_ylim(1e-3, 300)                            # headroom: the legend sits above the curves
    c.set_xlim(f[0], f[-1])
    c.set_xlabel("frequency $f$ (Hz)")
    c.set_ylabel(r"$Q^{-1}$")
    c.set_title(r"(c) attenuation predicted by each fit", loc="left")
    c.legend(loc="upper right")

    # (d) creep compliance, normalised by G_U (by C_u for the Q-only fit)
    d.fill_between(t, ens["A"]["J"][0] * rA.model.C_u, ens["A"]["J"][2] * rA.model.C_u, color=cA, alpha=0.25, lw=0)
    d.fill_between(t, ens["B"]["J"][0], ens["B"]["J"][2], color=cB, alpha=0.25, lw=0)
    d.loglog(t, J_true * G_U, "-", color=fs.INK, lw=1.2, label="truth")
    d.loglog(t, creep_compliance(rA.model, t) * rA.model.C_u, "--", color=cA, lw=1.3, label="(A)")
    d.loglog(t, creep_compliance(rB.model, t), "-.", color=cB, lw=1.3, label="(B), $J\\,C_u$")
    d.axvspan(loA, hiA, color=cA, alpha=0.08, lw=0)
    d.axvline(td, color=fs.MUTED, lw=0.6, ls=":")
    d.axvline(ty, color=fs.MUTED, lw=0.6, ls=":")
    d.text(td, 0.97, " 1 day", transform=d.get_xaxis_transform(), fontsize=8, color=fs.MUTED, va="top")
    d.text(ty, 0.97, "1 yr ", transform=d.get_xaxis_transform(), fontsize=8, color=fs.MUTED, va="top", ha="right")
    d.set_xlim(t[0], t[-1])
    d.set_xlabel("time after a stress step $t$ (s)")
    d.set_ylabel(r"creep compliance $J(t)\,G_U$")
    d.set_title("(d) creep predicted by each fit", loc="left")
    d.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT / "fig_datafit.pdf")
    fig.savefig(OUT / "fig_datafit.png", dpi=200)
    print(json.dumps(num, indent=1))
    print("".join(lines))


if __name__ == "__main__":
    main()
