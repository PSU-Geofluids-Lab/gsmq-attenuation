"""
Paper 1 SI, Section D (nonlinear models): composite olivine creep with grain-size evolution
(gsmq.composite.CompositeCreepGSM) -- worked example, checks and figure.

Outputs
    build/p1_si_composite.tex          LaTeX macros \\nCC... (every number quoted in the SI subsection)
    build/p1_si_composite.json         the same values with notes
    build/p1_si_composite_log.txt      one line per check
    build/p1_si_composite.{pdf,png}    four-panel figure (Q^-1(f) at three biases, mechanism partition,
                                       deformation-mechanism map with the wattmeter grain size, time scales vs bias)
Run (from the repository root):  python repro/paper1/si_composite.py        (about 1 min)
The figure function is reused by demos/25_composite_creep.py. Parameters: config/params.toml [composite].
"""
from __future__ import annotations
import json, math, pathlib, sys, time, warnings
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from scipy.optimize import brentq                                   # noqa: E402
from gsmq.composite import CompositeCreepGSM, calibrate_lambda_w, load_composite_params  # noqa: E402
from gsmq.core import GSMModel                                      # noqa: E402
from gsmq.materials import OlivineJF10                              # noqa: E402

BUILD = ROOT / "build"
C = load_composite_params()
YR = 365.25 * 86400.0
P_M2 = 12.42 * 3600.0
FREQS = {"Seis": 1.0, "Tide": 1.0 / P_M2, "Yr": 1.0 / YR, "Dec": 1.0 / (10 * YR)}
BIAS_TAGS = ["A", "B", "C"]
NAMES = {"band": "JF10 band", "dislocation": "back-stress mode", "dashpot_diff": "diffusion-creep dashpot",
         "dashpot_gbs": "disGBS dashpot", "dashpot_dis": "glide dashpot"}
warnings.simplefilter("ignore")


# ------------------------------------------------------------------ formatting
def sci(v, sig=2):
    v = float(v)
    if v == 0:
        return "0"
    if 1e-3 <= abs(v) < 1e4:
        return f"{float(f'{v:.{sig}g}'):g}"
    e = math.floor(math.log10(abs(v)))
    m = f"{v / 10 ** e:.{sig}g}"
    if m == "10":
        m, e = "1", e + 1
    return f"10^{{{e}}}" if m == "1" else f"{m}\\times10^{{{e}}}"


def resid(v):
    v = abs(float(v))
    if v == 0:
        return "0"
    e = math.floor(math.log10(v))
    m = math.ceil(v / 10 ** e - 1e-9)
    if m >= 10:
        m, e = 1, e + 1
    return f"10^{{{e}}}" if m == 1 else f"{m}\\times10^{{{e}}}"


NUMS, LOG = {}, []


def put(name, latex, value, note):
    assert name.isalpha(), name
    if name in NUMS:
        raise ValueError(f"duplicate macro {name}")
    NUMS[name] = dict(latex=latex, value=value, note=note)


def num(name, value, note, sig=2):
    put(name, sci(value, sig), float(value), note)


def txt(name, s, note):
    put(name, s, s, note)


def chk(name, value, note, limit):
    ok = abs(value) <= limit
    put(name, resid(value), float(value), note)
    LOG.append(f"{'PASS' if ok else 'FAIL'}  {name:<18s} {value:.3e}  (limit {limit:g})  {note}")
    if not ok:
        raise AssertionError(f"check {name} failed: {value} > {limit}")


# ------------------------------------------------------------------ computation
def compute(fast=False):
    m = CompositeCreepGSM()
    res = dict(biases=list(C["bias_list"]))
    f = np.logspace(np.log10(C["f_range"][0]), np.log10(C["f_range"][1]), 121 if fast else 241)
    w = 2 * np.pi * f
    res["f"] = f
    res["hyb"] = []
    for b in C["bias_list"]:
        h = m.hybrid_gsm(b)
        jf_full = OlivineJF10(T=m.T, P=m.P, d=h.steady["d"], fit=C["jf10_fit"], ntau=150)
        res["hyb"].append(dict(h=h, Q=h.Qinv(w), Qjf=jf_full.Qinv(w), part=m.loss_partition(h, w),
                               Qx=None))
        Jx = m.hybrid_compliance(h, w)
        res["hyb"][-1]["Qx"] = -Jx.imag / Jx.real
    # time scales vs bias
    sg = np.logspace(np.log10(0.1e6), np.log10(100e6), 25 if fast else 41)
    tau_dis, tau_d, tau_M, dss = [], [], [], []
    for s in sg:
        i = m.tangent_full(s)
        tau_dis.append(i["tau"][i["labels"].index("dislocation")])
        tau_d.append(i["tau_d"]); dss.append(i["steady"]["d"])
        Gu = OlivineJF10(T=m.T, P=m.P, d=i["steady"]["d"], ntau=20).G_U
        tau_M.append(i["eta_s"] / 3.0 / Gu)
    res.update(sg=sg, tau_dis=np.array(tau_dis), tau_d=np.array(tau_d), tau_M=np.array(tau_M), dss=np.array(dss))
    # deformation-mechanism map (frozen grain size, steady sigma_rho)
    nd, ns = (40, 40) if fast else (161, 161)            # fine grid: the regime boundaries are drawn as contours
    dg = np.logspace(-5, -1, nd); sgm = np.logspace(4, 8, ns)
    dom = np.full((ns, nd), np.nan)
    for j, d in enumerate(dg):
        fr = CompositeCreepGSM(d0=d, evolve_d=False)
        for i, s in enumerate(sgm):
            fdis = 0.0
            if s > fr.sigma_d(d) * 1.001:
                try:
                    fdis = fr.rates(s, fr._sr_ss(s, d), d)["f_dis"]
                except ValueError:
                    fdis = 0.0
            r = fr.rates(s, 0.5 * s, d)                      # f_diff, f_gbs do not depend on sigma_rho
            dom[i, j] = int(np.argmax([r["f_diff"], fdis, r["f_gbs"]]))
    sw = np.logspace(np.log10(0.05e6), 8, 40)
    dw = np.array([m.steady_state(s)["d"] for s in sw])
    res.update(dg=dg, sgm=sgm, dom=dom, sw=sw, dw=dw, model=m)
    return res


def figure(res, paths):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import figstyle as fs
    fs.apply()
    plt.rcParams.update({"axes.titleweight": "normal"})
    col, ls = fs.SERIES, fs.STYLES
    fig, ax = plt.subplots(2, 2, figsize=(0.95 * fs.SI_LINEWIDTH - 0.2, 128 * fs.MM))   # printed at 0.95\textwidth of the SI: 8 pt
    ax = ax.ravel()
    f = res["f"]
    # (a) Q^-1(f)
    a = ax[0]
    for k, (b, hb) in enumerate(zip(res["biases"], res["hyb"])):
        a.loglog(f, hb["Q"], color=col[k], ls=ls[k], label=f"{b/1e6:g} MPa, $d_{{ss}}$ = {hb['h'].steady['d']*1e3:.2g} mm")
    kb = 1
    a.loglog(f, res["hyb"][kb]["Qjf"], color=fs.MUTED, ls=":", lw=1.0, label="JF10 with its own Maxwell time")
    for fr_, t in ((1.0, "1 s"), (1 / P_M2, "M2"), (1 / YR, "1 yr")):
        a.axvline(fr_, color=fs.MUTED, lw=0.6, ls=(0, (1, 2)))
        a.text(fr_ * 1.25, 0.98, t, transform=a.get_xaxis_transform(), fontsize=8, color=fs.INK2, va="top")
    qtop = max(float(np.max(hb["Q"])) for hb in res["hyb"])          # cap at 3 unless a curve would be clipped
    a.set_ylim(1e-4, max(3.0, 1.2 * qtop)); a.set_xlim(f[0], f[-1])   # room below the curves for the legend
    a.set_xlabel("frequency (Hz)"); a.set_ylabel(r"$Q_\mu^{-1}$")
    a.legend(loc="lower left", fontsize=8)
    a.set_title("(a) hybrid tangent GSM, three tectonic biases", fontsize=8)
    # (b) partition at the middle bias
    a = ax[1]
    P = res["hyb"][kb]["part"]
    layers = [P["band"], P["dislocation"], P["dashpot_gbs"] + P["dashpot_diff"] + P["dashpot_dis"]]
    labs = ["JF10 band", "back-stress (dislocation) mode", "steady-creep dashpot"]
    a.stackplot(f, *layers, colors=[col[0], col[1], col[2]], alpha=0.85, labels=labs)
    a.set_xscale("log"); a.set_xlim(f[0], f[-1]); a.set_ylim(0, 1)
    a.set_xlabel("frequency (Hz)"); a.set_ylabel(r"share of $Q_\mu^{-1}$")
    a.axvline(1 / P_M2, color="k", lw=0.6, ls=(0, (1, 2)))
    a.legend(loc="center right", fontsize=8, frameon=True, framealpha=0.85, edgecolor="none")
    a.set_title(f"(b) loss partition at {res['biases'][kb]/1e6:g} MPa", fontsize=8)
    # (c) mechanism map
    a = ax[2]
    cmap = ListedColormap([col[2], col[1], col[3]])
    a.contourf(res["dg"] * 1e3, res["sgm"] / 1e6, res["dom"], levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap, alpha=0.55)
    a.contour(res["dg"] * 1e3, res["sgm"] / 1e6, res["dom"], levels=[0.5, 1.5], colors=[fs.INK2], linewidths=0.4)
    a.loglog(res["dw"] * 1e3, res["sw"] / 1e6, color="k", lw=1.6, label=r"wattmeter $d_{ss}(\sigma)$")
    m = res["model"]
    dd = res["dg"]
    a.loglog(dd * 1e3, m.sigma_d(dd) / 1e6, color=fs.INK2, ls="--", lw=0.9, label=r"glide threshold $\sigma_d$")
    a.set_xlim(dd[0] * 1e3, dd[-1] * 1e3); a.set_ylim(res["sgm"][0] / 1e6, res["sgm"][-1] / 1e6)
    a.set_xlabel("grain size $d$ (mm)"); a.set_ylabel(r"stress $\sigma$ (MPa)")
    for (x, y, t) in ((0.03, 3.0, "diffusion"), (20, 0.3, "disGBS"), (30, 50, "glide")):
        a.text(x, y, t, fontsize=8, color=fs.INK, ha="center", va="center")
    a.legend(loc="lower left", fontsize=8, borderaxespad=0.3)   # below the glide threshold
    a.set_title("(c) dominant steady mechanism (frozen $d$)", fontsize=8)
    a.grid(False)
    # (d) time scales vs bias
    a = ax[3]
    s = res["sg"] / 1e6
    a.loglog(s, res["tau_dis"], color=col[1], ls=ls[0], label=r"back-stress mode $\tau_{dis}$")
    a.loglog(s, res["tau_d"], color=col[4], ls=ls[1], label=r"grain-size mode $\tau_d$")
    a.loglog(s, res["tau_M"], color=col[2], ls=ls[2], label=r"Maxwell time $\eta_s/(3G_U)$")
    for per, t in ((1.0, "1 s"), (P_M2, "M2"), (YR, "1 yr"), (10 * YR, "10 yr")):
        a.axhline(per / (2 * np.pi), color=fs.MUTED, lw=0.6, ls=(0, (1, 2)))
        # 1 s and M2 labelled at the left edge above their lines, 1 yr there below its line; 10 yr at the right edge
        # above its line, where no curve crosses it
        up = t != "1 yr"
        right = t == "10 yr"
        x0 = s[-1] / 1.08 if right else s[0] * 1.08
        a.text(x0, per / (2 * np.pi) * (1.4 if up else 0.75), rf"$1/\omega$, {t}", fontsize=8, color=fs.INK2,
               ha="right" if right else "left", va="bottom" if up else "top")
    a.set_xlabel(r"bias $\sigma$ (MPa)"); a.set_ylabel("time (s)")
    a.set_xlim(s[0], s[-1]); a.set_ylim(1e-2, 1e17)
    a.legend(loc="upper right", fontsize=8)
    a.set_title("(d) tangent time scales vs bias", fontsize=8)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    for p in paths:
        fig.savefig(p)
    plt.close(fig)


# ------------------------------------------------------------------ numbers and checks
def numbers(res):
    m = res["model"]
    # parameters (all from params.toml [composite] / DISLOCATION_OLIVINE)
    num("nCCT", m.T, "temperature K", 4); num("nCCP", m.P / 1e9, "pressure GPa")
    num("nCCEU", m.E_U / 1e9, "E_U GPa", 3); num("nCCM", m.M / 1e9, "M GPa", 3)
    num("nCCDiffA", C["diff_A"], "HK03 dry diffusion A"); num("nCCDiffP", C["diff_p"], "p")
    num("nCCDiffQ", C["diff_Q"] / 1e3, "E kJ/mol", 3); num("nCCDiffV", C["diff_V"] * 1e6, "V cm3/mol")
    num("nCCGbsLogA", C["gbs_logA"], "log10 A Hansen"); num("nCCGbsN", C["gbs_n"], "n")
    num("nCCGbsP", C["gbs_p"], "p"); num("nCCGbsQ", C["gbs_Q"] / 1e3, "E kJ/mol", 3)
    num("nCCGbsV", C["gbs_V"] * 1e6, "V cm3/mol"); num("nCCDisV", C["dis_V"] * 1e6, "V dislocation cm3/mol")
    num("nCCKg", C["gg_Kg"], "K_g m^p/s"); num("nCCGgP", C["gg_p"], "growth exponent")
    num("nCCGgE", C["gg_E"] / 1e3, "E_g kJ/mol", 3); num("nCCGgV", C["gg_V"] * 1e6, "V_g cm3/mol")
    num("nCCcgb", C["c_gb"], "c_gb"); num("nCCgamma", C["gamma_gb"], "gamma J/m2")
    num("nCClam", C["lambda_w"], "lambda_w (config value, rounded calibration)", 3)
    num("nCCBiasA", C["bias_list"][0] / 1e6, "bias A MPa"); num("nCCBiasB", C["bias_list"][1] / 1e6, "bias B MPa")
    num("nCCBiasC", C["bias_list"][2] / 1e6, "bias C MPa")
    num("nCCFmin", C["f_range"][0], "fmin Hz"); num("nCCFmax", C["f_range"][1], "fmax Hz")
    num("nCCfSeis", FREQS["Seis"], "seismic evaluation frequency Hz"); num("nCCPerYr", 1, "period yr")
    num("nCCPerDec", 10, "period yr"); num("nCCPassLo", 1e-11, "passivity grid Hz"); num("nCCPassHi", 1e2, "Hz")
    num("nCCPMtwo", P_M2 / 3600, "M2 period h", 4)
    # steady states and Q table
    wq = {k: 2 * np.pi * v for k, v in FREQS.items()}
    for tag, b, hb in zip(BIAS_TAGS, C["bias_list"], res["hyb"]):
        h = hb["h"]; st = h.steady
        num(f"nCCd{tag}", st["d"] * 1e3, "steady grain size mm")
        num(f"nCCsr{tag}", 100 * (1 - st["sig_rho"] / b), "100(1 - sigma_rho/sigma) per cent")
        num(f"nCCfgbs{tag}", 100 * st["f_gbs"] / st["f"], "disGBS share of steady rate per cent")
        num(f"nCCfdis{tag}", 100 * st["f_dis"] / st["f"], "glide share of steady rate per cent")
        num(f"nCCfdiff{tag}", 100 * st["f_diff"] / st["f"], "diffusion share per cent")
        num(f"nCCedot{tag}", st["f"], "steady strain rate 1/s")
        info = h.tangent.tangent_info
        num(f"nCCtaudis{tag}", info["tau"][info["labels"].index("dislocation")], "tau_dis s")
        num(f"nCCdJE{tag}", info["dJ"][info["labels"].index("dislocation")] * m.E_U, "E_U dJ_dis")
        num(f"nCCtaud{tag}", info["tau_d"] / YR, "tau_d yr")
        num(f"nCCdJM{tag}", info["dJ"][info["labels"].index("dislocation")] * m.M, "M dJ_dis")
        num(f"nCCetas{tag}", info["eta_s"] / 3, "eta_s (shear) Pa s")
        num(f"nCCeta{tag}", info["eta"] / 3, "eta (shear) Pa s")
        for band, wv in wq.items():
            q = float(h.Qinv(np.array([wv]))[0])
            P = m.loss_partition(h, np.array([wv]))
            k = max(P, key=lambda z: P[z][0])
            num(f"nCCQ{tag}{band}", q, f"Q^-1 at {band}")
            txt(f"nCCDom{tag}{band}", NAMES[k], f"dominant loss at {band}")
            num(f"nCCSh{tag}{band}", round(100 * P[k][0]), f"share per cent at {band}", 2)
    # thresholds
    wM2 = 2 * np.pi / P_M2
    tdis = lambda s: (lambda i: i["tau"][i["labels"].index("dislocation")])(m.tangent_full(s))   # noqa: E731
    sM2 = math.exp(brentq(lambda x: math.log(tdis(math.exp(x)) * wM2), math.log(1e6), math.log(100e6), xtol=1e-6))
    num("nCCsigMtwo", sM2 / 1e6, "bias where w_M2 tau_dis = 1, MPa")
    s_hi = 100e6
    num("nCCsigHi", s_hi / 1e6, "largest bias evaluated MPa")
    num("nCCwtauHi", 2 * np.pi * tdis(s_hi), "1 Hz w tau_dis at the largest bias")
    def share_diff(x):
        h = m.hybrid_gsm(math.exp(x)); P = m.loss_partition(h, np.array([wM2]))
        return P["dislocation"][0] - P["band"][0]
    sx = math.exp(brentq(share_diff, math.log(0.3e6), math.log(10e6), xtol=1e-4))
    num("nCCsigCross", sx / 1e6, "bias where back-stress mode overtakes JF10 band at M2, MPa")
    td = lambda s: m.tangent_full(s)["tau_d"]                                                  # noqa: E731
    for tag, per in (("Dec", 10 * YR), ("Yr", YR)):
        sd_ = math.exp(brentq(lambda x: math.log(td(math.exp(x)) * 2 * np.pi / per), math.log(1e6), math.log(100e6),
                              xtol=1e-6))
        num(f"nCCsigd{tag}", sd_ / 1e6, f"bias where grain-size mode reaches w tau_d = 1 at {tag}")
    # comparisons
    st1 = m.steady_state(1e6)
    num("nCCratioHK", m.hk03_dislocation_rate(1e6) / st1["f_dis"], "HK03 / Breithaupt glide rate at 1 MPa", 2)
    st100 = m.steady_state(100e6)
    num("nCCratioHKlab", m.hk03_dislocation_rate(100e6) / st100["f_dis"], "HK03/Breithaupt at 100 MPa", 2)
    R = 8.314
    kt = C["gg_Kg"] * math.exp(-(C["gg_E"] + m.P * C["gg_V"]) / (R * m.T))
    ks = C["spec_k0"] * math.exp(-(C["spec_E"] + m.P * C["spec_V"]) / (R * m.T))
    num("nCCgrowTurner", kt, "K_g exp at reference m^p/s"); num("nCCgrowSpec", ks, "Speciale 2020 k at reference")
    st3 = m.steady_state(3e6)
    num("nCCseff", 3e6 - st3["sig_rho"] - st3["sigma_d"], "steady effective stress at 3 MPa, Pa")


def calibration(res):
    """lambda_w calibrated against the Van der Wal et al. (1993) piezometer (config [composite] piezo_*, calib_*),
    its range from the ends of the experimental temperature range, and the sensitivity of the worked example."""
    m = res["model"]
    num("nCCPiezoA", C["piezo_A_um"], "piezometer A um MPa^m", 3); num("nCCPiezoM", C["piezo_m"], "piezometer m", 3)
    num("nCCPiezoSigLo", C["piezo_sig_range"][0] / 1e6, "piezometer stress range MPa")
    num("nCCPiezoSigHi", C["piezo_sig_range"][1] / 1e6, "MPa")
    num("nCCPiezoTLo", C["piezo_T_range"][0] - 273.15, "piezometer T range C", 4)
    num("nCCPiezoTHi", C["piezo_T_range"][1] - 273.15, "C", 4)
    num("nCCCalT", C["calib_T"] - 273.15, "calibration T C", 4); num("nCCCalP", C["calib_P"] / 1e9, "calibration P GPa")
    num("nCCCalN", C["calib_n"], "number of stresses in the fit", 3)
    cal = calibrate_lambda_w()
    lo_T, hi_T = (calibrate_lambda_w(T=t) for t in C["piezo_T_range"])
    lam, lam_lo, lam_hi = cal["lambda_w"], hi_T["lambda_w"], lo_T["lambda_w"]   # hot end -> smallest lambda
    num("nCClamCal", lam, "calibrated lambda_w (unrounded)", 3)
    num("nCClamLo", lam_lo, f"lambda_w calibrated at {C['piezo_T_range'][1]} K")
    num("nCClamHi", lam_hi, f"lambda_w calibrated at {C['piezo_T_range'][0]} K")
    chk("nCCChkLam", abs(C["lambda_w"] / lam - 1), "config lambda_w vs calibrate_lambda_w() (rounding)", 5e-3)
    num("nCCCalRms", cal["rms"], "rms misfit log10 d (decades)")
    num("nCCCalMax", cal["max_abs"], "max misfit log10 d (decades)")
    num("nCCCalRmsPct", 100 * (10 ** cal["rms"] - 1), "rms misfit as per cent in d", 2)
    num("nCCCalMaxPct", 100 * (10 ** cal["max_abs"] - 1), "max misfit as per cent in d", 2)
    num("nCCCalRmsEnds", max(lo_T["rms"], hi_T["rms"]), "rms misfit at the T ends (decades)")
    # model's own piezometric exponent over the calibration range
    sl = np.polyfit(np.log(cal["sigma"]), np.log(cal["d_model"]), 1)[0]
    num("nCCCalSlope", -sl, "model -dln d/dln sigma over 30-300 MPa at calibration T, P", 3)
    calP = calibrate_lambda_w(P=1e9)
    num("nCCCalPalt", 1.0, "alternative calibration pressure GPa"); num("nCClamPalt", calP["lambda_w"], "lambda at 1 GPa")
    res["calib"] = cal
    # sensitivity of the worked example across [lam_lo, lam_hi]
    wq = {k: 2 * np.pi * v for k, v in FREQS.items()}
    tab = {}
    for key, lw in (("Lo", lam_lo), ("Hi", lam_hi)):
        mm = CompositeCreepGSM(lambda_w=lw)
        tab[key] = []
        for b in C["bias_list"]:
            h = mm.hybrid_gsm(b)
            tab[key].append(dict(d=h.steady["d"], Q={k: float(h.Qinv(np.array([w]))[0]) for k, w in wq.items()}))
    base = [dict(d=hb["h"].steady["d"], Q={k: float(hb["h"].Qinv(np.array([w]))[0]) for k, w in wq.items()})
            for hb in res["hyb"]]
    expo, qfac = [], {k: 0.0 for k in wq}
    for tag, b0, lo, hi in zip(BIAS_TAGS, base, tab["Lo"], tab["Hi"]):
        num(f"nCCd{tag}LamLo", lo["d"] * 1e3, "d_ss mm at lam_lo"); num(f"nCCd{tag}LamHi", hi["d"] * 1e3, "d_ss at lam_hi")
        expo.append(math.log(hi["d"] / lo["d"]) / math.log(lam_hi / lam_lo))
        for k in wq:
            qfac[k] = max(qfac[k], abs(math.log(lo["Q"][k] / b0["Q"][k])), abs(math.log(hi["Q"][k] / b0["Q"][k])))
    kB = BIAS_TAGS.index("B")
    for k in wq:
        num(f"nCCQB{k}LamLo", tab["Lo"][kB]["Q"][k], f"Q^-1 at {k}, bias B, lam_lo")
        num(f"nCCQB{k}LamHi", tab["Hi"][kB]["Q"][k], f"Q^-1 at {k}, bias B, lam_hi")
        num(f"nCCQfac{k}", math.exp(qfac[k]), f"largest factor change of Q^-1 at {k} over the lambda range, 3 biases")
    num("nCCExpoMin", -max(expo), "effective -dln d/dln lambda, smallest over biases", 3)
    num("nCCExpoMax", -min(expo), "largest", 3)
    num("nCCExpoAn", 1 / (C["gg_p"] + 1), "analytic 1/(p+1)", 3)
    num("nCCExpoGbs", 1 / (C["gg_p"] + 1 - C["gbs_p"]), "1/(p+1-p_gbs) for disGBS-carried wattmeter", 3)
    LOG.append(f"INFO  lambda_w calibrated {lam:.4g} (T ends {lam_lo:.3g}-{lam_hi:.3g}), rms {cal['rms']:.3g} dec, "
               f"max {cal['max_abs']:.3g} dec; d ~ lambda^-({-max(expo):.3f}..{-min(expo):.3f})")


def checks(res):
    m = res["model"]
    # wattmeter
    r = max(abs(m.steady_state(s)["d"] / m.wattmeter_d(s, (lambda q: q["f_dis"] + q["f_gbs"])(m.steady_state(s))) - 1)
            for s in (0.3e6, 1e6, 3e6, 10e6))
    chk("nCCChkWatt", r, "steady d vs Austin-Evans closed form, 4 biases", 1e-8)
    # dashpot slope
    rr = []
    for s in C["bias_list"]:
        h = 1e-4 * s
        rr.append((m.steady_state(s + h)["f"] - m.steady_state(s - h)["f"]) / (2 * h) / m.tangent_full(s)["inv_eta"] - 1)
    chk("nCCChkSlope", max(map(abs, rr)), "1/eta vs slope of steady composite creep", 1e-6)
    # forced oscillation
    b = C["fo_bias"]; info = m.tangent_full(b)
    num("nCCFObias", b / 1e6, "forced-oscillation bias MPa")
    fo = []
    for tag, f in (("A", 1e-5), ("B", 1e-6)):
        num(f"nCCFOf{tag}", f, "forced-oscillation frequency Hz")
        J = m.compliance_full(b, 2 * np.pi * f, info)[0]
        rq = m.forced_oscillation_full(f, 3.0, b, ncyc=30, ppc=300)
        fo.append(max(abs(rq["Qinv"] / (-J.imag / J.real) - 1), abs(rq["E_eff"] * abs(J) - 1)))
    chk("nCCChkFO", max(fo), "nonlinear forced oscillation (3 Pa) vs exact tangent at 1e-5, 1e-6 Hz", 1e-5)
    num("nCCFOamp", 3.0, "amplitude Pa")
    J = m.compliance_full(b, 2 * np.pi * 1e-6, info)[0]
    rk = m.forced_oscillation_full(1e-6, C["fo_amp_rel"] * b, b, ncyc=30, ppc=300)
    num("nCCFOkinkAmp", C["fo_amp_rel"] * b / 1e3, "large amplitude kPa")
    num("nCCFOkink", abs(rk["Qinv"] / (-J.imag / J.real) - 1), "Q^-1 departure above the kink amplitude", 2)
    # sum rule, passivity, weakening element
    w = 2 * np.pi * np.logspace(-11, 2, 300)
    sr, qmin, wk = 0.0, np.inf, 0.0
    wl = 2 * np.pi * res["f"]
    for hb in res["hyb"]:
        h = hb["h"]
        sr = max(sr, h._check_sum_rule())
        qmin = min(qmin, float(np.min(h.M_double_prime(w))), float(np.min(-m.hybrid_compliance(h, w).imag)))
        wk = max(wk, float(np.max(np.abs(m.hybrid_compliance(h, wl) / m.hybrid_compliance(h, wl, False) - 1))))
    chk("nCCChkSum", sr, "sum-rule equality of the three hybrids", 1e-8)
    if qmin <= 0:
        raise AssertionError("passivity failed")
    LOG.append("PASS  passivity: M'' > 0 and exact J'' > 0 at 300 frequencies, 1e-11-1e2 Hz, three biases")
    chk("nCCChkWeak", wk, "grain-size weakening element, max |J_exact/J_GSM - 1| over the figure band", 1e-2)
    # frozen grain size equivalence
    fr = CompositeCreepGSM(d0=info["steady"]["d"], evolve_d=False).tangent_full(b)
    chk("nCCChkFrozen", abs(fr["eta"] / info["eta_s"] - 1), "frozen-d tangent eta vs eta_s of the full tangent", 1e-4)
    num("nCCdJdM", -min(info["dJ"]) * m.E_U, "E_U |dJ_d| at 3 MPa")
    # second law
    rng = np.random.default_rng(1)
    dev, dmin = 0.0, np.inf
    N = 2000
    for _ in range(N):
        s = 10 ** rng.uniform(5, 8); d = 10 ** rng.uniform(-4.5, -1); srr = s * rng.uniform(0.01, 1.5)
        D = m.dissipation_terms(s, srr, d)
        dev = max(dev, abs(D["D_direct"] / D["D_terms"] - 1)); dmin = min(dmin, D["D_direct"] / (s * max(
            m.rates(s, srr, d)["f"], 1e-300)))
    chk("nCCChkSecond", dev, "D direct vs term-by-term sum, random states", 1e-9)
    if dmin < 0:
        raise AssertionError("second law violated")
    num("nCCNsecond", N, "number of random states", 4)
    mw = CompositeCreepGSM(partition="work", lambda_w=1.0)
    worst = min(mw.dissipation_terms(3e6, x, 3e-3)["D_direct"] / (3e6 * mw.rates(3e6, x, 3e-3)["f"])
                for x in np.linspace(0.05, 0.95, 19) * 3e6)
    num("nCCworkLam", 1.0, "lambda_w of the work-partition test"); num("nCCspecP", C["spec_p"], "Speciale p")
    num("nCCworkViol", -worst, "work partition, lambda = 1: min D / (sigma f) (negative)")
    # limits
    devs = []
    num("nCCTinyA", 10.0, "tiny bias A kPa"); num("nCCTinyB", 5.0, "tiny bias B kPa"); num("nCCTinyD", 20.0, "d mm")
    num("nCCLargeBias", 30.0, "large-bias check MPa")
    for bb in (1e4, 5e3):
        mm = CompositeCreepGSM(d0=20e-3, evolve_d=False)
        h = mm.hybrid_gsm(bb)
        ref = GSMModel.from_retardation(h.jf10.J_U, h.jf10.dJ_ret, h.jf10.tau_ret,
                                        eta_ss=bb / h.steady["f_diff"] / 3.0)
        devs.append(float(np.max(np.abs(h.complex_modulus(wl) / ref.complex_modulus(wl) - 1))))
    chk("nCCChkTinyA", devs[0], "tiny bias 10 kPa, d = 20 mm: hybrid vs JF10 + diffusion Maxwell", 1e-2)
    chk("nCCChkTinyB", devs[1], "tiny bias 5 kPa", 1e-3)
    i = m.tangent_full(30e6); st = i["steady"]; k = i["labels"].index("dislocation")
    fsd = float(m._num["fs_dis"](30e6, st["sig_rho"], st["d"]))
    rl = max(abs(i["dJ"][k] * m.M * (st["sig_rho"] + st["sigma_d"]) / st["sig_rho"] - 1),
             abs(i["tau"][k] * m.M * fsd - 1))
    chk("nCCChkLarge", rl, "30 MPa: dislocation mode vs Hein back-stress SLS", 1e-2)


def main():
    t0 = time.time()
    res = compute()
    numbers(res)
    calibration(res)
    checks(res)
    BUILD.mkdir(exist_ok=True)
    figure(res, [BUILD / "p1_si_composite.pdf", BUILD / "p1_si_composite.png"])
    lines = ["% AUTO-GENERATED by repro/paper1/si_composite.py -- do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v['latex']}}}" for k, v in NUMS.items()]
    (BUILD / "p1_si_composite.tex").write_text("\n".join(lines) + "\n")
    (BUILD / "p1_si_composite.json").write_text(json.dumps({k: {"value": v["value"], "note": v["note"]}
                                                            for k, v in NUMS.items()}, indent=1))
    LOG.insert(0, f"repro/paper1/si_composite.py -- {len(NUMS)} macros, {time.time()-t0:.0f} s")
    (BUILD / "p1_si_composite_log.txt").write_text("\n".join(LOG) + "\n")
    print("\n".join(LOG))


if __name__ == "__main__":
    main()
