"""
repro/paper2_numbers.py -- every number quoted in Paper 2, as LaTeX macros (prefix \\p...).

Reads config/params.toml and the JSON written by repro/paper2/fig0*.py (run those first; `make paper2`).
Writes build/numbers_paper2.{tex,json}; `--snapshot` refreshes repro/expected_numbers_paper2.json.
"""
from __future__ import annotations
import json, math, pathlib, re, sys, tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))


def latex_num(v: float, sig: int = 2) -> str:
    """Same formatting as repro/paper_numbers.py (Paper 1)."""
    if v == 0 or not math.isfinite(v):
        return str(v)
    e = math.floor(math.log10(abs(v)))
    if -2 <= e < 4:
        return f"{v:.{max(sig - 1 - e, 0)}f}"
    mant = v / 10**e
    if abs(round(mant, sig - 1)) >= 10:            # a mantissa of 9.96 becomes 1.0 x 10^(e+1)
        mant /= 10; e += 1
    return f"{mant:.{sig - 1}f}\\times10^{{{e}}}"

CF = tomllib.loads((ROOT / "config" / "params.toml").read_text())
B = ROOT / "build"
NUMS: dict[str, dict] = {}


def put(name, value, sig=2, note="", latex=None):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(name)
    NUMS[name] = dict(value=float(value), latex=latex if latex is not None else latex_num(float(value), sig), note=note)


def J(name):
    p = B / name
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run repro/paper2/ scripts first")
    return json.loads(p.read_text())


# Fig 1 mechanism map
m = J("p2_fig01_mechanisms.json")
for key, tag in (("mesoscopic flow, fractured crust (water)", "Meso"), ("layered flow, bubble-bearing melt bands (P)", "Layer"),
                 ("grain-scale squirt, water", "SqWater"), ("melt squirt, olivine (tubules + films)", "SqMelt"),
                 ("melting-freezing, adiabatic (τ = 10 s)", "Phase"), ("intergranular thermoelastic (upper bound)", "Thermo")):
    put(f"map{tag}Q", m[key]["Qinv_peak"], 2, f"peak Q^-1, {key}")
    put(f"map{tag}F", m[key]["f_peak"], 2, f"peak frequency [Hz], {key}")
# Fig 2 WIFF
w = J("p2_fig02_wiff.json")
put("wiffDryQ", w["volatile-free melt"]["Qinv_peak"], 2, "peak Q_P^-1, volatile-free melt bands")
put("wiffBubbleQ", w["bubble-bearing melt"]["Qinv_peak"], 2, "peak Q_P^-1, bubble-bearing melt bands")
put("wiffBubbleF", w["bubble-bearing melt"]["f_peak"], 2, "peak frequency, bubble-bearing [Hz]")
put("wiffHR", w["bubble-bearing melt"]["H_R"] / 1e9, 6, "relaxed P modulus [GPa] (benchmark B4)")
put("wiffHU", w["bubble-bearing melt"]["H_U"] / 1e9, 6, "unrelaxed P modulus [GPa] (benchmark B4)")
put("wiffFD", max(v["fd_vs_closed_max"] for v in w.values()), 1, "max |FD/closed - 1|")
put("wiffGate", w["bubble-bearing melt"]["Qinv_peak"] / w["volatile-free melt"]["Qinv_peak"], 2, "bubble/volatile-free peak ratio")
# Fig 3 squirt
s = J("p2_fig03_squirt.json")
put("nuStar", s["nu_star"], 4, "disk-drainage peak factor")
put("pennyQ", s["one crack"]["Qinv_peak"], 3, "single-crack peak Q^-1 (36/30 GPa)")
put("pennyFWHM", s["one crack"]["fwhm_decades"], 2, "single-crack FWHM [decades]")
put("lognHalfFWHM", s["log-normal, $\\sigma$ = 0.5"]["fwhm_decades"], 2, "FWHM, sigma_ln = 0.5")
put("lognOneFWHM", s["log-normal, $\\sigma$ = 1"]["fwhm_decades"], 2, "FWHM, sigma_ln = 1")
put("sqShearBulk", s["coupled_water"]["shear_to_bulk_peak"], 2, "shear/bulk peak Q ratio, coupled squirt")
put("sqWaterF", s["coupled_water"]["f_peak_K"], 2, "coupled squirt (water) bulk peak frequency [Hz]")
put("sqWaterFS", s["coupled_water"]["f_peak_S"], 2, "coupled squirt (water) shear peak frequency [Hz]")
put("squirtC", 3.0, 1, "squirt kernel constant c (author decision)")
# Fig 4 phase change
ph = J("p2_fig04_phase.json")
put("phaseAdiabatic", ph["adiabatic_factor"], 2, "adiabatic/isothermal relaxed-compliance factor (melt production x latent expansion)")
put("phaseKRiso", ph["isothermal_tau10"]["K_relaxed_GPa"], 3, "relaxed K, isothermal [GPa]")
put("phaseKRad", ph["adiabatic_tau10"]["K_relaxed_GPa"], 3, "relaxed K, adiabatic [GPa]")
put("phaseQiso", ph["isothermal_tau10"]["Qinv_peak"], 2, "peak Q_K^-1, isothermal")
put("phaseQad", ph["adiabatic_tau10"]["Qinv_peak"], 2, "peak Q_K^-1, adiabatic")
# Fig 5 partition
pt = J("p2_fig05_partition.json")
put("butlerMLbulk", 100 * pt["MaunaLoa"]["bulk_fraction"], 2, "bulk share of Q_P^-1, Mauna Loa [%]")
put("butlerKIbulk", 100 * pt["Kilauea"]["bulk_fraction"], 2, "bulk share of Q_P^-1, Kilauea [%]")
put("butlerMLQP", pt["MaunaLoa"]["QP_inv"], 2, "Q_P^-1 Mauna Loa (10 Hz)")
put("butlerKIQP", pt["Kilauea"]["QP_inv"], 2, "Q_P^-1 Kilauea (10 Hz)")
# Fig 6 CO2
c = J("p2_fig06_co2.json")
put("coQKwater", c["1Hz"]["QK_max"], 2, "Q_K^-1 at 1 Hz, water saturated")
put("coVPdrop", 100 * c["1Hz"]["VP_drop"], 2, "V_P drop water -> CO2 [%]")
# Fig 7 fabric
fb = J("p2_fig07_fabric.json")
put("layerQanis", 100 * (fb["layered"]["QSH_0"] / fb["layered"]["QSH_90"] - 1), 2, "Q_SH anisotropy of layered melt [%]")
put("layerVanis", abs(fb["layered"]["VSH_anis_pct"]), 2, "V_SH anisotropy of the same layered stack [%]")
put("layerQPanis", fb["layered"]["QP_anis_pct"], 2, "Q_P anisotropy of the layered stack [%]")
put("layerVPanis", abs(fb["layered"]["VP_anis_pct"]), 2, "V_P anisotropy of the layered stack [%]")
put("crackEpsDry", fb["aligned_eps0.1"]["dry"]["epsilon"], 2, "Thomsen epsilon, dry, crack density 0.1")
put("crackEpsSat", fb["aligned_eps0.1"]["saturated"]["epsilon"], 2, "Thomsen epsilon, saturated")
put("crackGamma", fb["aligned_eps0.1"]["dry"]["gamma"], 2, "Thomsen gamma (dry = saturated)")
# Fig 8 texture
t = J("p2_fig08_texture.json")
put("disagg", t["disaggregation_equilibrium"], 2, "disaggregation melt fraction, WHM12 fit")
for law, tag in (("equilibrium", "Eq"), ("sqrt", "Sqrt"), ("power", "Pow")):
    put(f"psi{tag}", t[f"psi_2pct_{law}"], 2, f"contiguity at 2% melt, {law}")
    put(f"texQS{tag}", t[f"QS_peak_2pct_{law}"], 2, f"peak Q_S^-1 (films) at 2% melt, {law}")
    put(f"nCal{tag}", t[f"n_calibrated_{law}"], 2, f"calibrated closure exponent, {law}")
put("GskCal", t["G_2pct_calibrated"], 2, "G_sk/G_s at 2% melt, calibrated closure (equilibrium)")
put("GskUncal", t["G_2pct_uncalibrated"], 2, "G_sk/G_s at 2% melt, uncalibrated n = 1.5 (equilibrium)")
put("LambdaTakei", 4.0, 1, "small-melt shear softening Lambda (Paper 1 c_mu)")
tub = [k for k in t if k.startswith("tubules")][0]; film = [k for k in t if k.startswith("films, ")][0]
both = [k for k in t if k.startswith("tubules + ")][0]
put("texTubF", t[tub]["f_QS_peak"], 2, "melt-squirt peak frequency, tubules [Hz]")
put("texFilmF", t[film]["f_QS_peak"], 2, "melt-squirt peak frequency, films [Hz]")
put("texFilmQS", t[film]["QS_peak"], 2, "peak Q_S^-1, films")
put("texBothQK", t[both]["QK_peak"], 2, "peak Q_K^-1 with film fraction")
put("texBothQS", t[both]["QS_peak"], 2, "peak Q_S^-1 with film fraction")
put("texBothF", t[both]["f_QK_peak"], 2, "peak frequency of Q_K^-1, tubules + films [Hz]")
put("texTubQK", t[tub]["QK_peak"], 2, "peak Q_K^-1, tubules (shape spread only)")
put("texFilmQK", t[film]["QK_peak"], 2, "peak Q_K^-1, films (shape spread only)")
put("texIdQS", t["identical_tubules"]["QS_peak"], 2, "peak Q_S^-1, identical tubules (sigma = 0)")
put("texIdF", t["identical_tubules"]["f_QS_peak"], 2, "peak frequency, identical tubules [Hz]")

# Inputs quoted in the text (from config/params.toml; typed once there)
P2 = CF["p2_partition"]; TX = CF["p2_texture"]; PH = CF["p2_phase"]; SQ = CF["p2_squirt"]
put("butlerMLQK", P2["MaunaLoa"]["Q_K"], 2, "Butler (2025) Q_K, Mauna Loa (input)")
put("butlerMLQmu", P2["MaunaLoa"]["Q_mu"], 3, "Butler (2025) Q_mu, Mauna Loa (input)")
put("butlerKIQK", P2["Kilauea"]["Q_K"], 3, "Butler (2025) Q_K, Kilauea (input)")
put("butlerKIQmu", P2["Kilauea"]["Q_mu"], 3, "Butler (2025) Q_mu, Kilauea (input)")
put("partVpVs", P2["VpVs"], 3, "illustrative V_P/V_S for the weights (input)")
put("texAspTub", TX["aspect_tubule"], 1, "tubule aspect ratio (input)")
put("texAspFilm", TX["aspect_film"], 1, "film aspect ratio (input)")
put("texFilmPct", 100 * TX["film_fraction"], 2, "share of melt in films [%] (input)")
put("texPhiPct", 100 * TX["phi_ref"], 1, "melt fraction for panel c [%] (input)")
put("texSigma", TX["sigma_ln_aspect"], 1, "ln-sd of pocket aspect ratio (input)")
put("texLamLo", TX["Lambda_range"][0], 2, "Lambda range, low (input)")
put("texLamHi", TX["Lambda_range"][1], 2, "Lambda range, high (input)")
put("texGsPct", 100 * (1 - t["G_2pct_calibrated"]), 1, "drained shear softening at 2% melt, calibrated [%]")
put("texGsUncalPct", 100 * (1 - t["G_2pct_uncalibrated"]), 2, "drained shear softening at 2% melt, n = 1.5 [%]")
from gsmq import texture as _tx
_G = {law: float(_tx.skeleton_moduli(TX["K_s"], TX["G_s"], TX["phi_ref"], law=law)[1]) / TX["G_s"]
      for law in ("equilibrium", "sqrt", "power")}
put("texGLo", min(_G.values()), 2, "G_sk/G_s at phi_ref, lowest of the three calibrated laws")
put("texGHi", max(_G.values()), 2, "G_sk/G_s at phi_ref, highest of the three calibrated laws")
_G5 = [float(_tx.skeleton_moduli(TX["K_s"], TX["G_s"], 0.05, law=law)[1]) / TX["G_s"] for law in ("equilibrium", "sqrt", "power")]
put("texGSpreadFive", 100 * (max(_G5) - min(_G5)), 1, "spread of G_sk/G_s across laws at 5% melt [% of G_s]")
_n = _tx.calibrated_exponent()
_kw = dict(aspect_median=TX["aspect_tubule"], sigma_ln_aspect=TX["sigma_ln_aspect"], film_fraction=TX["film_fraction"], aspect_film=TX["aspect_film"])
_L1 = _tx.melt_limits(TX["phi_ref"], TX["K_s"], TX["G_s"], TX["K_melt"], **_kw)
_L2 = _tx.melt_limits(TX["phi_ref"], TX["K_s"], TX["G_s"], TX["K_melt"], n_K=2 * _n, **_kw)
put("texNKdKratio", (_L2["K_U"] - _L2["K_R"]) / (_L1["K_U"] - _L1["K_R"]), 2, "bulk strength ratio, n_K doubled")
put("texNKKRpct", 100 * (1 - _L2["K_R"] / _L1["K_R"]), 2, "drop in K_R when n_K doubled [%]")
put("texUncalRatio", (1 - t["G_2pct_uncalibrated"]) / (1 - t["G_2pct_calibrated"]), 2, "uncalibrated/calibrated softening ratio")
_q = [t[f"QS_peak_2pct_{l}"] for l in ("equilibrium", "sqrt", "power")]
put("texQSSpread", max(_q) / min(_q), 2, "max/min film Q_S peak across contiguity laws at 2%")
put("texDecades", math.log10(t[tub]["f_QS_peak"] / t[film]["f_QS_peak"]), 2, "decades between tubule and film shear peaks")
put("texGSpreadTwo", 100 * (max(_G.values()) - min(_G.values())), 2, "spread of G_sk/G_s across laws at phi_ref [% of G_s]")
put("texLamBandTwo", 100 * TX["phi_ref"] * (TX["Lambda_range"][1] - TX["Lambda_range"][0]), 2, "Lambda-band width at phi_ref [% of G_s]")
P3 = CF["p2_phase"]
put("phaseDS", P3["dS"], 3, "entropy of melting [J/(kg K)] (input)")
put("phaseTauMap", P3["tau_map"], 2, "reaction time in the map [s] (input)")
SQ2 = CF["p2_squirt"]; FB = CF["p2_fabric"]; BX = CF["bulk_example"]; LIT = CF["literature"]
put("kernelMU", SQ2["kernel_MU"] / 1e9, 2, "disk-kernel benchmark unrelaxed modulus [GPa] (input)")
put("kernelMR", SQ2["kernel_MR"] / 1e9, 2, "disk-kernel benchmark relaxed modulus [GPa] (input)")
put("sigLo", min(SQ2["sigma_ln_aspect"]), 1, "log-normal width, narrow (input)")
put("sigHi", max(SQ2["sigma_ln_aspect"]), 1, "log-normal width, wide (input)")
put("cMean", 3.0 * (2.0 / (4.0 / 3.0)) ** 2, 3, "lubrication prefactor with the mean aperture (4/3) alpha a")
put("crackEps", FB["eps_aligned"], 1, "aligned crack density (input)")
put("fabPhiRichPct", 100 * FB["layer"]["phi_rich"], 1, "melt-rich layer melt fraction [%] (input)")
put("fabFreq", FB["layer"]["f_Hz"], 1, "frequency of the layering example [Hz] (input)")
put("partFreq", CF["p2_partition"]["f_Hz"], 2, "Butler (2025) frequency [Hz] (input)")
put("hawaiiTau", 1 / (2 * math.pi * CF["p2_partition"]["f_Hz"]), 1, "reaction time with its loss peak at the Butler frequency [s]")
put("coFone", CF["p2_co2"]["f_obs"][0], 1, "monitoring frequency 1 [Hz] (input)")
put("coFtwo", CF["p2_co2"]["f_obs"][1], 2, "monitoring frequency 2 [Hz] (input)")
put("bulkSpacing", 2 * BX["L"], 1, "fracture spacing = 2 L [m] (input)")
put("phaseTauLo", min(CF["p2_phase"]["tau_pc"]), 2, "reaction time, short [s] (input)")
put("phaseTauHi", max(CF["p2_phase"]["tau_pc"]), 4, "reaction time, long [s] (input)")
put("clineJacksonPct", 100 * LIT["cline_jackson_phi"], 2, "Cline & Jackson (2016) melt fraction [%] (literature)")
import itertools as _it, numpy as _np
_mag = [8065, 6149, 1778, 249.0, 19.77]; _roots = []
for _sg in _it.product([1, -1], repeat=5):
    _c = [s_ * m_ for s_, m_ in zip(_sg, _mag)] + [1.0]
    _r = _np.roots(_c); _r = _r[_np.isreal(_r)].real; _r = _r[(_r > 0.05) & (_r < 0.5)]
    if len(_r) != 1: continue
    _x = _np.linspace(0, _r[0], 4001)
    if _np.all(_np.diff(_np.polyval(_c, _x)) <= 1e-12): _roots.append(float(_r[0]))
put("whmFalseRoot", min(_roots), 1, "disaggregation of the rejected WHM12 sign choices")
put("patchyKGW", CF["p2_wiff"]["patchy"]["K_GW"] / 1e9, 4, "Gassmann-Wood modulus, benchmark B5 [GPa] (input)")
put("patchyKGH", CF["p2_wiff"]["patchy"]["K_GH"] / 1e9, 5, "Gassmann-Hill modulus, benchmark B5 [GPa] (input)")
put("phaseKU", PH["K_U"] / 1e9, 3, "unrelaxed K [GPa] (input)")
put("phaseWLK", PH["WL_K_above"] / 1e9, 2, "Weidner & Li (2021) K above ~1350 C [GPa] (approx. input)")
put("phaseWLperiod", PH["WL_period"], 3, "Weidner & Li (2021) period [s] (input)")
put("phaseWLKsd", PH["WL_K_above_sd"] / 1e9, 2, "Weidner & Li (2021) Fig. 10 caption: uncertainty of K above ~1350 C [GPa] (input)")
put("phaseWLKtext", PH["WL_K_text"] / 1e9, 2, "Weidner & Li (2021) text: K above 1350 C [GPa] (input)")
put("phaseWLKtextSd", PH["WL_K_text_sd"] / 1e9, 2, "Weidner & Li (2021) text: its uncertainty [GPa] (input)")
put("phaseWLP", PH["WL_P"] / 1e9, 2, "Weidner & Li (2021) sample pressure [GPa] (input)")
put("phaseWLgrain", PH["WL_grain"] * 1e6, 1, "KLB-1 powder grain size [um] (input)")
put("phaseWLtau", PH["WL_tau_max"], 1, "reaction time constant of KLB-1, upper bound [s] (literature)")
# The relaxed isothermal compliance step 1/K_R - 1/K_U is proportional to dv * dphi/dT (eq. 16 with f_a = 1), so the
# factor by which dv * dphi/dT would have to grow to reach a laboratory modulus K_lab is the ratio of the two steps.
_JU = 1.0 / PH["K_U"]; _step = 1.0 / (ph["isothermal_tau10"]["K_relaxed_GPa"] * 1e9) - _JU
_fac = {k: (1.0 / PH[k] - _JU) / _step for k in ("WL_K_above", "WL_K_text")}
put("phaseWLfacCap", _fac["WL_K_above"], 2, "factor on dv dphi/dT needed to reach the WL21 caption K")
put("phaseWLfacText", _fac["WL_K_text"], 2, "factor on dv dphi/dT needed to reach the WL21 text K")
_KRi = ph["isothermal_tau10"]["K_relaxed_GPa"] * 1e9
put("phaseWLsigCap", (_KRi - PH["WL_K_above"]) / PH["WL_K_above_sd"], 2, "our isothermal K_R minus WL21 caption K, in their s.d.")
put("phaseWLsigText", (_KRi - PH["WL_K_text"]) / PH["WL_K_text_sd"], 2, "our isothermal K_R minus WL21 text K, in their s.d.")
_tb = [PH["WL_tau_max"] * (g / PH["WL_grain"]) ** 2 for g in PH["mantle_grain"]]
put("phaseTauBoundLo", _tb[0], 1, "d^2-scaled reaction-time bound for the smaller mantle grain [s]")
put("phaseTauBoundHi", _tb[1], 1, "d^2-scaled reaction-time bound for the larger mantle grain [s]")
put("phaseGrainLo", PH["mantle_grain"][0] * 1e3, 1, "mantle grain size, small [mm] (assumed)")
put("phaseGrainHi", PH["mantle_grain"][1] * 1e3, 2, "mantle grain size, large [mm] (assumed)")
put("phaseDphidT", PH["dphi_dT"], 1, "d phi/dT [1/K] (input)")
put("phaseDv", PH["dv"], 1, "fractional volume change of melting (input)")
put("sqAspect", SQ["aspect"], 1, "crack aspect ratio, squirt example (input)")
put("sqAspectThin", SQ["aspect_thin_max"], 1, "largest aspect ratio in Fig. 3c, thin-crack validity (input)")

# ---------------- Applications (added 2026-09-25, applications agent): Figs 5b, 6, 9 and SI Fig. 9s ----------------
AS = CF["p2_asthenosphere"]; HW = CF["p2_hawaii"]; RS = CF["p2_reservoir"]; GTH = CF["p2_geothermal"]; MS = CF["p2_mush"]
a9 = J("p2_fig09_asthenosphere.json")
put("asthObsRatio", AS["obs_ratio"], 1, "Durek & Ekstrom (1995) bulk-to-shear dissipation ratio, asthenosphere (input)")
put("asthRatioTol", AS["ratio_tol"], 1, "assumed factor of the plotted observation band (input)")
put("asthQmu", CF["real_data"]["Q_QL6"], 2, "QL6 Q_mu at 80-220 km (input, Paper 1)")
put("asthQKobs", a9["QK_obs"], 2, "implied asthenospheric Q_K^-1 = ratio / Q_QL6")
put("asthFlo", 1e3 * a9["f_band"][0], 2, "band low [mHz] (radial modes, input [p2_asthenosphere])")
put("asthFhi", 1e3 * a9["f_band"][1], 2, "band high [mHz] (radial modes, input [p2_asthenosphere])")
put("asthT", a9["state"]["T"], 4, "temperature [K] (input [tides])")
put("asthPGPa", a9["state"]["P"] / 1e9, 2, "pressure [GPa] (input [jf10])")
put("asthDmm", 1e3 * a9["state"]["d"], 1, "grain size [mm] (input [jf10])")
_qs = a9["QS_band"][f"{AS['phi_list'][0]:g}"]
put("asthQSlo", _qs[0], 2, "Paper-1 Q_S over the band, low (phi = 1%)")
put("asthQShi", _qs[1], 2, "Paper-1 Q_S over the band, high (phi = 1%)")
put("asthTauLo", min(AS["tau_pc"]), 1, "reaction time, short [s] (input)")
put("asthTauHi", max(AS["tau_pc"]), 1, "reaction time, long [s] (input)")
_pr = [v["ratio_band"] for v in a9["phase"].values()]
put("asthPhaseRatioLo", min(r[0] for r in _pr), 2, "melting-freezing Q_K^-1/Q_S^-1 in band, lowest (tau 1e2-1e3 s)")
put("asthPhaseRatioHi", max(r[1] for r in _pr), 2, "melting-freezing Q_K^-1/Q_S^-1 in band, highest")
put("asthPhaseFactorLo", min(r[0] for r in _pr) / AS["obs_ratio"], 1, "lowest excess over the observed ratio")
put("asthPhaseFactorHi", max(r[1] for r in _pr) / AS["obs_ratio"], 1, "highest excess over the observed ratio")
put("asthTauShort", a9["phase_window_x1"]["tau_short_max"], 1, "longest short reaction time admissible (x = 1) [s]")
put("asthTauLong", a9["phase_window_x1"]["tau_long_min"], 2, "shortest long reaction time admissible (x = 1) [s]")
put("asthXmaxShort", 100 * a9["x_max"][f"{min(AS['tau_pc']):g}"], 1, "max solidus volume fraction, tau = 100 s [%]")
put("asthXmaxLong", 100 * a9["x_max"][f"{max(AS['tau_pc']):g}"], 1, "max solidus volume fraction, tau = 1000 s [%]")
put("asthPhiOne", 100 * AS["phi_list"][0], 1, "melt fraction, case 1 [%] (input)")
put("asthPhiTwo", 100 * AS["phi_list"][1], 1, "melt fraction, case 2 [%] (input)")
put("asthEtaLo", min(AS["eta_melt"]), 1, "melt viscosity low [Pa s] (input)")
put("asthEtaHi", max(AS["eta_melt"]), 1, "melt viscosity high [Pa s] (input)")
_sq = a9["squirt"]; _e0, _e1 = min(AS["eta_melt"]), max(AS["eta_melt"]); _p0, _p1 = AS["phi_list"]
put("asthSqRatioOne", _sq[f"phi{_p0:g}_eta{_e1:g}"]["ratio_centre"], 2, "film-squirt ratio at band centre, 1% melt, eta high")
put("asthSqRatioTwo", _sq[f"phi{_p1:g}_eta{_e1:g}"]["ratio_centre"], 2, "film-squirt ratio at band centre, 2% melt, eta high")
put("asthSqRatioLowEta", _sq[f"phi{_p1:g}_eta{_e0:g}"]["ratio_centre"], 2, "film-squirt ratio at band centre, 2% melt, eta low")
put("asthSqPeakF", _sq[f"phi{_p1:g}_eta{_e1:g}"]["f_peak"], 2, "film-squirt Q_K peak frequency, 2% melt, eta high [Hz]")
put("asthSqQKTwo", _sq[f"phi{_p1:g}_eta{_e1:g}"]["QK_peak"], 2, "film-squirt peak Q_K^-1, 2% melt")
put("asthSqShear", 100 * _sq[f"phi{_p1:g}_eta{_e1:g}"]["QS_squirt_share_centre"], 2, "squirt shear loss / Paper-1 Q_S^-1 at band centre, 2% [%]")
_pn = a9["phi_needed"][f"{_e1:g}"]
put("asthPhiNeeded", 100 * _pn if _pn is not None else float("nan"), 2, "melt fraction for the observed ratio (film squirt, eta high) [%]; nan: none in 0.2-8%",
    latex=None if _pn is not None else "\\text{none}")
h5 = J("p2_fig05b_hawaii.json"); M5 = h5["mechanisms"]
put("hawVpVsLo", HW["VpVs_range"][0], 2, "V_P/V_S range low (input)")
put("hawVpVsHi", HW["VpVs_range"][1], 2, "V_P/V_S range high (input)")
put("hawVpVsML", HW["VpVs_ML"], 3, "Butler (2025) V_P/V_S, Mauna Loa (quoted from Lin et al. 2014)")
put("hawVpVsKIlo", HW["VpVs_KI"][0], 3, "Butler (2025) V_P/V_S, Kilauea, low")
put("hawVpVsKIhi", HW["VpVs_KI"][1], 3, "Butler (2025) V_P/V_S, Kilauea, high")
put("hawShareMLlo", 100 * h5["share_MaunaLoa"]["lo"], 2, "ML bulk share at V_P/V_S low [%]")
put("hawShareMLhi", 100 * h5["share_MaunaLoa"]["hi"], 2, "ML bulk share at V_P/V_S high [%]")
put("hawShareKIlo", 100 * h5["share_Kilauea"]["lo"], 2, "KI bulk share at V_P/V_S low [%]")
put("hawShareKIhi", 100 * h5["share_Kilauea"]["hi"], 2, "KI bulk share at V_P/V_S high [%]")
put("hawShareMLobs", 100 * h5["share_ML_at_VpVs_ML"], 2, "ML bulk share at Butler's V_P/V_S [%]")
put("hawShareKIobsLo", 100 * min(h5["share_KI_at_VpVs_KI"]), 2, "KI bulk share at Butler's V_P/V_S, low [%]")
put("hawShareKIobsHi", 100 * max(h5["share_KI_at_VpVs_KI"]), 2, "KI bulk share at Butler's V_P/V_S, high [%]")
put("hawBandLo", HW["band"][0], 1, "Butler Q_K contrast band low [Hz] (input)")
put("hawBandHi", HW["band"][1], 2, "Butler Q_K contrast band high [Hz] (input)")
put("hawMeasLo", HW["band_meas"][0], 1, "Butler analysed band low [Hz] (input)")
put("hawMeasHi", HW["band_meas"][1], 2, "Butler analysed band high [Hz] (input)")
put("hawTarget", h5["target_QK_inv"], 2, "target Q_K^-1 = 1/Q_K(ML)")
put("hawObsShearRatio", P2["MaunaLoa"]["Q_K"] / P2["MaunaLoa"]["Q_mu"], 2, "observed Q_S^-1/Q_K^-1 at ML = Q_K/Q_mu")
put("hawQPML", h5["Q_P_butler"]["MaunaLoa"], 2, "Butler's measured Q_P at ML, recovered from his Q_K, Q_mu (his eq. 2)")
put("hawQPKI", h5["Q_P_butler"]["Kilauea"], 2, "Butler's measured Q_P at KI, recovered from his Q_K, Q_mu")
put("hawQSQPML", h5["QS_over_QP"]["MaunaLoa"], 2, "Q_S/Q_P at ML (Butler's measured values)")
put("hawQSQPKI", h5["QS_over_QP"]["Kilauea"], 2, "Q_S/Q_P at KI (Butler's measured values)")
for key, tag in (("water squirt", "Wsq"), ("gas squirt", "Gsq")):
    _c = M5[key].get("checks")
    if _c:
        put(f"haw{tag}Pclose", _c["p_close_MPa"], 2, f"{key}: crack-closure pressure (Walsh 1965) at the minimum strength [MPa]")
        put(f"haw{tag}dVS", -_c["dVS_pct"], 2, f"{key}: V_S reduction at 10 Hz relative to the tomographic frame [%]")
        put(f"haw{tag}VpVs", _c["VpVs_10Hz"], 3, f"{key}: V_P/V_S at 10 Hz, minimum strength")
_c = M5["water squirt"]["checks"]
put("hawPeffHydro", _c["p_eff_hydro_MPa"], 2, "effective pressure at 7.5 km with hydrostatic pore water [MPa]")
put("hawAlphaClose", _c["alpha_close_hydro"], 2, "aspect ratio closed at that effective pressure")
put("hawNevents", CF["p2_hawaii_fit"]["n_events"], 1, "earthquakes per band at Mauna Loa (Butler 2025), event-limited n_eff")
put("hawPatchyMax", M5["patchy gas"]["Qpk_max"], 2, "patchy gas: largest peak Q_K^-1")
put("hawPatchyFrac", 100 * M5["patchy gas"]["Qpk_max"] / h5["target_QK_inv"], 2, "patchy gas: largest peak / target [%]")
put("hawPatchySg", 100 * M5["patchy gas"]["s_best"], 2, "patchy gas: saturation of the largest peak [%]")
put("hawPatchyTau", M5["patchy gas"]["t_peak"], 2, "patchy gas: tau for the peak at 10 Hz [s]")
put("hawZetaJ", HW["zeta_J"], 1, "Johnson zeta_J (input)")
for key, tag in (("water squirt", "Wsq"), ("gas squirt", "Gsq")):
    put(f"haw{tag}Eps", M5[key]["s_min"], 2, f"{key}: minimum crack density")
    put(f"haw{tag}Asp", M5[key]["t_peak"], 2, f"{key}: crack aspect ratio for the peak at 10 Hz")
    put(f"haw{tag}Shear", M5[key]["shear_ratio"], 2, f"{key}: own Q_S^-1/Q_K^-1 at 10 Hz (minimum strength)")
    put(f"haw{tag}ShearPct", 100 * M5[key]["shear_ratio"] / (P2["MaunaLoa"]["Q_K"] / P2["MaunaLoa"]["Q_mu"]), 2,
        f"{key}: own shear loss as % of Butler's ML Q_mu^-1")
MF = M5["melting-freezing"]
put("hawMeltX", 100 * MF["s_min"], 2, "melting-freezing: minimum solidus volume fraction [%]")
put("hawFilmDisagg", 100 * _tx._whm12_disaggregation(), 2, "disaggregation melt fraction of the equilibrium contiguity [%]")
put("hawMeltTau", MF["t_peak"], 2, "melting-freezing: tau for the peak at 10 Hz [s]")
put("hawMeltTauFast", MF["branches"]["peak_above"]["t"], 2, "melting-freezing, x = 1: fast branch tau [s]")
put("hawMeltTauSlow", MF["branches"]["peak_below"]["t"], 2, "melting-freezing, x = 1: slow branch tau [s]")
put("hawMeltRatioFast", MF["branches"]["peak_above"]["ratio_25_3"], 2, "Q_K^-1(25)/Q_K^-1(3), fast branch")
put("hawMeltRatioSlow", MF["branches"]["peak_below"]["ratio_25_3"], 2, "Q_K^-1(25)/Q_K^-1(3), slow branch")
put("hawDebyeLo", MF["width_lo"], 2, "single relaxation peaked at 10 Hz: Q(3 Hz)/Q(10 Hz)")
put("hawDebyeHi", MF["width_hi"], 2, "single relaxation peaked at 10 Hz: Q(25 Hz)/Q(10 Hz)")
put("hawPatchyHiW", M5["patchy gas"]["width_hi"], 2, "patchy peaked at 10 Hz: Q(25 Hz)/Q(10 Hz)")
FM = M5["film squirt"]
put("hawFilmMax", FM["Qpk_max"], 2, "film melt squirt: largest peak Q_K^-1")
put("hawFilmFrac", 100 * FM["Qpk_max"] / h5["target_QK_inv"], 2, "film melt squirt: largest peak / target [%]")
put("hawFilmPhi", 100 * (FM["s_min"] if FM["reachable"] else FM["s_best"]), 2,
    "film melt squirt: least melt fraction reaching the target (or of the largest peak if unreachable) [%]")
put("hawFilmReach", float(FM["reachable"]), 1, "film melt squirt reaches the ML target (1) or not (0)")
put("hawFilmShear", FM["shear_ratio"], 2, "film melt squirt: own Q_S^-1/Q_K^-1")
put("hawFilmLo", FM["width_lo"], 2, "film squirt peaked at 10 Hz: Q(3)/Q(10)")
put("hawFilmHi", FM["width_hi"], 2, "film squirt peaked at 10 Hz: Q(25)/Q(10)")
put("hawFilmAsp", FM["t_peak"], 2, "film aspect ratio for the peak at 10 Hz")
put("hawEtaMelt", HW["eta_melt"], 2, "basaltic melt viscosity (input)")
c6 = J("p2_fig06_co2.json")
put("coPhi", 100 * RS["phi"], 2, "aquifer porosity [%] (input)")
put("coPerm", RS["kappa"], 1, "aquifer permeability [m^2] (input)")
put("coPatch", RS["patch_period"], 1, "patch period [m] (input)")
put("coPatchyQKone", c6["1Hz_exact"]["QK_max"], 2, "patchy (exact periodic patches): max Q_K^-1 at 1 Hz")
put("coPatchySone", 100 * c6["1Hz_exact"]["S_at_max"], 2, "patchy (exact): CO2 saturation of the 1 Hz maximum [%]")
put("coPatchyQKten", c6["10Hz_exact"]["QK_max"], 2, "patchy (exact periodic patches): max Q_K^-1 at 10 Hz")
put("coPatchySten", 100 * c6["10Hz_exact"]["S_at_max"], 2, "patchy (exact): CO2 saturation of the 10 Hz maximum [%]")
put("coSquote", 100 * RS["S_quote"], 2, "CO2 saturation at which V_P drops are quoted [%] (input)")
put("geoSpacing", 2 * GTH["L"], 1, "geothermal fracture spacing = 2 L [m] (input)")
put("hawEpsRef", HW["eps_ref"], 1, "reference crack density for the branches (input)")
# ---- fit to Butler's digitized Q_K(f) (repro/paper2/hawaii_fit.py -> build/p2_hawaii_fit.json; added 2026-09-26)
HFT = CF["p2_hawaii_fit"]; hf = J("p2_hawaii_fit.json"); HP, HWd = hf["primary"], hf["wide"]
MD = hf["digitize_meta"]
put("hawFitLo", HFT["band_fit"][0], 1, "fit band low [Hz] (input)")
put("hawFitHi", HFT["band_fit"][1], 2, "fit band high [Hz] (input)")
put("hawFitWideHi", HFT["band_fit_wide"][1], 2, "sensitivity band high [Hz] (input)")
put("hawCorrHz", HFT["corr_Hz"], 1, "correlation length for n_eff [Hz] (input)")
put("hawCorrAlt", HFT["corr_Hz_alt"], 1, "alternative correlation length [Hz] (input)")
put("hawDQK", HFT["dQ_dig"]["Q_K"], 1, "digitizing error of Q_K (input, from the digitizer)")
put("hawDQmu", HFT["dQ_dig"]["Q_mu"], 1, "digitizing error of Q_mu (input, from the digitizer)")
put("hawQframe", HFT["Q_frame"], 2, "censoring level: ML Q_K curve on the frame line (input)")
put("hawDAICexcl", HFT["dAIC_excl"], 2, "dAIC above which a model is called excluded (input)")
put("hawDigWin", HFT["f_win"], 1, "half-width of the window for the digitized 10 Hz values [Hz] (input)")
put("hawDigDF", hf["df_Hz"], 2, "spacing of the digitized curves [Hz]")
put("hawEpsMax", HW["eps_scan"][1], 1, "largest crack density allowed in the fit (input)")
put("hawPhiMaxPct", 100 * HW["phi_max"], 2, "largest melt fraction allowed for film squirt [%] (input)")
put("hawDigRmsA", MD["rms_linear_px"]["A"], 2, "rms of a linear-in-Q axis at the gridlines, panel A [px]")
put("hawDigRmsB", MD["rms_linear_px"]["B"], 1, "rms of a linear-in-Q axis at the gridlines, panel B [px]")
put("hawDigSqrtMin", min(MD["rms_sqrt_px"].values()), 2, "rms of a sqrt(Q) axis at the gridlines, smaller panel [px]")
put("hawDigQpx", MD["Q_per_px"]["B"], 2, "Q per pixel (both panels)")
put("hawDigCyan", MD["checks"]["cyan_line_A"], 3, "Butler's Q_mu = 650 line read back")
put("hawDigRedA", MD["checks"]["red_line_A"], 3, "red reference line (nominal 500) read back")
put("hawDigRedB", MD["checks"]["red_line_B"], 3, "red reference line (nominal 300) read back")
put("hawRefCyan", MD["nominal"]["cyan_line_A"], 3, "Butler's cyan Q_mu line (stated value)")
put("hawRefRedA", MD["nominal"]["red_line_A"], 3, "red line of panel A (gridline value)")
put("hawRefRedB", MD["nominal"]["red_line_B"], 3, "red line of panel B (gridline value)")
D10 = hf["digitized_10Hz"]
put("hawDigMLQK", D10["MaunaLoa_Q_K"], 2, "digitized ML Q_K, mean over 9.5-10.5 Hz")
put("hawDigMLQmu", D10["MaunaLoa_Q_mu"], 3, "digitized ML Q_mu, mean over 9.5-10.5 Hz")
put("hawDigKIQK", D10["Kilauea_Q_K"], 2, "digitized KI Q_K, mean over 9.5-10.5 Hz")
put("hawDigKIQmu", D10["Kilauea_Q_mu"], 2, "digitized KI Q_mu, mean over 9.5-10.5 Hz")
put("hawDigShareML", 100 * hf["share_digitized_10Hz"]["MaunaLoa"], 2, "ML bulk share from the digitized 10 Hz values [%]")
put("hawDigShareKI", 100 * hf["share_digitized_10Hz"]["Kilauea"], 2, "KI bulk share from the digitized 10 Hz values [%]")
for tag, vol in (("ML", "MaunaLoa"), ("KI", "Kilauea")):
    R, RW = HP[vol]["models"], HWd[vol]["models"]
    put(f"hawNeff{tag}", HP[vol]["n_eff"], 2, f"{vol}: effective number of independent points (primary)")
    put(f"hawN{tag}", HP[vol]["n"], 2, f"{vol}: number of digitized points in the fit (primary)")
    put(f"hawAcf{tag}", HP[vol]["acf_Hz"], 2, f"{vol}: residual autocorrelation length of the power-law fit [Hz]")
    put(f"hawAlpha{tag}", HP[vol]["alpha_power"], 2, f"{vol}: power-law exponent, primary band")
    put(f"hawAlpha{tag}wide", HWd[vol]["alpha_power"], 2, f"{vol}: power-law exponent, 3-25 Hz")
    put(f"hawConst{tag}", R["constant"]["dAIC"], 2, f"{vol}: dAIC of constant Q_K (primary)")
    put(f"hawConst{tag}wide", RW["constant"]["dAIC"], 2, f"{vol}: dAIC of constant Q_K (3-25 Hz)")
    put(f"hawConst{tag}two", hf["primary_corr2"][vol]["constant"]["dAIC"], 2, f"{vol}: dAIC of constant Q_K, 2 Hz correlation")
    put(f"hawConst{tag}ev", hf["primary_events"][vol]["constant"]["dAIC"], 2, f"{vol}: dAIC of constant Q_K, n_eff = number of events")
    put(f"hawFilm{tag}ev", hf["primary_events"][vol]["film squirt"]["dAIC"], 2, f"{vol}: dAIC of film squirt, n_eff = number of events")
    put(f"hawPatchy{tag}ev", hf["primary_events"][vol]["patchy gas"]["dAIC"], 2, f"{vol}: dAIC of patchy gas, n_eff = number of events")
    put(f"hawMisfitPow{tag}", R["power law"]["misfit_factor"], 2, f"{vol}: rms misfit factor of the power law")
    put(f"hawPowAIC{tag}", R["power law"]["dAIC"], 2, f"{vol}: dAIC of the power law")
SGL = ("water squirt", "gas squirt", "melting-freezing")
RM, RMW, RK, RKW = HP["MaunaLoa"]["models"], HWd["MaunaLoa"]["models"], HP["Kilauea"]["models"], HWd["Kilauea"]["models"]
put("hawPatchyFitML", RM["patchy gas"]["dAIC"], 2, "ML: dAIC patchy (primary)")
put("hawPatchyFitMLwide", RMW["patchy gas"]["dAIC"], 3, "ML: dAIC patchy (3-25 Hz)")
put("hawFilmFitML", RM["film squirt"]["dAIC"], 3, "ML: dAIC film squirt (primary)")
put("hawFilmFitMLwide", RMW["film squirt"]["dAIC"], 3, "ML: dAIC film squirt (3-25 Hz)")
put("hawFilmFitMLshear", RM["film squirt"]["shear_ratio_median"], 2, "ML: film squirt own Q_S^-1 / observed (median)")
put("hawSglAICLo", min(RM[k]["dAIC"] for k in SGL), 2, "ML: dAIC of single-relaxation candidates, low")
put("hawSglAICHi", max(RM[k]["dAIC"] for k in SGL), 2, "ML: dAIC of single-relaxation candidates, high")
put("hawSglAICwideHi", max(RMW[k]["dAIC"] for k in SGL), 1, "ML: dAIC of single-relaxation candidates, 3-25 Hz, high")
put("hawSglPeakLo", min(RM[k]["f_peak"] for k in SGL), 2, "ML: peak frequency of the single-relaxation fits, low [Hz]")
put("hawSglPeakHi", max(RM[k]["f_peak"] for k in SGL), 2, "ML: peak frequency of the single-relaxation fits, high [Hz]")
put("hawSglCensLo", min(min(RM[k]["Q_censored_pred"]) for k in SGL), 2, "ML: Q_K of the single-relaxation fits where the curve is on the frame, low")
put("hawSglCensHi", max(max(RM[k]["Q_censored_pred"]) for k in SGL), 2, "ML: same, high")
put("hawCensFLo", min(HP["MaunaLoa"]["f_cens"]), 2, "ML: censored band low [Hz]")
put("hawCensFHi", max(HP["MaunaLoa"]["f_cens"]), 2, "ML: censored band high [Hz]")
put("hawMeltTauFitML", RM["melting-freezing"]["time"], 2, "ML: fitted reaction time [s]")
put("hawWsqShearFit", RM["water squirt"]["shear_ratio_median"], 2, "ML: water squirt own Q_S^-1 / observed (median)")
put("hawWsqShearFitMax", RM["water squirt"]["shear_ratio_max"], 3, "ML: water squirt own Q_S^-1 / observed (max)")
put("hawGsqShearFit", RM["gas squirt"]["shear_ratio_median"], 2, "ML: gas squirt own Q_S^-1 / observed (median)")
put("hawGsqShearFitMax", RM["gas squirt"]["shear_ratio_max"], 2, "ML: gas squirt own Q_S^-1 / observed (max)")
CAND = ("patchy gas",) + SGL + ("film squirt",)
put("hawKIcandMax", max(RK[k]["dAIC"] for k in CAND if k != "patchy gas"), 2,
    "KI: largest dAIC among the candidates other than patchy saturation (primary)")
put("hawPatchyFitKI", RK["patchy gas"]["dAIC"], 2, "KI: dAIC patchy (primary)")
put("hawPatchyTwoMin", min(hf["primary_corr2"][v]["patchy gas"]["dAIC"] for v in ("MaunaLoa", "Kilauea")), 2,
    "smallest dAIC of patchy saturation with a 2 Hz correlation length")
put("hawKIwideWsq", RKW["water squirt"]["dAIC"], 3, "KI: dAIC water squirt, 3-25 Hz")
put("hawKIwideGsq", RKW["gas squirt"]["dAIC"], 3, "KI: dAIC gas squirt, 3-25 Hz")
put("hawKIshearMax", max(RK[k]["shear_ratio_median"] for k in ("water squirt", "gas squirt", "film squirt")), 2,
    "KI: largest squirt own Q_S^-1 / observed (median)")
put("hawTwoMax", max(max(v["dAIC"] for k, v in hf["primary_corr2"][vol].items() if k != "patchy gas")
                     for vol in ("MaunaLoa", "Kilauea")), 2,
    "largest dAIC of any model other than patchy saturation with a 2 Hz correlation length")
put("coVPuniTen", 100 * c6["10Hz"]["VP_drop_uniform_S10"], 2, "V_P drop at 10% CO2, uniform [%]")
put("coVPpatTen", 100 * c6["10Hz_exact"]["VP_drop_S10"], 2, "V_P drop at 10% CO2, patchy (exact) 10 Hz [%]")
put("coVPpatFull", 100 * c6["10Hz_exact"]["VP_drop_full"], 2, "largest V_P drop, patchy (exact) 10 Hz [%]")
put("coVPfull", 100 * c6["10Hz"]["VP_drop_uniform_full"], 2, "V_P drop at full CO2 saturation [%]")
put("coJohnsonErr", 100 * c6["johnson_vs_exact"], 2, "max |Q_Johnson/Q_exact - 1| where Q > peak/10 [%]")
put("coKc", RS["K_c"] / 1e9, 2, "CO2 bulk modulus [GPa] (input)")
put("coKw", RS["K_w"] / 1e9, 3, "water bulk modulus [GPa] (input)")
G6 = c6["geothermal"]
put("geoP", GTH["P_MPa"], 2, "isobar [MPa] (input)")
put("geoTlo", G6["T_lo"], 3, "temperature range low [K] (input)")
put("geoThi", G6["T_hi"], 3, "temperature range high [K] (input)")
put("geoTpc", G6["T_pc"], 3, "pseudo-critical temperature (max c_p, IAPWS-95) [K]")
put("geoKfRatio", G6["Kf_ratio"], 2, "liquid/supercritical fluid modulus ratio")
put("geoEtaRatio", G6["eta_ratio"], 2, "liquid/supercritical viscosity ratio")
put("geoKfLiq", G6["Kf_liquid"] / 1e9, 2, "fluid modulus at T low [GPa]")
put("geoKfSup", G6["Kf_super"] / 1e9, 2, "fluid modulus at T high [GPa]")
put("geoPerm", GTH["kappa"], 1, "fracture-crust permeability [m^2] (input)")
put("geoQKliqTen", G6["10Hz"]["QK_liquid"], 2, "Q_K^-1 at 10 Hz, liquid")
put("geoQKsupTen", G6["10Hz"]["QK_super"], 2, "Q_K^-1 at 10 Hz, supercritical")
put("geoDropTen", G6["10Hz"]["drop"], 2, "Q_K^-1 drop factor at 10 Hz")
put("geoDropOne", G6["1Hz"]["drop"], 2, "Q_K^-1 drop factor at 1 Hz")
put("geoVPdropTen", 100 * G6["10Hz"]["VP_drop"], 2, "V_P drop at 10 Hz [%]")
put("geoIsoDrop", G6["iso"]["drop"], 2, "Q_K^-1 drop factor at 10 Hz, isothermal pore fluid")
put("geoIsoDip", G6["iso"]["dip"], 2, "isothermal: Q_K^-1(supercritical end)/minimum near T_pc")
put("geoIsoTmin", G6["iso"]["T_at_min"], 3, "isothermal: temperature of the Q_K^-1 minimum [K]")
put("geoCpCvMax", G6["cp_cv_max"], 2, "largest c_p/c_v on the isobar")
put("geoPdeep", G6["deep"]["P_MPa"], 2, "deeper isobar [MPa] (input)")
put("geoDeepDrop", G6["deep"]["drop"], 2, "Q_K^-1 drop factor at 10 Hz, deeper isobar, adiabatic")
put("geoDeepDropIso", G6["deep"]["drop_iso"], 2, "Q_K^-1 drop factor at 10 Hz, deeper isobar, isothermal")
m9 = J("p2_fig09s_mush.json"); SL = m9["sills"]
put("mushRedLo", 100 * MS["obs_reduction"][0], 2, "observed isotropic V_S reduction, Wu et al. 2023 [%] (input)")
put("mushRedHi", 100 * MS["obs_reduction"][1], 2, "observed isotropic V_S reduction, Maguire et al. 2022 [%] (input)")
put("mushRA", 100 * MS["obs_RA"], 2, "observed radial anisotropy [%] (input)")
_ip = m9["implied_phi"]
_lo = [v[f"{1 - MS['obs_reduction'][0]:.2f}"] for v in _ip.values() if v[f"{1 - MS['obs_reduction'][0]:.2f}"]]
_hi = [v[f"{1 - MS['obs_reduction'][1]:.2f}"] for v in _ip.values() if v[f"{1 - MS['obs_reduction'][1]:.2f}"]]
put("mushPhiLoTwenty", 100 * min(_lo), 2, "implied melt at 20% reduction, softest texture [%]")
put("mushPhiHiTwenty", 100 * max(_lo), 2, "implied melt at 20% reduction, stiffest texture [%]")
put("mushPhiLoThirty", 100 * min(_hi), 2, "implied melt at 30% reduction, softest texture [%]")
put("mushPhiHiThirty", 100 * max(_hi), 2, "implied melt at 30% reduction, stiffest texture [%]")
put("mushCrackMaxRed", m9["cracks"]["max_iso_reduction_on_20pct_locus"], 2, "aligned cracks: max V_S reduction on the 20% anisotropy locus [%]")
_th = math.radians(30.0)
put("mushSqrtDis", 100 / (1.5 + 2 * (1 - math.sin(_th))) ** 2, 2, "square-root law disaggregation (psi = 0) at 30 deg [%]")
put("mushZeta", m9["cracks"]["zeta"], 1, "aligned share of the crack population (prototype value)")
put("mushRAtol", 100 * MS["RA_tol"], 1, "tolerance on the anisotropy [%] (input)")
put("mushGmax", SL["G_ratio_max_for_RA"], 2, "stiffest sill G/G_s that can give 20% anisotropy")
put("mushPhiSillEq", 100 * SL["phi_sill_for_Gmax"]["equilibrium"], 3, "sill melt fraction for G_max, equilibrium closure [%]")
put("mushPhiSillPow", 100 * SL["phi_sill_for_Gmax"]["power"], 2, "sill melt fraction for G_max, power closure [%]")
put("mushFminTwenty", 100 * SL["f_range_both20"][0], 2, "least sill volume fraction meeting 20% + 20% [%]")
put("mushFminThirty", 100 * SL["f_range_both30"][0], 2, "least sill volume fraction meeting 20% + 30% [%]")
put("mushBulkTwenty", 100 * SL["bulk_melt_min20"], 2, "least bulk melt, 20% anisotropy + 20% reduction [%]")
put("mushBulkThirty", 100 * SL["bulk_melt_min30"], 2, "least bulk melt, 20% anisotropy + 30% reduction [%]")

# ---- measured frames of the two field applications (added 2026-09-26): inputs and the Gassmann-derived frames
from gsmq.poro import frame_from_velocities as _ffv
_Kd, _Gd = _ffv(HW["V_P"], HW["V_P"] / HW["VpVs_ML"], HW["rho"], HW["K_s"], HW["K_w"], HW["phi"])
put("hawVP", HW["V_P"] / 1e3, 3, "V_P at 6-9 km beneath the summits [km/s] (input, Lin et al. 2014)")
put("hawRho", HW["rho"], 2, "density at 6-9 km [kg/m3] (input)")
put("hawPhiPct", 100 * HW["phi"], 1, "porosity at 6-9 km [%] (input, inferred from density)")
put("hawKs", HW["K_s"] / 1e9, 3, "grain K_s [GPa] (input)")
put("hawGs", HW["G_s"] / 1e9, 2, "grain G_s [GPa] (input)")
put("hawKdry", _Kd / 1e9, 2, "drained K of the Hawaiian frame, Gassmann inversion [GPa]")
put("hawGdry", _Gd / 1e9, 2, "drained G of the Hawaiian frame = rho V_S^2 [GPa]")
put("hawKw", HW["K_w"] / 1e9, 2, "pore water K_f at 6-9 km [GPa] (input)")
put("hawKg", HW["K_g"] / 1e9, 2, "exsolved CO2 K_f at 6-9 km [GPa] (input)")
put("hawPerm", HW["kappa"], 1, "permeability at 6-9 km [m^2] (input)")
_Kr, _Gr = _ffv(RS["V_P"], RS["V_S"], RS["rho"], RS["K_s"], RS["K_w"], RS["phi"])
put("coVP", RS["V_P"] / 1e3, 3, "Utsira brine-saturated V_P [km/s] (input)")
put("coVS", RS["V_S"], 2, "Utsira brine-saturated V_S [m/s] (input)")
put("coKdry", _Kr / 1e9, 2, "Utsira drained K, Gassmann inversion [GPa]")
put("coGdry", _Gr / 1e9, 2, "Utsira drained G = rho V_S^2 [GPa]")
put("coPtop", RS["P_top"] / 1e6, 2, "Utsira top pressure [MPa] (input)")
put("coTtop", RS["T_top"] - 273.15, 2, "Utsira top temperature [C] (input)")
put("coVPlayer", RS["V_P_CO2_layer"], 3, "V_P of the thin CO2 layer at Sleipner [m/s] (literature)")
put("coVPlayerDrop", 100 * (1 - RS["V_P_CO2_layer"] / RS["V_P"]), 2, "its drop relative to the brine-saturated V_P [%]")
# ---- robustness (repro/paper2/robustness.py -> build/p2_robustness.json; SI Table S2)
_rb = {r["id"]: r for r in J("p2_robustness.json")["claims"]}
put("robN", len(_rb), 2, "number of claims tested")
put("robHold", sum(r["holds_all"] for r in _rb.values()), 1, "claims that hold over every one-at-a-time variation")
_RG = tomllib.loads((ROOT / "config" / "p2_ranges.toml").read_text())
put("robAdiabLo", _rb["adiabatic"]["q_min"], 2, "adiabatic factor f_a, lowest over the ranges")
put("robAdiabHi", _rb["adiabatic"]["q_max"], 2, "adiabatic factor f_a, highest over the ranges")
put("robGateLo", _rb["gate"]["q_min"], 2, "compressibility-gate ratio, lowest over the ranges")
put("robGateHi", _rb["gate"]["q_max"], 2, "compressibility-gate ratio, highest over the ranges")
_fl = {(r["id"], f["key"], f["side"]): f["threshold"] for r in _rb.values() for f in r["flips"]}
_tab = {(r["id"], f["key"]): f["table"] for r in _rb.values() for f in r["flips"]}
for (cid, key, side), thr in _fl.items():
    tag = "rob" + "".join(w.capitalize() for w in (cid + "_" + key + "_" + side).replace(".", "_").split("_") if w.isalpha())
    _e = _RG[_tb].get({"eta_melt_hi": "eta_melt"}.get(key, key), {}) if (_tb := _tab[(cid, key)]) in _RG else {}
    put(tag, thr * _e.get("scale", 1.0), 2,
        f"threshold of {key} ({side}) beyond which claim '{cid}' fails [{_e.get('unit', '-')}]")
put("robShareLo", 100 * _rb["share"]["q_min"], 2, "ML bulk share, lowest over the ranges [%]")
put("robShareHi", 100 * _rb["share"]["q_max"], 2, "ML bulk share, highest over the ranges [%]")
put("robThermoHi", _rb["thermo"]["q_max"], 2, "thermoelastic bound / melting-freezing peak, highest over the ranges")
put("robWaterHi", _rb["water"]["q_max"], 2, "water squirt own Q_S^-1 / observed, highest over the ranges")
put("robWaterLo", _rb["water"]["q_min"], 2, "water squirt own Q_S^-1 / observed, lowest over the ranges")
put("robGasHi", _rb["gas"]["q_max"], 2, "gas squirt own Q_S^-1 / observed, highest over the ranges")
put("robSupercritLo", _rb["supercrit"]["q_min"], 2, "supercritical drop factor, lowest over the ranges")
put("robCoSLo", 100 * _rb["co2"]["q_min"], 2, "patchy: CO2 saturation of the 10 Hz maximum, lowest [%]")
put("robCoSHi", 100 * _rb["co2"]["q_max"], 2, "patchy: CO2 saturation of the 10 Hz maximum, highest [%]")
# claims as now stated (bounds, conditions, parameter-dependent verdicts; robustness.STATED)
_st = {k: r.get("stated", {}) for k, r in _rb.items()}
put("robStated", sum(bool(v.get("holds")) for v in _st.values()), 1, "claims that hold as stated in the text")
put("robBound", sum(v.get("kind") == "bound" for v in _st.values()), 1, "claims stated as a bound over the ranges")
put("robCond", sum(v.get("kind") == "cond" for v in _st.values()), 1, "claims stated only within a condition")
put("robDep", sum(v.get("kind") == "dependent" for v in _st.values()), 1, "verdicts stated as parameter-dependent")
put("robGateCrit", _rb["gate"]["criterion"], 2, "compressibility gate: strict criterion on the peak ratio")
put("robGatedryHiPct", 100 * _rb["gatedry"]["q_max"], 2, "volatile-free melt: largest peak (H/K) Q_P^-1 Q_K (stack loss as bulk loss / ML target) over the ranges [%]")
put("robGatedryFactor", 1 / _rb["gatedry"]["q_max"], 2, "volatile-free melt: least factor below the ML target over the ranges")
put("robGatedryCritPct", 100 * _rb["gatedry"]["criterion"], 1, "volatile-free melt: strict criterion [% of target]")
put("robSupercritCrit", _rb["supercrit"]["criterion"], 2, "supercritical drop: strict criterion (factor)")
put("robWaterPhiLowPct", 100 * _fl[("water", "phi", "low")], 2, "porosity [%] below which water squirt fails the shear test")
# Biot global-flow frequencies (SI S3.3; final review 2026-11-27)
from gsmq.poro import biot_frequency as _fb
_BI, _WF, _BX = CF["p2_biot"], CF["p2_wiff"], CF["bulk_example"]
_kap_band = _WF["phi_band"] ** 3 * _WF["d_grain"] ** 2 / _WF["C_perm"]
put("biotFreqMelt", _fb(_WF["eta_melt"], _WF["phi_band"], _BI["rho_melt"], _kap_band, _BI["tortuosity"]), 1,
    "Biot frequency, melt-band fabric [Hz]")
put("biotFreqCrust", _fb(_BX["fluids"]["H2O"]["eta_f"], _BX["phi"], _BI["rho_water"], _BX["kappa"], _BI["tortuosity"]), 1,
    "Biot frequency, water-saturated fractured crust [Hz]")
put("biotFreqUtsira", _fb(CF["p2_reservoir"]["eta_w"], CF["p2_reservoir"]["phi"], _BI["rho_water"], CF["p2_reservoir"]["kappa"],
                          _BI["tortuosity"]), 1, "Biot frequency, Utsira Sand with brine [Hz]")


def _put_opt(name, v, sig, note):
    put(name, float("nan") if v is None else v, sig, note, latex=r"\text{none}" if v is None else None)


_put_opt("robFilmLo", _rb["film"]["q_min"], 2, "film squirt: least melt fraction reaching the ML target, lowest over the ranges [%]")
_put_opt("robFilmHi", _rb["film"]["q_max"], 2, "film squirt: least melt fraction reaching the ML target, highest over the ranges [%]")
put("robFilmPhiCrit", _rb["film"]["criterion"], 2, "film squirt: claim 'only above this melt fraction' [%]")
_put_opt("robAsthsquirtLo", _rb["asthsquirt"]["q_min"], 2, "asthenosphere: melt fraction matching the ratio where one exists, lowest [%]")
_put_opt("robAsthsquirtHi", _rb["asthsquirt"]["q_max"], 2, "asthenosphere: melt fraction matching the ratio where one exists, highest [%]")


def main():
    B.mkdir(exist_ok=True)
    lines = ["% AUTO-GENERATED by repro/paper2_numbers.py -- do not edit.\n"]
    for k, v in NUMS.items():
        lines.append(f"\\newcommand{{\\p{k[0].upper()}{k[1:]}}}{{\\ensuremath{{{v['latex']}}}}}  % {v['note']}\n")
    (B / "numbers_paper2.tex").write_text("".join(lines))
    (B / "numbers_paper2.json").write_text(json.dumps(NUMS, indent=1))
    for k, v in NUMS.items():
        print(f"{k:<14} {v['latex']:<22} {v['note']}")


if __name__ == "__main__":
    main()
    if "--snapshot" in sys.argv:
        (ROOT / "repro" / "expected_numbers_paper2.json").write_text(json.dumps(NUMS, indent=1))
        print("snapshot updated")
