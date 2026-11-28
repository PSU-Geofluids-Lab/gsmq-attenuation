"""
repro/paper_numbers.py -- compute every number quoted in Paper 1 from gsmq + config/params.toml.

Writes
    build/numbers_paper1.tex   \\newcommand{\\nXxx}{value}   (the manuscript quotes these macros)
    build/numbers_paper1.json  {name: {value, latex, note}}  (regression-tested in tests/)

Olivine and melt numbers use the Paper-1 models (OlivineJF10, MushJF10) at stated (T, P, d). The
retired v1 models (OlivineModel, MushModel) appear ONLY in macros prefixed `vOne`, for the paragraph
that explains why v1's mantle checks failed.

Inputs: config/params.toml, config/paper1_inputs.toml (Paper-1 inputs not in params.toml), plus the JSON written by the worked examples in repro/paper1/
(`make examples` first; `make numbers` does both).

Run:  python repro/paper_numbers.py [--snapshot]      (from the repository root)
"""
from __future__ import annotations
import json, math, pathlib, re, sys, tomllib
import numpy as np
from scipy.optimize import brentq

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gsmq  # noqa: E402
from gsmq.vbr_reference import JF10  # noqa: E402

CFG = tomllib.loads((ROOT / "config" / "params.toml").read_text())
P1CFG = tomllib.loads((ROOT / "config" / "paper1_inputs.toml").read_text())
BUILD = ROOT / "build"
R_GAS = 8.314
W = lambda f: 2 * np.pi * np.asarray(f, float)   # noqa: E731

NUMS: dict[str, dict] = {}
TAGS = {1100: "OneOneHundred", 1200: "TwelveHundred", 1273: "Tref", 1300: "ThirteenHundred",
        1400: "FourteenHundred", 1500: "FifteenHundred", 1600: "SixteenHundred", 1700: "SeventeenHundred"}


def latex_num(v: float, sig: int = 2) -> str:
    """Scientific notation for |v|<1e-2 or >=1e4, else fixed with `sig` significant figures."""
    if v == 0 or not math.isfinite(v):
        return str(v)
    e = math.floor(math.log10(abs(v)))
    if -2 <= e < 4:
        dec = max(sig - 1 - e, 0)
        return f"{v:.{dec}f}"
    mant = v / 10**e
    if abs(round(mant, sig - 1)) >= 10:            # 9.96e-16 -> 1.0e-15, not "10\times10^{-16}"
        mant /= 10; e += 1
    return f"{mant:.{sig - 1}f}\\times10^{{{e}}}"


def put(name: str, value: float, sig: int = 2, note: str = "", latex: str | None = None):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"macro name must be letters only: {name}")
    NUMS[name] = dict(value=float(value), latex=latex if latex is not None else latex_num(value, sig),
                      note=note)


def put_K(name, value, note=""):
    put(name, value, 4, note, latex=f"{value:.0f}")


def put_K10(name, value, note=""):
    """Temperatures with ~100 K uncertainty: quoted to the nearest 10 K."""
    put(name, value, 4, note, latex=f"{round(value, -1):.0f}")


def latex_plain(v: float) -> str:
    """Numbers as typed in prose: plain decimal for 1e-3 <= |v| < 1e5, else (m x) 10^e."""
    v = float(v)
    if v == 0:
        return "0"
    if 1e-3 <= abs(v) < 1e5:
        return f"{v:.6g}"
    e = math.floor(math.log10(abs(v)))
    ms = f"{v / 10**e:.3g}"
    return f"10^{{{e}}}" if ms == "1" else f"{ms}\\times10^{{{e}}}"


def put_g(name, value, note=""):
    """A model input or setting quoted as typed (no rounding beyond 6 significant figures)."""
    put(name, value, 6, note, latex=latex_plain(value))


def mm_range(key):
    """'0.3-100 mm' -> (0.3, 100.0): grain-size prior labels used as keys in the example JSON."""
    lo, hi = re.fullmatch(r"([\d.]+)-([\d.]+) mm", key).groups()
    return float(lo), float(hi)


def script_env(path):
    """Top-level constants of a repro script (simple assignments evaluated with numpy only; nothing is
    imported or run), so the text quotes the settings the script actually uses."""
    import ast
    env = dict(np=np)
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            try:
                val = eval(compile(ast.Expression(node.value), str(path), "eval"), env)  # noqa: S307
            except Exception:
                continue
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    env[tgt.id] = val
                elif isinstance(tgt, ast.Tuple) and isinstance(val, tuple):
                    for n_, v_ in zip(tgt.elts, val):
                        if isinstance(n_, ast.Name):
                            env[n_.id] = v_
    return env


def load_json(name):
    p = BUILD / name
    if not p.exists():
        raise FileNotFoundError(f"{p} missing -- run `make examples` before `make numbers`")
    return json.loads(p.read_text())


# ------------------------------------------------------------------ olivine (OlivineJF10)
jc = CFG["jf10"]
JP = JF10[jc["fit"]]
P0, d0, Ts = jc["P"], jc["d"], jc["T_sens"]


def ol(T, P=P0, d=d0):
    return gsmq.OlivineJF10(T=T, P=P, d=d, fit=jc["fit"], ntau=jc["ntau"])


def q_ol(T, f, P=P0, d=d0):
    return float(ol(T, P, d).Qinv(W([f]))[0])


alpha, m_a, H = JP["alf"], JP["m_a"], JP["E"] + P0 * JP["Vstar"]
put("olAlpha", alpha, 3, "JF10 bg_only band exponent")
put("olEkJ", JP["E"] / 1e3, 3, "activation energy [kJ/mol]", latex=f"{JP['E']/1e3:.0f}")
put("olVstar", JP["Vstar"] * 1e6, 2, "activation volume [cm^3/mol]")
put("olHkJ", H / 1e3, 3, "activation enthalpy E+PV* at P_ref [kJ/mol]", latex=f"{H/1e3:.0f}")
put("olMa", m_a, 3, "grain-size exponent of the band times")
put("olPref", P0 / 1e9, 2, "reference pressure [GPa]")
put("olDref", d0 * 1e3, 1, "reference grain size [mm]")
put_K("jfCalTmin", jc["cal_T"][0], "JF10 calibration T min [K]"); put_K("jfCalTmax", jc["cal_T"][1], "JF10 calibration T max [K]")
put("jfCalP", jc["cal_P"] / 1e9, 1, "JF10 calibration pressure [GPa]")
put("jfCalDmin", jc["cal_d_um"][0], 2, "JF10 calibration grain size min [um]"); put("jfCalDmax", jc["cal_d_um"][1], 2, "max [um]")
put("jfCalDcoarse", jc["cal_d_coarse_um"], 3, "JF10 coarse specimen 6328 grain size [um]")
assert Ts in jc["T_list"] and TAGS[int(Ts)] == "SixteenHundred", "macros *SixteenHundred assume T_sens = 1600 K"
put_K("olTsens", Ts, "reference temperature of the LVZ state (sensitivities, spectrum, tides) [K]")
put("olGUSixteen", ol(Ts).G_U / 1e9, 3, "anharmonic G_U at 1600 K, P_ref [GPa]")
for T in jc["T_list"]:
    tag = TAGS[int(T)]
    put(f"olQinvBody{tag}", q_ol(T, jc["f_body"]), 2, f"Q^-1(1 Hz, {T:.0f} K, P_ref, d_ref)")
    put(f"olQinvSurf{tag}", q_ol(T, jc["f_surf"]), 2, f"Q^-1(0.01 Hz, {T:.0f} K, P_ref, d_ref)")
put("olSurfBodyRatio", q_ol(Ts, jc["f_surf"]) / q_ol(Ts, jc["f_body"]), 2,
    "Q^-1(0.01 Hz)/Q^-1(1 Hz) at T_sens")
# no truncated-band roll-over: Q^-1(f_surf) must increase with T over the grid of [olivine_monotone]
_mono = P1CFG["olivine_monotone"]["T_grid"]
_Tg = np.arange(_mono[0], _mono[1] + 0.5 * _mono[2], _mono[2])
put_K("olMonoTmin", _Tg[0], "roll-over check grid: T min [K]"); put_K("olMonoTmax", _Tg[-1], "T max [K]")
put_K("olMonoTstep", _mono[2], "roll-over check grid: T step [K]")
put_g("fSurf", jc["f_surf"], "long-period (surface-wave) reference frequency [Hz]")
put_g("fBody", jc["f_body"], "body-wave reference frequency [Hz]")
_q = np.array([q_ol(T, jc["f_surf"]) for T in _Tg])
put("olMonotoneMinStep", float(np.min(np.diff(np.log(_q)))), 2,
    "min d ln Q^-1 per T step of the grid, f_surf (>0: no roll-over)")

# temperature sensitivity (in-band analytic alpha H / R T^2 vs numerical)
k_an = alpha * H / (R_GAS * Ts**2)
k_num = (math.log(q_ol(Ts + 1, jc["f_surf"])) - math.log(q_ol(Ts - 1, jc["f_surf"]))) / 2
put("olSensAnalytic", k_an, 2, "dlnQ^-1/dT = alpha(E+PV*)/RT^2 at T_sens [1/K]")
put("olSensNumeric", k_num, 2, "numerical dlnQ^-1/dT at T_sens, 0.01 Hz [1/K]")
put_K("olSigmaTFixedD", jc["dlnQ_uncert"] / k_num, "sigma_T [K] from 10% Q^-1 at KNOWN d (no trade-off)")
# grain size and the T-d trade-off
_ds = np.logspace(np.log10(jc["d_range"][0]), np.log10(jc["d_range"][1]), 7)
put("olGrainSlopeAnalytic", -alpha * m_a, 2, "dlnQ^-1/dln d = -alpha m_a (in band)")
put("olGrainSlopeSurf", np.polyfit(np.log(_ds), np.log([q_ol(Ts, jc["f_surf"], d=d) for d in _ds]), 1)[0], 2,
    "numerical dlnQ^-1/dln d at T_sens, 0.01 Hz")
put_K("olTradeoff", m_a * R_GAS * Ts**2 / H, "dT/dln d at fixed Q [K per e-fold d], = m_a R T^2/(E+PV*)")

# tides: M2 at the LVZ state
tc = CFG["tides"]
qm2 = q_ol(tc["T"], tc["f_M2"])
put("tideQinvMTwo", qm2, 2, "Q^-1 at M2, LVZ state (JF10 incl. Maxwell)")
put_K("tideQMTwo", 1 / qm2, "Q at M2, LVZ state")
put("tideSeisRatio", qm2 / q_ol(tc["T"], jc["f_surf"]), 2, "Q^-1(M2)/Q^-1(0.01 Hz) at LVZ state")
put("olEtaSixteen", ol(Ts).eta_ss, 2, "steady-state (Maxwell) viscosity at 1600 K, P_ref, d_ref [Pa s]")
_m16 = ol(Ts)
put("olTauH", _m16.tau_H, 2, "long-period band edge tau_H at 1600 K, P_ref, d_ref [s]")
put("olTauL", _m16.tau_L, 2, "short-period band edge tau_L at 1600 K, P_ref, d_ref [s]")
put("olTauM", _m16.tau_M, 2, "Maxwell time tau_M at 1600 K, P_ref, d_ref [s]")
put("olMv", JP["m_v"], 2, "grain-size exponent of the Maxwell time")
# JF10 reference state of the time scaling tau_i = tau_iR (d/d_R)^m_i exp[(E+PV*)/RT - (E+P_R V*)/RT_R]
put_K("jfTR", JP["TR"], "JF10 scaling reference temperature T_R [K]")
put("jfPR", JP["PR"] / 1e9, 1, "JF10 scaling reference pressure P_R [GPa]")
put("jfDR", JP["dR"], 3, "JF10 scaling reference grain size d_R [um]")
put("jfTauLR", JP["Tau_LR"], 1, "band short-period edge tau_L at the JF10 reference state [s]")
put("jfTauHR", JP["Tau_HR"], 1, "band long-period edge tau_H at the JF10 reference state [s]")
put("jfTauMR", JP["Tau_MR"], 2, "Maxwell time tau_M at the JF10 reference state [s]")
put("tidePeriodMTwo", 1 / CFG["tides"]["f_M2"], 2, "M2 period [s]")
put("jfCalPeriodMin", jc["cal_periods_s"][0], 2, "JF10 calibration period min [s]")
put("jfCalPeriodMax", jc["cal_periods_s"][1], 2, "JF10 calibration period max [s]")

# ------------------------------------------------------------------ melt (MushJF10)
mc = CFG["mush_jf10"]


def q_mush(phi, f, T=mc["T"], P=P0, d=d0):
    return float(gsmq.MushJF10(phi=phi, T=T, P=P, d=d, ntau=jc["ntau"]).Qinv(W([f]))[0])


import inspect  # noqa: E402
_msig = inspect.signature(gsmq.MushJF10).parameters
put_g("mushLambda", _msig["c_mu"].default, "MushJF10 melt softening Lambda (code default c_mu)")
put_g("mushAlphaPhi", _msig["alpha_phi"].default, "MushJF10 melt weakening of relaxation times alpha_phi (code default)")
put_K("mushT", mc["T"], "temperature of the melt examples [K]")
put_g("mushPhiFivePct", 100 * mc["phi_list"][2], "largest melt fraction of the melt examples [%]")
put_g("mushFTen", mc["f_list"][2], "highest frequency of the melt examples [Hz]")
for phi, tag in zip(mc["phi_list"], ("One", "Two", "Five")):
    for f, ftag in zip(mc["f_list"], ("Surf", "Body", "Ten")):
        put(f"mushEnh{tag}{ftag}", q_mush(phi, f) / q_mush(0.0, f), 3,
            f"Q^-1(phi={phi})/Q^-1(0) at {f} Hz, {mc['T']:.0f} K, P_ref, d_ref")
_q5 = q_mush(0.05, jc["f_surf"])
_Teq = brentq(lambda T: q_ol(T, jc["f_surf"]) - _q5, mc["T"], mc["T"] + 400)
put_K("mushTEquivFive", _Teq - mc["T"], "melt-free warming [K] giving the same Q^-1(0.01 Hz) as 5% melt")
put("mushTEquivMismatch", abs(q_mush(0.05, jc["f_body"]) / q_ol(_Teq, jc["f_body"]) - 1) * 100, 2,
    "mismatch [%] of that equivalence at 1 Hz (melt = pure time shift in Q)")
put("mushPhiDouble", brentq(lambda p: q_mush(p, jc["f_surf"]) / q_mush(0.0, jc["f_surf"]) - 2.0, 1e-4, 0.19),
    2, "phi at which Q^-1(0.01 Hz) doubles (MushJF10)")

# ------------------------------------------------------------------ bulk example
bc = CFG["bulk_example"]


def meso(fluid, kappa=None):
    fl = bc["fluids"][fluid]
    return gsmq.MesoscopicFlowModel(bc["K_dry"], bc["K_s"], bc["phi"], fl["K_f"], fl["eta_f"],
                                    bc["kappa"] if kappa is None else kappa, bc["L"])


fgrid = np.logspace(-7, 3, 20001)
peaks = {}
for fl in ("H2O", "CO2"):
    s = meso(fl)
    q = s.Qinv(W(fgrid)); peaks[fl] = q.max()
    t = fl.replace("H2O", "Water").replace("CO2", "Co")
    put(f"bulk{t}Cu", s.C_u / 1e9, 3, "undrained (Gassmann) modulus [GPa]")
    put(f"bulk{t}Delta", s.Delta_n.sum() / 1e9, 3, "relaxation strength alpha_B^2 M [GPa] (ideal-drain upper bound)")
    put(f"bulk{t}TauOne", s.tau_1, 3, "lowest-mode relaxation time 4L^2/(pi^2 D) [s]")
    put(f"bulk{t}FPeak", fgrid[q.argmax()], 2, "frequency of max Q_K^-1 [Hz]")
    put(f"bulk{t}QinvPeak", q.max(), 2, "max Q_K^-1")
put("bulkAlphaB", 1 - bc["K_dry"] / bc["K_s"], 3, "Biot coefficient 1 - K_dry/K_s")
put_g("bulkKdry", bc["K_dry"] / 1e9, "drained frame bulk modulus [GPa]")
put_g("bulkKs", bc["K_s"] / 1e9, "grain bulk modulus [GPa]")
put_g("bulkPhiPct", 100 * bc["phi"], "porosity [%]")
put_g("bulkKappa", bc["kappa"], "permeability [m^2]")
put_g("bulkSpacing", 2 * bc["L"], "fracture spacing 2L [m]")
put_g("bulkWaterEta", bc["fluids"]["H2O"]["eta_f"], "water viscosity [Pa s]")
put_g("bulkCoKf", bc["fluids"]["CO2"]["K_f"] / 1e9, "CO2 bulk modulus [GPa]")
put_g("bulkCoEta", bc["fluids"]["CO2"]["eta_f"], "CO2 viscosity [Pa s]")
put("bulkPeakRatio", peaks["H2O"] / peaks["CO2"], 2, "peak Q_K^-1 water/CO2")
put("bulkDeltaRatio", meso("H2O").Delta_n.sum() / meso("CO2").Delta_n.sum(), 2, "Delta water/CO2")
fk = [fgrid[meso("H2O", k).Qinv(W(fgrid)).argmax()] for k in bc["kappa_sweep"]]
put("bulkPeakShiftPerDecadeKappa", (fk[-1] / fk[0]) ** (1 / 2), 3, "peak-frequency factor per decade of kappa")
# Fig. 8a: GSM (Prony) expansion vs the exact slab solution over the plotted band (repro/paper1/fig08_bulk_example.py)
_fb8 = np.logspace(-6, 2, 801)
_dev8 = max(float(np.max(np.abs(meso(fl_).Qinv(2 * np.pi * _fb8) / (lambda M: M.imag / M.real)(
    meso(fl_).modulus_exact(2 * np.pi * _fb8)) - 1))) for fl_ in ("H2O", "CO2"))
put_g("bulkNmodes", meso("H2O").tau_n.size, "number of Prony modes of the mesoscopic-flow GSM")
put("bulkGsmMaxDevPct", 100 * _dev8, 1, "max |Q_K^-1(GSM)/Q_K^-1(exact slab) - 1| [%], H2O and CO2, 1e-6-1e2 Hz")

# ------------------------------------------------------------------ mantle consistency checks (JF10)
mk = CFG["mantle_checks"]
dlo, dhi = jc["d_range"]


def T_for(qinv, f, P, d, lo=800.0, hi=2100.0):
    return brentq(lambda T: q_ol(T, f, P, d) - qinv, lo, hi)


for _k, _t in (("pilab_P", "pilabP"), ("eilon_P", "eilonP"), ("nomelt_P", "nomeltP"), ("antarctic_P", "antP")):
    put(_t, mk[_k] / 1e9, 2, f"assumed pressure for the {_k.split('_')[0]} check [GPa]")
put("dRangeLo", dlo * 1e3, 1, "grain-size range lower bound [mm]"); put("dRangeHi", dhi * 1e3, 2, "upper [mm]")
# observations of the consistency checks (config [mantle_checks], cited in the text)
put_g("pilabQinvObsLo", mk["pilab_Qinv_obs"][0], "PI-LAB observed Q^-1, low (Saikia et al. 2021)")
put_g("pilabQinvObsHi", mk["pilab_Qinv_obs"][1], "PI-LAB observed Q^-1, high")
put_g("pilabTCLo", round(mk["pilab_T"][0] - 273.15, 2), "PI-LAB temperature, low [deg C]")
put_g("pilabPerLo", round(1 / mk["pilab_f"][1]), "PI-LAB surface-wave period, low [s]")
put_g("pilabPerHi", round(1 / mk["pilab_f"][0]), "PI-LAB surface-wave period, high [s]")
put_g("pilabTCHi", round(mk["pilab_T"][1] - 273.15, 2), "PI-LAB temperature, high [deg C]")
put_g("nomeltQObsLo", mk["nomelt_Q_obs"][0], "NoMelt asthenospheric Q_S, low (Russell & Dalton 2022)")
put_g("nomeltQObsHi", mk["nomelt_Q_obs"][1], "NoMelt asthenospheric Q_S, high")
put_g("eilonQinvObsLo", mk["eilon_Qinv_obs"][0], "ridge-axis observed Q^-1, low (Eilon & Abers 2017)")
put_g("eilonQinvObsHi", mk["eilon_Qinv_obs"][1], "ridge-axis observed Q^-1, high")
put_g("eilonPhiMaxPct", 100 * max(mk["eilon_phi"]), "largest melt fraction tried at the ridge axis [%]")
# PI-LAB: melt-free and 1-3% melt model over the (T, f) box, d in d_range
box = [(T, f, d) for T in mk["pilab_T"] for f in mk["pilab_f"] for d in (dlo, dhi)]
put("pilabMeltFreeLo", min(q_ol(T, f, mk["pilab_P"], d) for T, f, d in box), 2, "melt-free Q^-1 min, PI-LAB box")
put("pilabMeltFreeHi", max(q_ol(T, f, mk["pilab_P"], d) for T, f, d in box), 2, "melt-free Q^-1 max, PI-LAB box")
_mq = [q_mush(p, f, T, mk["pilab_P"], d) for p in mk["pilab_phi"] for T, f, d in box]
put("pilabModelLo", min(_mq), 2, "MushJF10 Q^-1 min over PI-LAB box (phi, T, f, d)")
put("pilabModelHi", max(_mq), 2, "MushJF10 Q^-1 max over PI-LAB box")
qc = 0.5 * sum(mk["pilab_Qinv_obs"])
fc = float(np.sqrt(mk["pilab_f"][0] * mk["pilab_f"][1]))   # geometric centre of the PI-LAB band
put_K("pilabTMeltFreeLo", T_for(qc, fc, mk["pilab_P"], dhi), "melt-free T [K] for PI-LAB centre, d = d_max")
put_K("pilabTMeltFreeHi", T_for(qc, fc, mk["pilab_P"], dlo), "melt-free T [K] for PI-LAB centre, d = d_min")
# Eilon & Abers: MushJF10 cannot reach the observed Q^-1 at plausible melt -> report the maximum
put("eilonModelMax", q_mush(max(mk["eilon_phi"]), 1.0, mk["eilon_T"], mk["eilon_P"], dlo), 2,
    "MushJF10 Q^-1 at Eilon max phi (0.15), 1 Hz, eilon_T, d_min (upper bound of this model)")
# Eilon & Abers with the near-solidus pre-melting model of Yamauchi & Takei (2016) and the direct melt effect of
# Yamauchi & Takei (2024), VBRc xfit_premelt defaults (anelastic and viscous), dry solidus of Hirschmann (2000),
# anharmonic G_U of the JF10 model at the same state; 1 Hz, the reference frequency of the observation.
from gsmq import vbr_bridge as _vbp  # noqa: E402
_sa, _sb, _sc = P1CFG["solidus"]["coeffs"]
_TsE = _sa * (mk["eilon_P"] / 1e9) ** 2 + _sb * (mk["eilon_P"] / 1e9) + _sc + 273.15


def q_premelt_eilon(phi, d, f=1.0, T=mk["eilon_T"], P=mk["eilon_P"]):
    G = float(np.ravel(ol(T, P, d).G_U)[0])
    tau_m = float(np.ravel(_vbp.premelt_viscosity(T, _TsE, P, d, phi))[0]) / G
    return float(_vbp.premelt_yt24_gsm(G, tau_m, T / _TsE, phi).Qinv(W([f]))[0])


_pp = mk["eilon_premelt_phi"]
put("eilonPreTn", mk["eilon_T"] / _TsE, 3, "T/T_solidus at the ridge-axis check (Hirschmann 2000 dry solidus)")
put_g("eilonPrePhiLo", 100 * _pp[0], "pre-melting comparison, lowest melt fraction [%]")
put_g("eilonPrePhiHi", 100 * _pp[1], "pre-melting comparison, highest melt fraction [%]")
put("eilonPreQLo", q_premelt_eilon(_pp[0], dlo), 2, "YT16+YT24 Q^-1 at 1 Hz, ridge-axis state, d_min, lowest phi")
put("eilonPreQHi", q_premelt_eilon(_pp[1], dlo), 2, "YT16+YT24 Q^-1 at 1 Hz, ridge-axis state, d_min, highest phi")
put_g("eilonPreDFine", mk["eilon_premelt_d_fine"] * 1e3, "finer grain size of the pre-melting comparison [mm]")
put("eilonPreQFineLo", q_premelt_eilon(_pp[0], mk["eilon_premelt_d_fine"]), 2, "YT16+YT24 Q^-1 at 1 Hz, ridge-axis state, fine d, lowest phi")
put("eilonPreQFineHi", q_premelt_eilon(_pp[1], mk["eilon_premelt_d_fine"]), 2, "YT16+YT24 Q^-1 at 1 Hz, ridge-axis state, fine d, highest phi")
# NoMelt and Antarctica: melt-free T ranges over (Q, f, d)
Tn = [T_for(1 / Q, f, mk["nomelt_P"], d) for f in mk["nomelt_f"] for Q in mk["nomelt_Q_obs"] for d in (dlo, dhi)]
put_K("nomeltTLo", min(Tn), "melt-free T [K] for NoMelt Q, surface-wave f, d in d_range")
put_K("nomeltTHi", max(Tn))
for key, tag in [("wars_Qinv_obs", "Wars"), ("eant_Qinv_obs", "Eant")]:
    Ta = [T_for(q, f, mk["antarctic_P"], d) for f in mk["antarctic_f"] for q in mk[key] for d in (dlo, dhi)]
    put_K(f"ant{tag}TLo", min(Ta), f"{tag} melt-free T [K], surface-wave f, d in d_range")
    put_K(f"ant{tag}THi", max(Ta))

# ------------------------------------------------------------------ worked examples (repro/paper1 JSON)
th = load_json("thermometry_joint.json")
tt = th["truth"]
put_K("thT", tt["T"], "thermometry example: true temperature [K]")
put_g("thP", tt["P"] / 1e9, "thermometry example: pressure [GPa]")
put_g("thD", tt["d"] * 1e3, "thermometry example: true grain size [mm]")
put_g("thF", tt["f"], "thermometry example: observation frequency [Hz]")
sh = th["anelastic_share"]
ll = th["lowloss_vs_exact"]
_tsh = sorted(int(k) for k in ll)                     # temperatures of the low-loss comparison (also in sh)
_tlo, _thi = str(_tsh[0]), str(_tsh[-1])
assert _tlo in sh and _thi in sh
put_K("thShareTlo", _tsh[0], "thermometry: cold temperature of the anelastic-share / low-loss comparison [K]")
put_K("thShareThi", _tsh[-1], "thermometry: hot temperature [K]")
put("anelShareLo", sh[_tlo]["anelastic_fraction"], 2, "anelastic share of dlnV_S/dT at thShareTlo")
put("anelShareHi", sh[_thi]["anelastic_fraction"], 2, "anelastic share of dlnV_S/dT at thShareThi")
put("dlnVdTAnharm", sh["1600"]["anharmonic"], 2, "anharmonic dlnV_S/dT at 1600 K [1/K]")
put("dlnVdTTotal", sh["1600"]["total"], 2, "total dlnV_S/dT at 1600 K [1/K]")
put("lowLossRatioCold", ll[_tlo]["lowloss"] / ll[_tlo]["exact"], 3, "low-loss/exact V reduction, thShareTlo")
put("lowLossRatioHot", ll[_thi]["lowloss"] / ll[_thi]["exact"], 3, "low-loss/exact V reduction, thShareThi")
# data uncertainties and priors: parsed from the case / prior labels the script writes
_sv = sorted({float(m) for k in th["posteriors"] for m in re.findall(r"V ([\d.]+)%", k)})
_sq = sorted({float(m) for k in th["posteriors"] for m in re.findall(r"Q ([\d.]+)%", k)})
put_g("thSigVlo", _sv[0], "thermometry: V_S uncertainty, small [%]"); put_g("thSigVhi", _sv[-1], "large [%]")
put_g("thSigQlo", _sq[0], "thermometry: Q^-1 uncertainty, small [%]"); put_g("thSigQhi", _sq[-1], "large [%]")
for pl in th["posteriors_by_prior"]:
    lo, hi = mm_range(pl)
    tag = {"0.1-100 mm": "Wide", "1-30 mm": "Seis", "3-10 mm": "Narrow"}[pl]
    put_g(f"thPrior{tag}Lo", lo, f"thermometry: grain-size prior lower bound [mm] ({pl})")
    put_g(f"thPrior{tag}Hi", hi, f"thermometry: grain-size prior upper bound [mm] ({pl})")
_bm = th["T_bias_model_error_K"]
put_g("thGUErrPct", float(re.search(r"G_U \+([\d.]+)%", next(k for k in _bm if k.startswith("V, G_U"))).group(1)),
      "thermometry: G_U error for the bias estimate [%]")
put_g("thRhoErrPct", float(re.search(r"rho \+([\d.]+)%", next(k for k in _bm if k.startswith("V, rho"))).group(1)),
      "thermometry: density error for the bias estimate [%]")
_dass = sorted({float(m) for k in th["T_bias_K"] for m in re.findall(r"assume d=([\d.]+) mm", k)})
put_g("thDAssumeLo", _dass[0], "thermometry: assumed (wrong) grain size, small [mm]")
put_g("thDAssumeHi", _dass[-1], "thermometry: assumed (wrong) grain size, large [mm]")
_fl = next(k for k in th["T_bias_K"] if "law for" in k)
put_g("thFLaw", float(re.match(r"([\d.]+) Hz law", _fl).group(1)), "thermometry: frequency of the wrong anelastic law [Hz]")
assert abs(float(re.search(r"for ([\d.]+) Hz", _fl).group(1)) - tt["f"]) < 1e-12
for pl, ptag in (("0.1-100 mm", "Wide"), ("1-30 mm", ""), ("3-10 mm", "Narrow")):
    po = th["posteriors_by_prior"][pl]
    for key, tag in [("V 0.5%", "VHalf"), ("V 1%", "VOne"), ("Q 10%", "QTen"), ("Q 20%", "QTwenty"),
                     ("V 0.5% + Q 10%", "JointHalfTen"), ("V 1% + Q 20%", "JointOneTwenty")]:
        put_K(f"thSigT{tag}{ptag}", po[key]["T_sd"], f"posterior sd of T [K], {key}, d prior {pl}")
put("thLndSdJoint", th["posteriors"]["V 0.5% + Q 10%"]["lnd_sd"], 2, "posterior sd of ln d, joint V 0.5% + Q 10%, d prior 1-30 mm")
put("thLndSdPrior", th["posteriors"]["V 0.5% + Q 10%"]["lnd_sd_prior"], 2, "prior sd of ln d, 1-30 mm log-uniform")
put_K("thRidgeV", th["ridge_dT_dlnd"]["V"], "dT/dln d at fixed V_S [K]")
put_K("thRidgeQ", th["ridge_dT_dlnd"]["Q"], "dT/dln d at fixed Q [K]")
put_K("thBiasGU", th["T_bias_model_error_K"]["V, G_U +0.5%"], "T bias [K] of V_S thermometry from +0.5% G_U error")
put_K("thBiasRho", th["T_bias_model_error_K"]["V, rho +1%"], "T bias [K] of V_S thermometry from +1% density error")
tb = th["T_bias_K"]
put_K("thBiasDSmall", tb["assume d=2 mm (V)"], "V_S: T bias [K] if d = 2 mm is assumed (truth 5 mm)")
put_K("thBiasDLarge", tb["assume d=12 mm (V)"], "V_S: T bias [K] if d = 12 mm is assumed")
put_K("thBiasDSmallQ", tb["assume d=2 mm (Q)"], "Q: T bias [K] if d = 2 mm is assumed")
put_K("thBiasDLargeQ", tb["assume d=12 mm (Q)"], "Q: T bias [K] if d = 12 mm is assumed")
put_K("thBiasOneHz", tb["1 Hz law for 0.02 Hz V_S"], "T bias [K] from interpreting 0.02 Hz V_S with a 1 Hz law")

idf = load_json("inversion_identifiability.json")
_idenv = script_env(ROOT / "repro" / "paper1" / "inversion_identifiability.py")
put_K("idT", idf["truth"]["T"], "identifiability example: true temperature [K]")
put_g("idP", idf["truth"]["P"] / 1e9, "identifiability example: pressure [GPa]")
put_g("idD", idf["truth"]["d"] * 1e3, "identifiability example: true grain size [mm]")
put_g("idNf", len(idf["f_obs_Hz"]), "identifiability example: number of data frequencies")
put_g("idFmin", round(min(idf["f_obs_Hz"]), 12), "lowest data frequency [Hz]")
put_g("idFmax", round(max(idf["f_obs_Hz"]), 12), "highest data frequency [Hz]")
put_g("idSigPct", 100 * idf["sig_log"], "identifiability: log noise of the seismic data [%]")
put_g("idSigMTwoPct", 100 * _idenv["sig_m2"], "identifiability: log uncertainty of the M2 datum [%]")
put_g("idNboot", _idenv["n_boot"], "identifiability: number of noise realisations per smoothing weight")
_idpri = {mm_range(k): k for k in idf["T_sd_by_prior"]}
assert tuple(idf["d_prior_mm"]) in _idpri
for (lo, hi), k in _idpri.items():
    tag = "Seis" if [lo, hi] == list(idf["d_prior_mm"]) else ("Wide" if hi / lo > 60 else "Narrow")
    put_g(f"idPrior{tag}Lo", lo, f"identifiability: grain-size prior lower bound [mm] ({k})")
    put_g(f"idPrior{tag}Hi", hi, f"identifiability: grain-size prior upper bound [mm] ({k})")
put_K("idRidge", idf["ridge_dT_dlnd"], "T-d ridge slope dT/dln d [K], seismic band")
put_K("idSigTSeis", idf["T_seismic_only_sd"], "T sd [K], seismic band only, d prior 1-30 mm")
put_K("idSigTMTwo", idf["T_with_M2_sd"], "T sd [K], seismic + M2")
put("idMTwoRidgeVar", 100 * idf["M2_Qinv_variation_along_ridge"], 2, "variation of Q^-1(M2) along the seismic ridge [%]")
for pl, tag in (("0.3-100 mm", "Wide"), ("3-10 mm", "Narrow")):
    put_K(f"idSigT{tag}", idf["T_sd_by_prior"][pl]["T_sd"], f"T sd [K], seismic band, d prior {pl}")
put_K("idEdgeBias", idf["prior_edge_bias"]["T=1450 K, d=1.2 mm"]["bias"], "posterior-mean bias [K], truth near prior edge")
fb = idf["form_by_smoothing"]
for sm, tag in (("0.003", "Weak"), ("0.03", "Mid"), ("0.3", "Strong")):
    put(f"idTide{tag}Lo", fb[sm]["m2_ratio_q16"], 2, f"16th pct of predicted/true Q^-1(M2), smoothing {sm}")
    put(f"idTide{tag}Hi", fb[sm]["m2_ratio_q84"], 2, f"84th pct of predicted/true Q^-1(M2), smoothing {sm}")
    put(f"idOut{tag}", fb[sm]["relsd_out"], 2, f"rel. sd of out-of-window strength, smoothing {sm}")
    put(f"idIn{tag}", fb[sm]["relsd_in"], 2, f"rel. sd of in-window strength, smoothing {sm}")

# ---- main-text synthetic inversion at several noise levels (repro/paper1/fig_synth_inversion.py, [p1_synth_inv])
sy = load_json("fig_synth_inversion.json")
syc = CFG["p1_synth_inv"]
_syLev = {0.01: "One", 0.05: "Five", 0.2: "Twenty"}
assert [round(s, 6) for s in sy["noise"]] == [round(s, 6) for s in syc["noise"]] and set(syc["noise"]) <= set(_syLev)
_syLam = dict(zip(("Mod", "Str"), syc["lam"]))
assert sy["truth"] == dict(T=jc["T_sens"], P=jc["P"], d=jc["d"])
put_g("syNf", syc["n_f"], "synthetic inversion: number of data frequencies")
put_g("syFmin", syc["f_band"][0], "synthetic inversion: lowest data frequency [Hz]")
put_g("syFmax", syc["f_band"][1], "synthetic inversion: highest data frequency [Hz]")
put_g("syPerMin", 1 / syc["f_band"][1], "synthetic inversion: shortest data period [s]")
put_g("syPerMax", 1 / syc["f_band"][0], "synthetic inversion: longest data period [s]")
for s in syc["noise"]:
    put_g(f"syNoise{_syLev[s]}", 100 * s, "synthetic inversion: noise level (sd of ln Q^-1) [%]")
put_g("syNdraw", syc["n_draw"], "synthetic inversion: noise realisations per level")
put_g("syNmodes", syc["n_modes"], "synthetic inversion: modes on the fixed log-tau grid")
put_g("syTauMin", syc["tau_grid"][0], "synthetic inversion: tau grid, shortest [s]")
put_g("syTauMax", syc["tau_grid"][1], "synthetic inversion: tau grid, longest [s]")
put("syWinLo", sy["window_s"][0], 2, "sensitivity window 1/(2 pi f_max) [s]")
put("syWinHi", sy["window_s"][1], 2, "sensitivity window 1/(2 pi f_min) [s]")
for tag, lam in _syLam.items():
    put_g(f"syLam{tag}", lam, f"smoothness weight in chi^2 units (w = lambda sigma), {tag}")
put_g("syFHi", syc["f_out_hi"], "short-period extrapolation frequency [Hz]")
_chis = [v["chi2_median"] for v in sy["spectrum"].values()]
put("syChiMin", min(_chis), 1, "min over noise levels and weights of the median chi^2 per datum")
put("syChiMax", max(_chis), 1, "max of the same")
for s in syc["noise"]:
    for tag, lam in _syLam.items():
        v = sy["spectrum"][f"{s:g}|{lam:g}"]
        L = _syLev[s]
        put(f"syRmsIn{tag}{L}", 100 * v["rms_in_median"], 2,
            f"median rms of ln(Q_fit/Q_true) in the data band [%], noise {100*s:g}%, weight {tag}")
        for key, qt in (("M2", "MTwo"), ("f_hi", "Hi"), ("annual", "Yr")):
            lo, _, hi = v["Q_ratio_out"][key]
            put(f"syQ{qt}{tag}{L}Lo", lo, 2, f"16th pct of Q_fit/Q_true at {key}, noise {100*s:g}%, weight {tag}")
            put(f"syQ{qt}{tag}{L}Hi", hi, 2, f"84th pct of Q_fit/Q_true at {key}, noise {100*s:g}%, weight {tag}")
        for key, jt in (("1 day", "Day"), ("1 yr", "Yr")):
            lo, _, hi = v["J_ratio_out"][key]
            put(f"syJ{jt}{tag}{L}Lo", lo, 2, f"16th pct of J_fit/J_true at {key}, noise {100*s:g}%, weight {tag}")
            put(f"syJ{jt}{tag}{L}Hi", hi, 2, f"84th pct of J_fit/J_true at {key}, noise {100*s:g}%, weight {tag}")
_sys = sy["state"]
put_g("syDPriorLo", _sys["d_prior_mm"][0], "synthetic inversion: grain-size prior, low [mm]")
put_g("syDPriorHi", _sys["d_prior_mm"][1], "synthetic inversion: grain-size prior, high [mm]")
put_K("syRidge", _sys["ridge_dT_dlnd"], "synthetic inversion: fitted ridge slope dT/dln d [K]")
put_K("syPriorLimited", _sys["prior_limited_T_sd"], "ridge slope x sd of the log-uniform d prior [K]")
put_g("syCredPct", 100 * _sys["cred"], "central credible interval used for the coverage count [%]")
put_g("syCoverageMinPct", 100 * min(v["coverage"] for v in _sys["by_noise"].values()),
      "min over noise levels of the share of draws whose credible interval contains the true T [%]")
for s in syc["noise"]:
    v = _sys["by_noise"][f"{s:g}"]
    put_K(f"sySigT{_syLev[s]}", v["T_sd_median"], f"median posterior sd of T [K], noise {100*s:g}%")
    put(f"syAcross{_syLev[s]}", v["across_ridge_sd_median"], 2, f"median posterior sd across the ridge [K], noise {100*s:g}%")

rd = load_json("inversion_ql6_prem.json")
rc = CFG["real_data"]
put_g("rdQPrem", rc["Q_PREM"], "PREM LVZ Q_S (Dziewonski & Anderson 1981)")
put_g("rdQQlsix", rc["Q_QL6"], "QL6 LVZ Q_S (Durek & Ekstrom 1996)")
put_g("rdSigLnQ", rc["sig_lnQ"], "ASSUMED log-uncertainty of the radial-model Q")
put_g("rdFmin", rc["f_band"][0], "radial-model band, low [Hz]"); put_g("rdFmax", rc["f_band"][1], "high [Hz]")
put_g("rdP", rc["P"] / 1e9, "LVZ pressure of the radial-model inversion [GPa]")
put_g("rdDmin", rc["d_prior_mm"][0], "grain-size prior, low [mm]"); put_g("rdDmax", rc["d_prior_mm"][1], "high [mm]")
put_K("rdTmin", rc["T_grid"][0], "lower bound of the uniform T prior [K]")
put("rdTSolidus", rc["T_solidus"], 4, "dry peridotite solidus at rdP (Hirschmann 2000) [K], quoted to 100 K",
    latex=f"{round(rc['T_solidus'], -2):.0f}")
_dfix = sorted(int(m) for k in rd["PREM"] for m in re.findall(r"^T_at_d(\d+)mm$", k))
put_g("rdDfixLo", _dfix[0], "fixed grain size of the point temperatures, small [mm]")
put_g("rdDfixHi", _dfix[-1], "fixed grain size of the point temperatures, large [mm]")
put_g("rdDbgPeak", int(re.search(r"T_at_d(\d+)mm_bg_peak", next(k for k in rd["PREM"] if k.endswith("_bg_peak"))).group(1)),
      "grain size of the bg_peak calibration-sensitivity temperature [mm]")
put_g("jfDeltaBPeak", JF10["bg_peak"]["DeltaB"], "VBRc band strength Delta_B of the JF10 bg_peak fit")
# pressures at which the olivine calibration is applied in the mantle sections (text: "at P_min-P_max GPa")
_Pused = [mk["pilab_P"], mk["eilon_P"], mk["nomelt_P"], rc["P"], P0, tt["P"], idf["truth"]["P"]]
put_g("mantlePmin", min(_Pused) / 1e9, "lowest pressure of the mantle applications [GPa]")
put_g("mantlePmax", max(_Pused) / 1e9, "highest pressure of the mantle applications [GPa]")
_f6 = (ROOT / "repro" / "paper1" / "fig06_olivine_mantle.py").read_text()
_T6 = [float(x) for x in re.search(r"^Ts = \[([^\]]*)\]", _f6, re.M).group(1).split(",")]
put_K("figSixTmin", min(_T6), "Fig. 6a temperature range, low [K]"); put_K("figSixTmax", max(_T6), "high [K]")
for mdl, tag in [("PREM", "Prem"), ("QL6", "Qlsix")]:
    r = rd[mdl]
    put_K10(f"T{tag}LVZ", r["T_mean"], f"{mdl} LVZ in-situ T posterior mean [K]")
    put_K10(f"T{tag}LVZsd", r["T_sd"], f"{mdl} posterior sd [K]")
    put_K10(f"T{tag}LVZlo", r["T_5"], f"{mdl} 5th percentile [K]")
    put_K10(f"T{tag}LVZhi", r["T_95"], f"{mdl} 95th percentile [K]")
    put_K10(f"T{tag}LVZdThree", r["T_at_d3mm"], f"{mdl} T [K] at d = 3 mm")
    put_K10(f"T{tag}LVZdTen", r["T_at_d10mm"], f"{mdl} T [K] at d = 10 mm")
    put_K10(f"T{tag}LVZbgPeakShift", r["T_at_d5mm_bg_peak"] - r["T_at_d5mm_bg_only"],
          f"{mdl}: T(bg_peak) - T(bg_only) at d = 5 mm [K] (calibration sensitivity)")

dl = load_json("fig05_dislocation.json")
a_sw = dl["amplitude_sweep"]
_bias_keys = sorted((k for k in dl if re.fullmatch(r"bias_\d+MPa", k)), key=lambda k: int(k[5:-3]))
_biases = [int(k[5:-3]) * 1e6 for k in _bias_keys]
assert len(_biases) == 2
_Td, _dd = a_sw["T"], a_sw["d"]
put_K("dislT", _Td, "Fig. 5b-d temperature [K]"); put_g("dislD", _dd * 1e3, "Fig. 5b-d grain size [mm]")
put_g("dislBiasLo", _biases[0] / 1e6, "small bias stress [MPa]"); put_g("dislBiasHi", _biases[1] / 1e6, "large bias stress [MPa]")
assert abs(a_sw["bias"] - _biases[1]) < 1
put_g("dislSweepF", a_sw["f"] * 1e3, "frequency of the amplitude sweep [mHz]")
put_g("dislAmpMin", min(a_sw["sigA"]) / 1e6, "amplitude sweep, smallest sigma_A [MPa]")
put_g("dislAmpMax", max(a_sw["sigA"]) / 1e6, "amplitude sweep, largest sigma_A [MPa]")
_fd = dl[_bias_keys[0]]["f"]
put_g("dislFmin", min(_fd), "small-amplitude Q^-1(f) comparison, lowest frequency [Hz]")
put("dislFmax", max(_fd), 1, "highest frequency [Hz]")
_red = sorted(int(k) for k in dl["stress_dip_final_strain"])
put_g("dislDipMin", _red[0], "smallest stress reduction of Fig. 5a [%]"); put_g("dislDipMax", _red[-1], "largest [%]")
import inspect  # noqa: E402
from gsmq.dislocation import breithaupt_stress_dip_model as _bsd  # noqa: E402
put_K("dislDipT", inspect.signature(_bsd).parameters["T"].default, "Breithaupt stress-dip set-up temperature [K] (code default)")
_dfull = gsmq.DislocationCreep(T=_Td, d=_dd, large_grain=False)
_devf = []
for _b in _biases:
    _tg = _dfull.tangent_gsm(_b)
    for _f in (1e-5, 1e-3):
        _q = _dfull.forced_oscillation_full(_f, 0.02 * _b, _b, ncyc=40, ppc=400)["Qinv"]
        _devf.append(abs(_q / _tg.Qinv(W([_f]))[0] - 1))
put("dislTangentDevFull", 100 * max(_devf), 2, "max |nonlinear/exact tangent - 1| [%], FULL polycrystal, 1e-5 and 1e-3 Hz, both biases")
put("dislTangentDev", 100 * max(dl[k]["max_rel_dev_vs_exact_tangent"] for k in _bias_keys), 2,
    "max |nonlinear/exact tangent GSM - 1| [%], dislFmin-dislFmax, both biases (large-grain)")
put("dislHeinDevTwenty", 100 * dl[_bias_keys[1]]["max_rel_dev_vs_hein_sls"], 2,
    "max |nonlinear/back-stress SLS - 1| [%] at the large bias (low-f flank: missing steady-creep dashpot)")
put("dislHeinDevFive", 100 * dl[_bias_keys[0]]["max_rel_dev_vs_hein_sls"], 2, "same at the small bias [%]")
put("dislQflat", 100 * max(max(v) / min(v) - 1 for v in (a_sw["large-grain"]["Qinv"], a_sw["full polycrystal"]["Qinv"])), 2,
    "max variation of Q^-1 over the amplitude sweep at fixed large bias [%]")
put("dislTHDratio", a_sw["large-grain"]["THD"][-1] / a_sw["large-grain"]["THD"][0], 2, "THD(largest)/THD(smallest amplitude)")

# back-stress linearisation point: SLS at sigma_p = bias vs VBRc's sigma_p = factor x bias (factor from the code)
from gsmq.vbr_reference import BACKSTRESS as _VBS  # noqa: E402
from gsmq.materials import BACKSTRESS_DEFAULTS as _BSD  # noqa: E402
_spf = _VBS["sig_p_sig_dc_factor"]
assert _spf == _BSD["sig_p_factor"], "VBRc sigma_p factor differs between vbr_reference and materials"
put_g("vbrSigPFactor", _spf, "VBRc back-stress linearisation stress sigma_p / bias (Params_Anelastic.m)")
_w3 = W([1e-3]); _b5 = _biases[0] / 1e6
put("linPointRatio", gsmq.BackstressModel(T=_Td, sig_MPa=_b5 / _spf, d=_dd).Qinv(_w3)[0]
    / gsmq.BackstressModel(T=_Td, sig_MPa=_b5, d=_dd).Qinv(_w3)[0], 3,
    "Q^-1(sigma_p = bias)/Q^-1(sigma_p = factor x bias) on the high-f flank: the glide viscosity, hence tau, scales as sigma_p^-2 while Delta barely changes (Hein et al. 2025 chose 0.8 to match their nonlinear model)")

# SCAM (Petit et al. 2024) peak strength, Westerly granite (constant strain rate)
sc = P1CFG["scam"]
_e, _ds, _D = gsmq.SCAMModel().constant_strain_rate(rate=sc["rate"], pc=sc["pc"])
put("scamPeak", float(np.max(_ds)), 4, "SCAM peak differential stress [MPa], Westerly granite", latex=f"{float(np.max(_ds)):.0f}")
put_g("scamPc", sc["pc"] / 1e6, "SCAM confining pressure [MPa]")

from scipy.special import gamma as _gamma  # noqa: E402
from gsmq import vbr_bridge as _vb  # noqa: E402
ac = P1CFG["andrade_prony"]
_fa = np.logspace(np.log10(ac["f_band"][0]), np.log10(ac["f_band"][1]), ac["n_f"]); _wa = W(_fa)
_Ju, _n, _eta = 1 / ac["G_U"], ac["n"], ac["eta"]
_beta = ac["beta_frac"] * _Ju * (2 * np.pi) ** _n / (_gamma(1 + _n) * np.sin(_n * np.pi / 2))
_Qc = _vb.Qinv_from_Jstar(_vb.andrade_Jstar(_wa, _Ju, _beta, _n, _eta))
_ta, _dJa = _vb.andrade_retardation(_beta, _n)
_Qp = _vb.Qinv_from_Jstar(_vb.compliance_prony_Jstar(_wa, _Ju, _dJa, _ta, eta=_eta))
put("andradeProny", 100 * float(np.median(np.abs(_Qp / _Qc - 1))), 1,
    "median |Q_prony/Q_closed - 1| [%], Andrade discretised band over andradeFmin-andradeFmax (andrade_retardation defaults)")
put_g("andradeFmin", ac["f_band"][0], "Andrade Prony check band, low [Hz]"); put_g("andradeFmax", ac["f_band"][1], "high [Hz]")

# ------------------------------------------------------------------ general theory checks
from gsmq.vbr_bridge import premelt_gsm, premelt_Jstar, premelt_X, mxw_gsm, mxw_Jstar, mxw_X, Qinv_from_Jstar  # noqa: E402
_aR = round(alpha, 2)                                   # JF10 band exponent as usually quoted (2 decimals)
_aP = inspect.signature(premelt_Jstar).parameters["alpha_B"].default   # VBRc pre-melting (Yamauchi & Takei 2016)
put_g("alphaRounded", _aR, "JF10 bg_only band exponent rounded to 2 decimals")
put_g("alphaPremelt", _aP, "band exponent alpha_B of the VBRc pre-melting model (code default)")
for a, tag in [(_aR, "Rounded"), (alpha, "Calib")]:
    F = (1 / math.tan(a * math.pi / 2)) / (1 / math.cos(a * math.pi / 2))
    put(f"andradeF{tag}", F, 3, f"cot/sec error factor at alpha={a:.3f}")

src = P1CFG["sum_rule"]
rng = np.random.default_rng(src["seed"])
worst = 0.0
for N in src["N_list"]:
    for _ in range(src["n_rep"]):
        A = rng.normal(size=(N, N)); K = A @ A.T + N * np.eye(N)
        C = rng.normal(size=(N, N)); Hm = C @ C.T + N * np.eye(N)
        B = rng.normal(size=N)
        mdl = gsmq.GSMModel(K, Hm, B, C_u=float(B @ np.linalg.solve(K, B)) * 2)
        exact = float(B @ np.linalg.solve(K, B))
        worst = max(worst, abs(mdl.Delta_n.sum() - exact) / exact)
put("sumRuleWorstRelErr", worst, 1, "max relative sum-rule error, random SPD, N<=sumRuleNmax")
put_g("sumRuleNmax", max(src["N_list"]), "largest number of internal variables in the sum-rule check")

# ------------------------------------------------------------------ narrow-kernel (VBRc) forms vs exact GSM
for a, tag in [(_aR, "TwentySix"), (_aP, "ThirtyEight")]:
    x = math.pi * a / 2
    put(f"secFac{tag}", 1 / math.cos(x), 3, f"sec(pi a/2), a={a}: exact/narrow-kernel loss factor")
    put(f"storFac{tag}", x / math.sin(x), 3, f"(pi a/2)csc(pi a/2), a={a}: exact/narrow-kernel storage factor")
    put(f"kkMismatch{tag}", math.tan(x) / x, 3, f"tan(x)/x = 1/F(a), a={a}: amplitude inconsistency of the pair")
nk = P1CFG["narrow_kernel"]
_Gu, _tm = nk["G_U"], nk["tau_M"]
_p_seis = np.logspace(np.log10(nk["p_band"][0]), np.log10(nk["p_band"][1]), nk["n_p"]); _w = 1 / (_p_seis * _tm)
_Tns = list(nk["Tn"])
_f4 = (ROOT / "repro" / "paper1" / "fig04_narrow_kernel.py").read_text()
assert [float(x) for x in re.findall(r"\((0\.\d+), r\"premelt", _f4)] == _Tns, "fig04 T/T_s differ from config [narrow_kernel]"
put_g("nkTnCold", _Tns[0], "pre-melting T/T_s well below the solidus"); put_g("nkTnNear", _Tns[1], "near the solidus")
put("nkPmax", nk["p_band"][1], 1, "upper end of the seismic-tidal band in normalised period p",
    latex=f"10^{{{round(math.log10(nk['p_band'][1]))}}}")
_j1dev = []
for Tn, tag in zip(_Tns, ("Cold", "Near")):
    _Jap = premelt_Jstar(_w, _Gu, _tm, Tn)
    ap = Qinv_from_Jstar(_Jap)
    _mex = premelt_gsm(_Gu, _tm, Tn, mode="exact")
    ex = _mex.Qinv(_w)
    ca = premelt_gsm(_Gu, _tm, Tn).Qinv(_w)
    _j1dev.append(np.max(np.abs(np.real(1 / _mex.complex_modulus(_w)) / _Jap.real - 1)))
    put(f"premeltExactGap{tag}", 100 * float(np.median(np.abs(ex / ap - 1))), 2,
        f"median |exact/VBRc - 1| [%] premelt, T/Ts={Tn}, p<=nkPmax")
    put(f"premeltCalibMax{tag}", 100 * float(np.max(np.abs(ca / ap - 1))), 2,
        f"max |calibrated/VBRc - 1| [%] premelt, T/Ts={Tn}, p<=nkPmax")
_vdev = []
def _vph(M):                                   # phase velocity up to sqrt(rho): 1/Re sqrt(1/M)
    return 1.0 / np.real(np.sqrt(1.0 / np.asarray(M)))
for Tn in _Tns:
    _J = premelt_Jstar(_w, _Gu, _tm, Tn)
    _vdev.append(np.max(np.abs(_vph(premelt_gsm(_Gu, _tm, Tn).complex_modulus(_w)) / _vph(1.0 / _J) - 1)))
_Jm = mxw_Jstar(_w, _Gu, _tm)
_vdev.append(np.max(np.abs(_vph(mxw_gsm(_Gu, _tm).complex_modulus(_w)) / _vph(1.0 / _Jm) - 1)))
put("calibVmax", 100 * float(max(_vdev)), 2, "max |phase velocity GSM/published - 1| [%], calibrated premelt (both T/Ts) and mxw, p<=nkPmax")
_apm = Qinv_from_Jstar(_Jm)
_mxex = mxw_gsm(_Gu, _tm, mode="exact")
_j1dev.append(np.max(np.abs(np.real(1 / _mxex.complex_modulus(_w)) / _Jm.real - 1)))
put("mxwExactGap", 100 * float(np.median(np.abs(_mxex.Qinv(_w) / _apm - 1))), 2,
    "median |exact/approx - 1| [%] master curve, p<=nkPmax")
put("mxwCalibMax", 100 * float(np.max(np.abs(mxw_gsm(_Gu, _tm).Qinv(_w) / _apm - 1))), 2,
    "max |calibrated/approx - 1| [%] master curve, p<=nkPmax")
put("nkExactJOneMax", 100 * float(max(_j1dev)), 1,
    "max |J1(exact kernels)/J1(narrow kernel) - 1| [%], premelt (both T/Ts) and master curve, p<=nkPmax")
# the calibrated fit excludes modes faster than (factor) x the shortest fitted period; what they would absorb
_fastfac = float(re.search(r"sel = tn >= p_fit\[0\] \* ([0-9.e-]+)", inspect.getsource(premelt_gsm)).group(1))
assert f"p_fit[0] * {_fastfac:g}".replace("0.01", "1e-2") in inspect.getsource(_vb._master_curve_gsm).replace("0.01", "1e-2")
put("nkFastFactor", _fastfac, 1, "calibrated master-curve GSM: modes with tau' < factor x p_fit[0] are excluded",
    latex=f"10^{{{round(math.log10(_fastfac))}}}")


def _fast_share(Xfun, Jfun, taun_min=1e-24, taun_max=1e3, per_decade=12, p_fit=(1e-14, 1e2)):
    """Share of J_U [%] that the calibrated NNLS fit parks in modes faster than _fastfac x p_fit[0] when they
    are NOT excluded (same grid, weights and target as gsmq.vbr_bridge._master_curve_gsm)."""
    from scipy.optimize import nnls
    sig = inspect.signature(premelt_gsm).parameters
    assert (sig["taun_min"].default, sig["taun_max"].default, sig["per_decade"].default, sig["p_fit"].default) == \
        (taun_min, taun_max, per_decade, p_fit)
    n = int(np.ceil(np.log10(taun_max / taun_min) * per_decade)) + 1
    tn = np.logspace(np.log10(taun_min), np.log10(taun_max), n)
    pp = np.logspace(np.log10(p_fit[0]), np.log10(p_fit[1]), 240)
    w = 1.0 / (pp * _tm); Ju = 1.0 / _Gu
    Jt = Jfun(w)
    kern = 1.0 / (1.0 + 1j * w[:, None] * (_tm * tn)[None, :])
    s1, s2 = 1.0 / np.abs(Jt.real), 1.0 / np.abs(Jt.imag)
    A = np.vstack([kern.real * s1[:, None], kern.imag * s2[:, None]])
    b = np.concatenate([(Jt.real - Ju) * s1, (Jt.imag + 1.0 / (w * _tm * _Gu)) * s2])
    dJ, _ = nnls(A, b, maxiter=50 * tn.size)
    return 100 * float(dJ[tn < p_fit[0] * _fastfac].sum() / Ju)


_fs = [_fast_share(None, lambda w, Tn=Tn: premelt_Jstar(w, _Gu, _tm, Tn)) for Tn in _Tns]
_fs.append(_fast_share(None, lambda w: mxw_Jstar(w, _Gu, _tm)))
put("nkFastShareMin", min(_fs), 1, "min over premelt/mxw of the J_U share [%] parked in unconstrained fast modes if allowed")
put("nkFastShareMax", max(_fs), 1, "max of the same [%]")


# ------------------------------------------------------------------ v1 (retired) -- "why v1 failed" only
vc = CFG["v1_olivine"]
VOV = dict(C_u=vc["C_u"], C_relax=vc["C_relax"], alpha=vc["alpha"], tau_min=vc["tau_min"],
           tau_max=vc["tau_max"], N=vc["N"], T_ref=vc["T_ref"], d_ref=vc["d_ref"],
           Ea_R=vc["Ea_J_mol"] / R_GAS, m=vc["m"])


def q_v1(T, f):
    return float(gsmq.OlivineModel(T=T, d=vc["d_ref"], fit=vc["fit"], **VOV).Qinv(W([f]))[0])


put("vOneQinvTrefBody", q_v1(vc["T_ref"], vc["f_body"]), 2, "v1 anchor Q^-1(1 Hz, 1273 K, 3.1 mm)")
put("vOneJFTrefBody", q_ol(vc["T_ref"], vc["f_body"], 0.2e9, vc["d_ref"]), 2,
    "JF10 Q^-1 at the same state (1 Hz, 1273 K, 0.2 GPa, 3.1 mm)")
put_K("vOneTPremLVZ", brentq(lambda T: q_v1(T, vc["f_body"]) - 1 / vc["Q_PREM_LVZ"], 1100, 1700),
      "v1 T [K] matching Q=80 at 1 Hz (lab anchor, 1 Hz: wrong band)")
_Tv = np.arange(1200.0, 1801.0, 5.0)
put_K("vOneRolloverTSurf", _Tv[np.argmax([q_v1(T, vc["f_surf"]) for T in _Tv])],
      "v1: T [K] above which Q^-1(f_surf) decreases with T (truncated-band artefact)")
put_g("vOneFBody", vc["f_body"], "v1 calibration (laboratory) frequency [Hz]")
put_g("vOneFSurf", vc["f_surf"], "v1 roll-over check frequency [Hz]")
put_K("vOneTideQMTwo", 1 / q_v1(tc["v1_T"], tc["f_M2"]), "v1 Q at M2, 1400 K (roll-over artefact)")
vm = CFG["v1_mush"]
VMOV = {k: VOV[k] for k in ("alpha", "tau_min", "tau_max", "N", "T_ref", "d_ref", "Ea_R", "m")}
put("vOneMushEnhFiveBody",
    float(gsmq.MushModel(phi_melt=0.05, T=vm["T"], **VMOV).Qinv(W([1.0]))[0])
    / float(gsmq.MushModel(phi_melt=0.0, T=vm["T"], **VMOV).Qinv(W([1.0]))[0]), 3,
    "v1 Q^-1(5% melt)/Q^-1(0) at 1 Hz (C_relax-ansatz artefact)")


# ------------------------------------------------------------------ final review 2026-11-27 additions
# (1) honest LVZ temperature budget: grain size + datum (posterior sd) and the calibration constants (SI Table)
_sens = json.loads((BUILD / "p1_si_sensitivity.json").read_text())
_shift = {r["key"]: 0.5 * (abs(r["minus"]["dT_mean"]) + abs(r["plus"]["dT_mean"])) for r in _sens["rows"]}
_cal = [v for v in _shift.values() if v > 0]                       # G_U does not move a Q temperature
put_K10("TCalibRSS", math.sqrt(sum(v ** 2 for v in _cal)),
        "root-sum-square of the mean one-parameter shifts of the PREM LVZ temperature over the calibration constants [K]")
put_K10("TVstarShift", _shift["Vstar"], "mean shift of the PREM LVZ temperature for V* +/- 5 cm3/mol [K]")
_sd_gd = NUMS["TPremLVZsd"]["value"]
put_K10("TTotalSd", math.sqrt(_sd_gd ** 2 + sum(v ** 2 for v in _cal)), "grain size + datum and calibration in quadrature [K]")
put_K10("TPriorSd", (rc["T_solidus"] - rc["T_grid"][0]) / math.sqrt(12), "sd of the uniform temperature prior [K]")
# (2) dry solidus at the NoMelt pressure (melt-free model invalid above it)
_a, _b, _c = P1CFG["solidus"]["coeffs"]
_sol = lambda PG: _a * PG ** 2 + _b * PG + _c + 273.15  # noqa: E731
put_K10("nomeltSolidus", _sol(mk["nomelt_P"] / 1e9), "dry peridotite solidus at the NoMelt pressure (Hirschmann 2000) [K]")
put_K10("rdTSolidusCheck", _sol(rc["P"] / 1e9), "Hirschmann solidus at the LVZ pressure, check against rdTSolidus [K]")
# (3) long-period Q^-1 against temperature: where it stops rising (JF10, P_ref, d_ref)
_lp = P1CFG["olivine_long_period"]
_Tl = np.arange(_lp["T_grid"][0], _lp["T_grid"][1] + 0.5 * _lp["T_grid"][2], _lp["T_grid"][2])
for _per, _tag in zip(_lp["periods_s"], ("Yr", "Decade")):
    _ql = np.array([q_ol(T, 1.0 / _per) for T in _Tl])
    put_K10(f"olPeakT{_tag}", float(_Tl[int(np.argmax(_ql))]), f"T of the maximum of Q^-1 at a {_per:.3g} s period (P_ref, d_ref) [K]")
_qm = np.array([q_ol(T, tc["f_M2"]) for T in _Tl])
put("olMonoMTwoMinStep", float(np.min(np.diff(np.log(_qm)))), 2, "min d ln Q^-1 per T step at M2 over the long-period grid (>0: monotonic)")
put_K("olLongTmax", _Tl[-1], "upper end of the long-period check grid [K]")
# (4) Hirth & Kohlstedt (2003) dry diffusion-creep viscosity at the LVZ reference state, for comparison with the JF10
#     Maxwell viscosity (both shear viscosities)
_hk = P1CFG["hk03_diffusion"]
_rate = _hk["A"] * (jc["d"] * 1e6) ** (-_hk["p"]) * math.exp(-(_hk["E"] + jc["P"] * _hk["V"]) / (R_GAS * Ts))  # per MPa
put("hkEta", 1.0 / (_hk["shear_factor"] * _rate * 1e-6), 1, "HK03 dry diffusion-creep shear viscosity at T_sens, P_ref, d_ref [Pa s]")
put("etaJFoverHK", NUMS["olEtaSixteen"]["value"] * _hk["shear_factor"] * _rate * 1e-6, 1,
    "JF10 Maxwell viscosity / HK03 dry diffusion-creep viscosity at the LVZ state")


# ------------------------------------------------------------------ write
def main():
    BUILD.mkdir(exist_ok=True)
    lines = ["% AUTO-GENERATED by repro/paper_numbers.py from config/params.toml -- do not edit.\n"]
    for k, v in NUMS.items():
        lines.append(f"\\newcommand{{\\n{k[0].upper()}{k[1:]}}}{{\\ensuremath{{{v['latex']}}}}}  % {v['note']}\n")
    (BUILD / "numbers_paper1.tex").write_text("".join(lines))
    (BUILD / "numbers_paper1.json").write_text(json.dumps(NUMS, indent=1))
    w = max(len(k) for k in NUMS)
    for k, v in NUMS.items():
        print(f"{k:<{w}}  {v['latex']:<24} {v['note']}")


if __name__ == "__main__":
    main()
    if "--snapshot" in sys.argv:
        (ROOT / "repro" / "expected_numbers_paper1.json").write_text(json.dumps(NUMS, indent=1))
        print("snapshot updated: repro/expected_numbers_paper1.json")
