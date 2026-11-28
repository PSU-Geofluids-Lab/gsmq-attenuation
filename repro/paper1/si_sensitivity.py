"""
Paper 1 SI -- olivine parameter sensitivity of the PREM LVZ temperature (SI Table S3).

Question: how much does the in-situ LVZ temperature inferred from PREM (Q_mu = 80, long-period band)
move when one parameter of the broadband olivine model (OlivineJF10, JF10 bg_only) is changed?

Parameters (names as in gsmq.vbr_reference.JF10["bg_only"] / gsmq.vbr_reference.GU0_OL):
    E       activation energy                      (relative change)
    Vstar   activation volume V*                   (absolute change)
    alf     band exponent alpha                    (absolute change)
    DeltaB  relaxation strength of the band        (relative change)
    m_a     grain-size exponent of the band        (absolute change)
    GU0     unrelaxed shear modulus G_U (STP value; G_U(T,P) shifts by the same amount) (relative)
One parameter at a time, +/- the stated step, all others (including the reference-state times
tau_LR, tau_HR, tau_MR at T_R, P_R, d_R) fixed, i.e. WITHOUT refitting the JF10 laboratory data.

For each perturbed model we recompute, exactly as repro/paper1/inversion_ql6_prem.py does:
  (1) the full grid posterior of T (grain size log-uniform on d_prior_mm, one band-level datum
      ln Q^-1 = <ln Q^-1_model>_band, sigma = sig_lnQ, T grid up to the dry solidus) -> posterior mean;
  (2) the temperature at fixed d = 5 mm that matches the datum (band-averaged ln Q^-1), by root finding;
  (3) the change of band-averaged ln Q^-1 at the baseline state (T_5mm, P, 5 mm), and the linearised
      temperature shift  dT_lin = -d ln Q^-1 / (d ln Q^-1/dT)  (the "via dlnQ/dT" estimate).
Baseline check: the unperturbed posterior mean must equal build/inversion_ql6_prem.json.

Outputs: build/p1_si_sensitivity.json, build/p1_si_sensitivity.tex (a LaTeX table body + macros)
Run (from the repository root):  python repro/paper1/si_sensitivity.py [--tex-only]   (~4 min on 12 cores)
"""
from __future__ import annotations
import copy, json, multiprocessing as mp, pathlib, sys, time, tomllib
import numpy as np
from scipy.optimize import brentq

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import gsmq  # noqa: E402
from gsmq.inversion import grid_posterior  # noqa: E402
from gsmq import vbr_reference as vr  # noqa: E402

C = tomllib.loads((ROOT / "config" / "params.toml").read_text())["real_data"]
FIT = "bg_only"
NTAU = 100                                     # as in inversion_ql6_prem.py
f = np.logspace(np.log10(C["f_band"][0]), np.log10(C["f_band"][1]), C["n_f"])
w = 2 * np.pi * f
Tg = np.arange(*C["T_grid"])
dg = np.logspace(np.log10(C["d_prior_mm"][0] * 1e-3), np.log10(C["d_prior_mm"][1] * 1e-3), 25)
D_FIX = 5e-3
CAP_WINDOW = 50.0                              # [K] 'near the solidus cap' diagnostic
Q_OBS = C["Q_PREM"]

# (key, LaTeX symbol, kind, step, unit label for the value column, scale for display)
PERTURB = [
    ("E", r"$E$", "rel", 0.10, r"kJ\,mol$^{-1}$", 1e-3),
    ("Vstar", r"$V^*$", "abs", 5e-6, r"cm$^3$\,mol$^{-1}$", 1e6),
    ("alf", r"$\alpha$", "abs", 0.02, "", 1.0),
    ("DeltaB", r"$\Delta_B$", "rel", 0.10, "", 1.0),
    ("m_a", r"$m_a$", "abs", 0.10, "", 1.0),
    ("GU0", r"$G_U$", "rel", 0.02, "GPa", 1e-9),
]
BASE_P = copy.deepcopy(vr.JF10[FIT])
BASE_GU0 = vr.GU0_OL


def base_value(key):
    return BASE_GU0 if key == "GU0" else BASE_P[key]


def _apply(key=None, value=None):
    """Set one parameter in the gsmq transcription tables (restored by _apply())."""
    vr.JF10[FIT] = copy.deepcopy(BASE_P)
    vr.GU0_OL = BASE_GU0
    if key == "GU0":
        vr.GU0_OL = value
    elif key is not None:
        vr.JF10[FIT][key] = value


def lnq_band(T, d):
    m = gsmq.OlivineJF10(T=T, P=C["P"], d=d, fit=FIT, ntau=NTAU)
    return float(np.log(m.Qinv(w)).mean())


def run(case):
    key, value = case
    _apply(key, value)
    try:
        lnQ = np.array([[lnq_band(T, d) for T in Tg] for d in dg])
        ll = -0.5 * ((lnQ - np.log(1 / Q_OBS)) / C["sig_lnQ"]) ** 2
        g = grid_posterior(ll, Tg, dg, None, normalize="marginal")        # gsmq.inversion
        pT, mu, sd = g["pT"], g["T_mean"], g["T_sd"]
        top = float(pT[Tg > Tg[-1] - CAP_WINDOW].sum())     # mass within CAP_WINDOW of the solidus cap
        target = np.log(1 / Q_OBS)
        try:
            T5 = brentq(lambda T: lnq_band(T, D_FIX) - target, 1200.0, 2400.0, xtol=1e-6)
        except ValueError:
            T5 = float("nan")
        return dict(key=key, value=value, T_mean=mu, T_sd=sd, mass_near_cap=top, T_d5=T5)
    finally:
        _apply()


def lnq_at(key, value, T, d=D_FIX):
    _apply(key, value)
    try:
        return lnq_band(T, d)
    finally:
        _apply()


def main():
    t0 = time.time()
    cases = [(None, None)]
    for key, _, kind, step, _, _ in PERTURB:
        v0 = base_value(key)
        for sgn in (-1, 1):
            cases.append((key, v0 * (1 + sgn * step) if kind == "rel" else v0 + sgn * step))
    with mp.get_context("fork").Pool(min(len(cases), mp.cpu_count())) as pool:
        res = pool.map(run, cases)
    base = res[0]
    ref = json.loads((ROOT / "build" / "inversion_ql6_prem.json").read_text())["PREM"]["T_mean"]
    base_check = abs(base["T_mean"] - ref)
    T5 = base["T_d5"]
    # d ln Q^-1 / dT at the baseline state (central difference, 1 K)
    dlnq_dT = (lnq_at(None, None, T5 + 1.0) - lnq_at(None, None, T5 - 1.0)) / 2.0
    lnq0 = lnq_at(None, None, T5)
    rows = []
    for i, (key, sym, kind, step, unit, scale) in enumerate(PERTURB):
        lo, hi = res[1 + 2 * i], res[2 + 2 * i]
        row = dict(key=key, symbol=sym, kind=kind, step=step, base=base_value(key), unit=unit, scale=scale)
        for tag, r in (("minus", lo), ("plus", hi)):
            dlnq = lnq_at(key, r["value"], T5) - lnq0
            row[tag] = dict(value=r["value"], dlnQinv=dlnq, dT_lin=-dlnq / dlnq_dT,
                            dT_d5=r["T_d5"] - T5, dT_mean=r["T_mean"] - base["T_mean"],
                            T_sd=r["T_sd"], mass_near_cap=r["mass_near_cap"])
        rows.append(row)
    out = dict(description=__doc__.strip().splitlines()[1], Q_PREM=Q_OBS, P=C["P"], f_band=C["f_band"],
               d_fixed=D_FIX, baseline=dict(T_mean=base["T_mean"], T_sd=base["T_sd"], T_d5=T5,
                                            dlnQinv_dT=dlnq_dT, mass_near_cap=base["mass_near_cap"]),
               baseline_check_vs_inversion_json_K=base_check, rows=rows, runtime_s=time.time() - t0)
    (ROOT / "build").mkdir(exist_ok=True)
    (ROOT / "build" / "p1_si_sensitivity.json").write_text(json.dumps(out, indent=1))
    write_tex(out)
    print(json.dumps(out, indent=1))
    if base_check > 1e-6:
        raise SystemExit(f"baseline posterior mean differs from inversion_ql6_prem.json by {base_check} K")


def _fmt_val(row):
    v = row["base"] * row["scale"]
    return f"{v:.3g}" if row["key"] != "alf" else f"{v:.3f}"


def _fmt_step(row):
    if row["kind"] == "rel":
        return rf"$\pm{100 * row['step']:.0f}$\,\%"
    s = row["step"] * row["scale"]
    return rf"$\pm{s:g}$"


def _e(v):
    return "0" if v == 0 else rf"{v:.0e}".replace("e", r"\times10^{") + "}"


def _pm(a, b, fmt):
    return f"${fmt(a)}$ / ${fmt(b)}$"


def write_tex(out):
    sgn0 = lambda x: f"{x:+.0f}" if abs(x) >= 0.5 else "0"          # noqa: E731
    sgn2 = lambda x: f"{x:+.2f}" if abs(x) >= 0.005 else "0"         # noqa: E731
    L = ["% AUTO-GENERATED by repro/paper1/si_sensitivity.py -- do not edit.",
         "% Olivine (JF10 bg_only) parameter sensitivity of the PREM LVZ temperature.",
         rf"\newcommand{{\nSensTbase}}{{{out['baseline']['T_mean']:.0f}}}",
         rf"\newcommand{{\nSensTfive}}{{{out['baseline']['T_d5']:.0f}}}",
         rf"\newcommand{{\nSensDlnQdT}}{{{1e3 * out['baseline']['dlnQinv_dT']:.1f}\times10^{{-3}}}}",
         rf"\newcommand{{\nSensDfix}}{{{1e3 * out['d_fixed']:.0f}}}",
         rf"\newcommand{{\nSensBaseCheck}}{{{_e(out['baseline_check_vs_inversion_json_K'])}}}",
         r"\newcommand{\sensitivityrows}{%"]
    for r in out["rows"]:
        m, p = r["minus"], r["plus"]
        unit = f" ({r['unit']})" if r["unit"] else ""
        L.append(f"{r['symbol']}{unit} & {_fmt_val(r)} & {_fmt_step(r)} & "
                 f"{_pm(m['dlnQinv'], p['dlnQinv'], sgn2)} & {_pm(m['dT_lin'], p['dT_lin'], sgn0)} & "
                 f"{_pm(m['dT_d5'], p['dT_d5'], sgn0)} & {_pm(m['dT_mean'], p['dT_mean'], sgn0)} \\\\")
    L.append("}")
    # largest |posterior shift| for the text
    big = max(out["rows"], key=lambda r: max(abs(r["minus"]["dT_mean"]), abs(r["plus"]["dT_mean"])))
    L.append(rf"\newcommand{{\nSensMaxShift}}{{{max(abs(big['minus']['dT_mean']), abs(big['plus']['dT_mean'])):.0f}}}")
    L.append(rf"\newcommand{{\nSensMaxParam}}{{{big['symbol']}}}")
    cap = max(max(r["minus"]["mass_near_cap"], r["plus"]["mass_near_cap"]) for r in out["rows"])
    L.append(rf"\newcommand{{\nSensMaxCapMass}}{{{100 * cap:.0f}}}")
    L.append(rf"\newcommand{{\nSensCapWindow}}{{{CAP_WINDOW:.0f}}}")
    L.append(rf"\newcommand{{\nSensBaseCapMass}}{{{100 * out['baseline']['mass_near_cap']:.0f}}}")
    (ROOT / "build" / "p1_si_sensitivity.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    if "--tex-only" in sys.argv:                 # re-format from the saved JSON (no recomputation)
        write_tex(json.loads((ROOT / "build" / "p1_si_sensitivity.json").read_text()))
    else:
        main()
