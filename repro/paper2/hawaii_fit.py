"""
Paper 2, Hawaii: fit the candidate bulk mechanisms to Butler's (2025) digitized Q_K(f) spectra.

Data   data/butler2025_fig4_digitized.csv (repro/paper2/digitize_butler_fig4.py): median Q_K(f), Q_mu(f) of Butler
       (2025, GJI 244, ggaf474, Fig. 4) for Mauna Loa and Kilauea, 0.25 Hz spacing.
Models (for ln Q_K^-1(f); config [p2_hawaii], [p2_phase], [p2_hawaii_fit]):
  constant     Q_K^-1 = c                                       (1 parameter; frequency-independent null)
  power law    Q_K^-1 = A (f/f0)^-alpha                         (2 parameters)
  the five candidates of repro/paper2/fig05b_hawaii.py, each with its strength s and time t free (2 parameters):
  patchy gas (S_g, tau), water squirt (eps, alpha), gas squirt (eps, alpha), melting-freezing (x, tau),
  film melt squirt (phi, alpha_film). Frames, fluids and all other parameters are fixed at their [p2_hawaii] values.
  Model functions are fig05b_hawaii.MECH, except film squirt, evaluated here in compliance form (film_fast).
Misfit Weighted least squares in y = ln Q_K^-1 with per-point variance s0^2 + (dQ/Q)^2: dQ is the absolute
       digitizing error ([p2_hawaii_fit].dQ_dig) and s0 a common scatter of the median curve about a smooth model,
       fitted by maximum likelihood with the model parameters (alternating: weighted LS in the parameters, then 1-D
       likelihood maximisation in s0). Points with Q < Q_frame (the Mauna Loa Q_K curve on the frame line below
       ~4.6 Hz) are upper bounds on Q (lower bounds on Q^-1) and enter as censored terms,
       -2 ln Phi((model - ln(1/Q_frame))/sqrt(s0^2 + (dQ/Q_frame)^2)); a variant without them is also reported.
Model comparison. Digitized points (0.25 Hz) are strongly correlated (the median is smoothed over neighbouring
       frequencies), so the likelihood is scaled to an effective number of independent points
       n_eff = (f_max - f_min)/corr_Hz: -2 ln L_eff = (n_eff/n) sum_i [r_i^2/v_i + ln(2 pi v_i)],
       AIC = -2 ln L_eff + 2k, BIC = -2 ln L_eff + k ln n_eff, k = model parameters + 1 (s0). The residual
       autocorrelation length of the power-law fit is reported as a check on corr_Hz.
Shear test. For the squirt candidates the fitted parameters also give Q_S^-1(f); its ratio to the digitized
       Q_mu^-1(f) of the same volcano (on the frequencies where both exist) is reported. A ratio above 1 means the
       candidate alone dissipates more in shear than is observed.
Output build/p2_hawaii_fit.json, build/p2_hawaii_fit_table.tex. Run standalone or from fig05b_hawaii.py.
Analysis code lives in gsmq: gsmq.fielddata (CSV loading, censored ML fit fit_lnQ, acf_length,
information_criteria) and gsmq.texture.melt_squirt_Qinv (film squirt in compliance form). This script holds the
configuration wiring (bands, censoring, candidate set), the verdicts and the table.
"""
from __future__ import annotations
import json, math, pathlib, sys, tomllib, warnings
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro")); sys.path.insert(0, str(ROOT / "repro" / "paper2"))
from gsmq import texture  # noqa: E402
from gsmq import fielddata as fd  # noqa: E402
from gsmq.fielddata import acf_length  # noqa: E402,F401  (re-exported for existing callers)

warnings.filterwarnings("ignore")
CF = tomllib.loads((ROOT / "config" / "params.toml").read_text())
H, HF = CF["p2_hawaii"], CF["p2_hawaii_fit"]
import fig05b_hawaii as _F05  # noqa: E402  (frame derived from the measured velocities, as in the candidate analysis)
_F05.derive_frame(H)
VOLC = ("MaunaLoa", "Kilauea")
F0 = HF["f_ref"]


# ------------------------------------------------------------------ data
def load_meta(path=None):
    """The digitizer's calibration summary ('# meta: {json}' header line of the CSV)."""
    return fd.load_butler2025_meta(pathlib.Path(path) if path else ROOT / HF["csv"])


def load_digitized(path=None):
    """{(volcano, quantity): (f [Hz], Q)} from the digitized CSV (gsmq.fielddata.load_butler2025_fig4)."""
    return fd.load_butler2025_fig4(pathlib.Path(path) if path else ROOT / HF["csv"])


# ------------------------------------------------------------------ fast film squirt (same physics, compliance form)
def film_fast(f, s, t):
    """Q_K^-1, Q_S^-1 of gsmq.texture.melt_squirt_gsm with the fig05b_hawaii parameters (melt fraction s, film
    aspect ratio t), evaluated in compliance form by gsmq.texture.melt_squirt_Qinv (checked in check_film_fast)."""
    return texture.melt_squirt_Qinv(f, s, H["K_s_melt"], H["G_s_melt"], H["K_melt"], H["eta_melt"], H["aspect_tubule"],
                                    H["sigma_ln_aspect"], film_fraction=H["film_fraction"], aspect_film=t, n_modes=30)


def check_film_fast(F):
    f = np.array([3.0, 10.0, 25.0]); err = 0.0
    for s, t in ((0.05, 1e-3), (0.2, 1e-4)):
        a, b = F.film(f, s, t), film_fast(f, s, t)
        err = max(err, float(np.max(np.abs(a[0] / b[0] - 1))), float(np.max(np.abs(a[1] / b[1] - 1))))
    return err


def mechanisms():
    """name -> (function(f, s, t) -> (Q_K^-1, Q_S^-1), strength bounds, time bounds), from fig05b_hawaii.MECH."""
    import fig05b_hawaii as F
    out = {}
    for name, (fun, srange, _sl, _sr, trange, _tl, _tu) in F.MECH.items():
        if name == "melting-freezing":
            srange = (1e-5, 1.0)
        out[name] = (film_fast if name == "film squirt" else fun, tuple(srange), tuple(trange))
    return out, F


# ------------------------------------------------------------------ likelihood machinery (gsmq.fielddata)
_neg2lnL = fd.neg2lnL_gauss


def fit_model(model, p0, lb, ub, f, y, d2, grid=None, cens=None):
    """gsmq.fielddata.fit_lnQ (censored ML fit in ln Q^-1 with fitted scatter), kept under its old name."""
    return fd.fit_lnQ(model, p0, lb, ub, f, y, d2, grid=grid, cens=cens)


PEAK = None                     # fig05b_hawaii.peak (set in run)


def fit_band(data, mech, band, corr_Hz, use_cens=True):
    out = {}
    for vol in VOLC:
        fK, QK = data[(vol, "Q_K")]
        sel = (fK >= band[0]) & (fK <= band[1])
        cens = sel & (QK < HF["Q_frame"])
        use = sel & ~cens
        f, Q = fK[use], QK[use]
        y = np.log(1.0 / Q); d2 = (HF["dQ_dig"]["Q_K"] / Q) ** 2
        fa = min(f.min(), fK[cens].min()) if (use_cens and cens.any()) else f.min()
        n = f.size + (int(cens.sum()) if use_cens else 0); neff = (f.max() - fa) / corr_Hz
        C = (fK[cens], math.log(1.0 / HF["Q_frame"]), (HF["dQ_dig"]["Q_K"] / HF["Q_frame"]) ** 2) \
            if (use_cens and cens.any()) else None
        R = {}
        # references
        R["constant"] = fit_model(lambda ff, p: np.full_like(ff, p[0]), [float(y.mean())], [-20.0], [5.0], f, y, d2, cens=C)
        R["constant"]["k"] = 1
        R["power law"] = fit_model(lambda ff, p: p[0] - p[1] * np.log(ff / F0), [float(y.mean()), 1.0],
                                   [-20.0, -10.0], [5.0, 10.0], f, y, d2, cens=C)
        R["power law"]["k"] = 2
        for name, (fun, sr, tr) in mech.items():
            lsr, ltr = np.log10(sr), np.log10(tr)
            model = (lambda fun_: (lambda ff, p: np.log(np.maximum(fun_(ff, 10 ** p[0], 10 ** p[1])[0], 1e-30))))(fun)
            grid = [(a, b) for a in np.linspace(*lsr, HF["n_grid_s"]) for b in np.linspace(*ltr, HF["n_grid_t"])]
            R[name] = fit_model(model, [lsr.mean(), ltr.mean()], [lsr[0], ltr[0]], [lsr[1], ltr[1]], f, y, d2, grid, cens=C)
            R[name]["k"] = 2
            s, t = 10 ** R[name]["p"][0], 10 ** R[name]["p"][1]
            R[name]["strength"], R[name]["time"] = s, t
            R[name]["f_peak"] = PEAK(fun, s, t)[0]
            # shear leakage against the digitized Q_mu^-1 of the same volcano (common frequencies)
            fm, Qm = data[(vol, "Q_mu")]
            common = np.intersect1d(np.round(f, 2), np.round(fm[(fm >= band[0]) & (fm <= band[1])], 2))
            qS = fun(common, s, t)[1]; obs = 1.0 / np.interp(common, fm, Qm)
            ratio = qS / obs
            R[name]["shear_ratio_median"] = float(np.median(ratio)) if common.size else None
            R[name]["shear_ratio_max"] = float(np.max(ratio)) if common.size else None
            R[name]["shear_frac_above1"] = float(np.mean(ratio > 1.0)) if common.size else None
            if cens.any():
                R[name]["Q_censored_pred"] = (1.0 / fun(fK[cens], s, t)[0]).tolist()
        if cens.any():
            for nm, m in (("constant", lambda ff, p: np.full_like(ff, p[0])),
                          ("power law", lambda ff, p: p[0] - p[1] * np.log(ff / F0))):
                R[nm]["Q_censored_pred"] = np.exp(-m(fK[cens], R[nm]["p"])).tolist()
        for name, r in R.items():
            ic = fd.information_criteria(r["m2lnL"], r["k"] + 1, n, neff)       # k + 1: the fitted scatter s0
            r.update(AIC=ic["AIC"], BIC=ic["BIC"])
        bestA = min(r["AIC"] for r in R.values()); bestB = min(r["BIC"] for r in R.values())
        for r in R.values():
            r["dAIC"], r["dBIC"] = r["AIC"] - bestA, r["BIC"] - bestB
            r["misfit_factor"] = math.exp(r["rms"])
            r["r"] = r["r"].tolist()
        pw = R["power law"]
        out[vol] = dict(n=int(n), n_eff=neff, censored_used=bool(C is not None), f=f.tolist(), Q=Q.tolist(), f_cens=fK[cens].tolist(),
                        Q_cens=QK[cens].tolist(), acf_Hz=acf_length(f, np.array(pw["r"])),
                        alpha_power=pw["p"][1], A_power=math.exp(pw["p"][0]), models=R)
    return out


def verdicts(res, dmax=HF["dAIC_excl"]):
    """Per volcano: consistent (dAIC <= 2), weaker (2 < dAIC <= dmax), excluded (dAIC > dmax or shear ratio > 1)."""
    v = {}
    for vol, rv in res.items():
        v[vol] = {}
        for name, r in rv["models"].items():
            shear_bad = r.get("shear_ratio_median") is not None and r["shear_ratio_median"] > 1.0
            v[vol][name] = ("excluded (shear)" if shear_bad else "excluded" if r["dAIC"] > dmax else
                            "weaker" if r["dAIC"] > 2 else "consistent")
    return v


def run(write=True):
    data = load_digitized()
    mech, F = mechanisms()
    global PEAK
    PEAK = F.peak
    out = dict(film_fast_relerr=check_film_fast(F), corr_Hz=HF["corr_Hz"], band=HF["band_fit"],
               band_wide=HF["band_fit_wide"])
    out["primary"] = fit_band(data, mech, HF["band_fit"], HF["corr_Hz"])
    out["wide"] = fit_band(data, mech, HF["band_fit_wide"], HF["corr_Hz"])
    out["primary_nocens"] = fit_band(data, mech, HF["band_fit"], HF["corr_Hz"], use_cens=False)
    out["primary_corr2"] = {}
    # sensitivity of the ranking to the correlation length (2 Hz): rescale the likelihood term
    for vol, rv in out["primary"].items():
        n, neff2 = rv["n"], rv["n_eff"] * HF["corr_Hz"] / HF["corr_Hz_alt"]
        A = {m: fd.information_criteria(r["m2lnL"], r["k"] + 1, n, neff2)["AIC"] for m, r in rv["models"].items()}
        b = min(A.values())
        out["primary_corr2"][vol] = {m: dict(dAIC=a - b) for m, a in A.items()}
    # event-limited sensitivity (final review 2026-11-27): Butler's Mauna Loa medians come from 1-4 earthquakes per
    # band, and errors per earthquake (source corner, site, spreading) are correlated across frequency, so the number of
    # independent points may be the number of events rather than band/corr_Hz.
    out["primary_events"] = {}
    for vol, rv in out["primary"].items():
        n, ne = rv["n"], float(HF["n_events"])
        A = {m: fd.information_criteria(r["m2lnL"], r["k"] + 1, n, ne)["AIC"] for m, r in rv["models"].items()}
        b = min(A.values())
        out["primary_events"][vol] = {m: dict(dAIC=a - b) for m, a in A.items()}
    out["verdict"] = verdicts(out["primary"]); out["verdict_wide"] = verdicts(out["wide"])
    out["verdict_nocens"] = verdicts(out["primary_nocens"])
    # digitized 10 Hz values next to Butler's quoted ones
    out["digitize_meta"] = load_meta()
    # mean of the digitized median over F0 +- f_win (as in the digitizer's checks)
    out["df_Hz"] = float(np.median(np.diff(data[("Kilauea", "Q_K")][0])))
    out["digitized_10Hz"] = {f"{v}_{q}": float(np.mean(data[(v, q)][1][np.abs(data[(v, q)][0] - F0) <= HF["f_win"]]))
                             for v in VOLC for q in ("Q_K", "Q_mu")}
    # bulk share of Q_P^-1 at 10 Hz from the digitized values (same partition as fig05_partition / fig05b (a))
    from gsmq.observation import observables
    PP = CF["p2_partition"]; mu = PP["mu_real"]; Kr = mu * (PP["VpVs"] ** 2 - 4 / 3)
    out["share_digitized_10Hz"] = {}
    for v in VOLC:
        qk, qm = out["digitized_10Hz"][f"{v}_Q_K"], out["digitized_10Hz"][f"{v}_Q_mu"]
        o = observables(np.array([Kr * (1 + 1j / qk)]), np.array([mu * (1 + 1j / qm)]), PP["rho"])
        bk = float(o["L_K"][0] / qk); sh = float(o["L_S"][0] / qm)
        out["share_digitized_10Hz"][v] = bk / (bk + sh)
    if write:
        (ROOT / "build").mkdir(exist_ok=True)
        (ROOT / "build" / "p2_hawaii_fit.json").write_text(json.dumps(out, indent=1))
        write_table(out)
    return out


LAB = {"constant": "constant $Q_K$", "power law": r"power law, $Q_K^{-1}\propto f^{-a}$",
       "patchy gas": "patchy gas saturation", "water squirt": "squirt, water-filled vesicles",
       "gas squirt": "squirt, exsolved gas", "melting-freezing": "melting--freezing", "film squirt": "melt squirt, films"}
PAR = {"constant": ("", ""), "power law": ("a", ""), "patchy gas": ("S_g", r"\tau"), "water squirt": (r"\epsilon", r"\alpha"),
       "gas squirt": (r"\epsilon", r"\alpha"), "melting-freezing": ("x", r"\tau"),
       "film squirt": (r"\phi", r"\alpha_{\mathrm{film}}")}


def _n(v, sig=2):
    if v is None:
        return "--"
    if v == 0:
        return "0"
    e = math.floor(math.log10(abs(v)))
    if -2 <= e < 3:
        return f"{v:.{max(sig - 1 - e, 0)}f}"
    return f"{v / 10 ** e:.{sig - 1}f}\\times10^{{{e}}}"


def write_table(out):
    P = out["primary"]; rows = []
    for vol, vlab in (("MaunaLoa", "Mauna Loa"), ("Kilauea", "K\\={\\i}lauea")):
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{vlab}}}}}\\\\")
        for name, r in P[vol]["models"].items():
            if name == "constant":
                par = f"$Q_K={_n(math.exp(-r['p'][0]), 2)}$"
            elif name == "power law":
                par = f"$a={_n(r['p'][1], 2)}$"
            else:
                sl, tl = PAR[name]
                bnd = r["at_bound"]
                unit = "~s" if tl == r"\tau" else ""
                par = (f"${sl}={_n(r['strength'])}{'^{b}' if bnd[0] else ''}$, "
                       f"${tl}={_n(r['time'])}{'^{b}' if bnd[1] else ''}${unit}")
            sh = "--" if r.get("shear_ratio_median") is None else f"${_n(r['shear_ratio_median'])}$"
            rows.append(" & ".join([f"\\quad {LAB[name]}", par, f"${_n(r['misfit_factor'], 2)}$",
                                    f"${r['dAIC']:.1f}$", sh]) + r"\\")
    tex = ("% AUTO-GENERATED by repro/paper2/hawaii_fit.py -- do not edit.\n"
           "\\begin{tabular}{lllll}\n\\hline\n"
           "Model & Best fit & Misfit & $\\Delta$AIC & $Q_S^{-1}$ ratio\\\\\n\\hline\n" + "\n".join(rows) +
           "\n\\hline\n\\end{tabular}\n")
    (ROOT / "build" / "p2_hawaii_fit_table.tex").write_text(tex)
    return tex


def summary(out):
    for key in ("primary", "wide", "primary_nocens"):
        print(f"== {key} band {out['band_wide' if key == 'wide' else 'band']}")
        for vol, rv in out[key].items():
            print(f"  {vol}: n={rv['n']} n_eff={rv['n_eff']:.1f} acf={rv['acf_Hz']:.2f} Hz alpha={rv['alpha_power']:.2f}")
            for name, r in rv["models"].items():
                extra = "" if "strength" not in r else (f" s={r['strength']:.3g} t={r['time']:.3g} bnd={r['at_bound']}"
                                                        f" fpk={r['f_peak']:.3g}" +
                                                        (f" Qcens={np.round(r['Q_censored_pred'], 1).tolist()}"
                                                         if 'Q_censored_pred' in r else ""))
                sh = "" if r.get("shear_ratio_median") is None else f" shear={r['shear_ratio_median']:.2f}/{r['shear_ratio_max']:.2f}"
                print(f"    {name:18s} rms={r['rms']:.3f} s0={r['s0']:.3f} dAIC={r['dAIC']:6.1f} dBIC={r['dBIC']:6.1f}"
                      f"{extra}{sh} [{out[{'primary': 'verdict', 'wide': 'verdict_wide', 'primary_nocens': 'verdict_nocens'}[key]][vol][name]}]")
    print("corr 2 Hz dAIC:", {v: {m: round(x["dAIC"], 1) for m, x in d.items()} for v, d in out["primary_corr2"].items()})
    print("film_fast rel err", out["film_fast_relerr"])


if __name__ == "__main__":
    summary(run())
