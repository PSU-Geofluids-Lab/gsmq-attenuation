"""
Paper 2, Fig. 5b + Table -- Mauna Loa bulk loss: partition sensitivity and which mechanism could supply it.

(a) Bulk share of Q_P^-1 at the Butler (2025) frequency against V_P/V_S over [p2_hawaii].VpVs_range, for Butler's
    Q_K and Q_mu at Mauna Loa and Kilauea (exact partition, gsmq.observation); Butler's quoted V_P/V_S (from Lin et
    al. 2014) are marked.
(b) Candidate mechanisms, each tuned so that its bulk loss peaks AT 10 Hz with Q_K^-1 = 1/Q_K(Mauna Loa) (minimum
    strength), normalised: the width of the peak across Butler's band is what a Q_K(f) fit would test.
Candidates (frame from measured values at 6-9 km via derive_frame; mechanism parameters [p2_hawaii], [p2_phase]):
  patchy gas     Johnson (2001) patchy saturation, gsmq.poro.johnson_patchy_modulus; strength = gas saturation S_g,
                 time = tau (patch size); bulk only.
  water squirt   squirt between water-filled vesicles (stiff pores) and cracks, gsmq.squirt.squirt_moduli (Butler 2020's
                 shallow mechanism); strength = crack density eps, time = crack aspect ratio.
  gas squirt     the same with an exsolved gas (K_g, eta_g) in the pores.
  melting        melting-freezing, gsmq.bulk_mechanisms.phase_change_bulk ([p2_phase], adiabatic); strength = volume
                 fraction x at the solidus, time = reaction time tau; bulk only.
  film squirt    melt squirt between tubules and films, gsmq.texture.melt_squirt_gsm; strength = melt fraction,
                 time = film aspect ratio.
For each: minimum strength for Q_K^-1 = 1/Q_K(ML) at 10 Hz (peak at 10 Hz); at a reference strength the two time
values that pass through the target (peak below / above 10 Hz), with the ratio Q_K^-1(25 Hz)/Q_K^-1(3 Hz) on each
branch; the mechanism's own shear loss Q_S^-1/Q_K^-1 at 10 Hz (squirt relaxes shear too).
(c, d) Fit of the same candidates (strength and time free) to the digitized Q_K(f) of Butler (2025) Fig. 4 at Mauna
    Loa and Kilauea over [p2_hawaii_fit].band_fit, with constant-Q and power-law references (repro/paper2/hawaii_fit.py;
    data/butler2025_fig4_digitized.csv).
Output: build/p2_fig05b_hawaii.{pdf,png,json}, build/p2_hawaii_candidates.tex, build/p2_hawaii_fit.{json},
        build/p2_hawaii_fit_table.tex
"""
from __future__ import annotations
import json, math, pathlib, sys, tomllib, warnings
import numpy as np
from scipy.optimize import brentq
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq.poro import johnson_patchy_saturation, frame_from_velocities  # noqa: E402
from gsmq.squirt import squirt_moduli  # noqa: E402
from gsmq.cracks import dilute_dry, crack_porosity  # noqa: E402
from gsmq.bulk_mechanisms import phase_change_bulk  # noqa: E402
from gsmq import texture  # noqa: E402
import figstyle as fs  # noqa: E402

warnings.filterwarnings("ignore")
fs.apply()
CF = tomllib.loads((ROOT / "config" / "params.toml").read_text())
PP, H, PH = CF["p2_partition"], CF["p2_hawaii"], CF["p2_phase"]


def derive_frame(h):
    """Complete a [p2_hawaii] table from its measured inputs (in place; returns it). The drained frame follows from
    the relaxed velocities at 6-9 km (V_P, V_P/V_S of Mauna Loa, density) by Gassmann inversion with the grain
    moduli, pore water and porosity (gsmq.poro.frame_from_velocities): G_dry = rho V_S^2, K_dry = gassmann_dry(...).
    The stiff-pore frame of the squirt candidates is that same frame (cracks are added to it by the dilute operator)
    with the porosity as its stiff porosity, and the crystal frame of film melt squirt has the grain moduli."""
    h["K_dry"], h["G_dry"] = frame_from_velocities(h["V_P"], h["V_P"] / h["VpVs_ML"], h["rho"], h["K_s"], h["K_w"],
                                                   h["phi"])
    h["K_h"], h["G_h"], h["phi_s"] = h["K_dry"], h["G_dry"], h["phi"]
    h["K_s_melt"], h["G_s_melt"] = h["K_s"], h["G_s"]
    return h


derive_frame(H)
F0 = PP["f_Hz"]; QT = 1.0 / PP["MaunaLoa"]["Q_K"]          # target Q_K^-1 at F0
FB = H["band"]
FG = np.logspace(-3, 6, 451)                                 # search grid [Hz]


# ------------------------------------------------------------------ mechanisms: (Q_K^-1, Q_S^-1) of (f, s, t)
def patchy(f, s, t):
    K = johnson_patchy_saturation(2 * np.pi * np.atleast_1d(f), H["K_dry"], H["G_dry"], H["K_s"], H["phi"], 1 - s,
                                  H["K_w"], H["K_g"], t, H["zeta_J"])
    return K.imag / K.real, np.zeros_like(K.real)


def _squirt(f, eps, a, Kf, eta):
    Kd, Gd = (float(x) for x in dilute_dry(H["K_h"], H["G_h"], eps))
    K, G = squirt_moduli(2 * np.pi * np.atleast_1d(f), K_dry=Kd, mu_dry=Gd, K_h=H["K_h"], phi_c=crack_porosity(eps, a),
                         phi_s=H["phi_s"], aspect=a, K_f=Kf, eta=eta, K_s=H["K_s"])
    return K.imag / K.real, G.imag / G.real


def water_squirt(f, s, t):
    return _squirt(f, s, t, H["K_w"], H["eta_w"])


def gas_squirt(f, s, t):
    return _squirt(f, s, t, H["K_g"], H["eta_g"])


def melting(f, s, t):
    m = phase_change_bulk(PH["K_U"], PH["dv"], PH["dphi_dT"], PH["clapeyron"], t, thermal="adiabatic", T=PH["T"],
                          alpha=PH["alpha_T"], rho=PH["rho"], c_p=PH["c_p"], dS=PH["dS"], fraction=s)
    q = m.Qinv(2 * np.pi * np.atleast_1d(f))
    return q, np.zeros_like(q)


def film(f, s, t):
    gK, gG, _ = texture.melt_squirt_gsm(s, H["K_s_melt"], H["G_s_melt"], H["K_melt"], H["eta_melt"], H["aspect_tubule"],
                                        H["sigma_ln_aspect"], film_fraction=H["film_fraction"], aspect_film=t, n_modes=30)
    w = 2 * np.pi * np.atleast_1d(f)
    return gK.Qinv(w), gG.Qinv(w)


# name: (function, strength range, strength label, reference strength, time range, time label, time unit/format)
MECH = {
    "patchy gas": (patchy, H["Sg_scan"], "S_g", None, (1e-6, 1e2), r"\tau", "s"),
    "water squirt": (water_squirt, H["eps_scan"], r"\epsilon", H["eps_ref"], (1e-7, 1e-1), r"\alpha", ""),
    "gas squirt": (gas_squirt, H["eps_scan"], r"\epsilon", H["eps_ref"], (1e-8, 1e-1), r"\alpha", ""),
    "melting-freezing": (melting, (1e-5, 1.0), "x", 1.0, (1e-6, 1e2), r"\tau", "s"),
    "film squirt": (film, (0.005, H["phi_max"]), r"\phi", H["phi_max"], (1e-5, 0.1), r"\alpha_{\mathrm{film}}", ""),
}


LABEL = {"patchy gas": "patchy gas", "water squirt": "squirt, water", "gas squirt": "squirt, exsolved gas",
         "melting-freezing": "melting–freezing", "film squirt": "melt squirt (films)"}
TEXNAME = {"patchy gas": "patchy gas saturation", "water squirt": "squirt, water-filled vesicles",
           "gas squirt": "squirt, exsolved gas", "melting-freezing": "melting--freezing",
           "film squirt": "melt squirt, films"}


def peak(fun, s, t):
    q = fun(FG, s, t)[0]; i = int(np.argmax(q))
    if 0 < i < FG.size - 1:                                      # parabolic refinement in log f
        y0, y1, y2 = np.log(q[i - 1:i + 2]); d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        return float(10 ** (np.log10(FG[i]) + d * np.log10(FG[1] / FG[0]))), float(q[i])
    return float(FG[i]), float(q[i])


def t_at_peak(fun, s, trange):
    g = lambda lt: math.log10(peak(fun, s, 10 ** lt)[0] / F0)  # noqa: E731
    return 10 ** brentq(g, math.log10(trange[0]), math.log10(trange[1]), xtol=1e-4)


def analyse(name):
    fun, srange, slab, sref, trange, tlab, tunit = MECH[name]
    ss = np.logspace(np.log10(srange[0]), np.log10(srange[1]), 11)
    qpk = np.array([peak(fun, s, t_at_peak(fun, s, trange))[1] for s in ss])
    if sref is None:                                             # patchy: strongest saturation
        sref = float(ss[int(np.argmax(qpk))])
    res = dict(strength_label=slab, time_label=tlab, time_unit=tunit, s_ref=sref, Qpk_max=float(qpk.max()),
               reachable=bool(qpk.max() >= QT))
    if not res["reachable"]:
        smax = float(ss[int(np.argmax(qpk))]); tp = t_at_peak(fun, smax, trange)
        res.update(s_min=None, s_best=smax, t_peak=tp)
        fr = np.array(FB + [F0]); q = fun(fr, smax, tp)[0]
        res.update(width_lo=float(q[0] / q[2]), width_hi=float(q[1] / q[2]), shear_ratio=float(fun([F0], smax, tp)[1][0] / fun([F0], smax, tp)[0][0]))
        return res
    j = int(np.argmax(qpk >= QT))                                # first scanned strength above the target
    lo = math.log10(ss[j - 1]) if j > 0 else math.log10(ss[0])
    g = lambda ls: peak(fun, 10 ** ls, t_at_peak(fun, 10 ** ls, trange))[1] - QT  # noqa: E731
    smin = 10 ** brentq(g, lo, math.log10(ss[j]), xtol=1e-3) if j > 0 else float(ss[0])
    tp = t_at_peak(fun, smin, trange)
    fr = np.array(FB + [F0]); q, qs = fun(fr, smin, tp)
    res.update(s_min=float(smin), t_peak=float(tp), width_lo=float(q[0] / q[2]), width_hi=float(q[1] / q[2]),
               shear_ratio=float(qs[2] / q[2]))
    # branches at the reference strength
    tpr = t_at_peak(fun, sref, trange)
    h = lambda lt: fun([F0], sref, 10 ** lt)[0][0] - QT  # noqa: E731
    br = {}
    for key, (a_, b_) in (("peak_above", (math.log10(trange[0]), math.log10(tpr))),
                          ("peak_below", (math.log10(tpr), math.log10(trange[1])))):
        if key == "peak_above" and name in ("water squirt", "gas squirt", "film squirt"):
            a_, b_ = math.log10(tpr), math.log10(trange[1])       # larger aspect ratio -> faster
        elif key == "peak_below" and name in ("water squirt", "gas squirt", "film squirt"):
            a_, b_ = math.log10(trange[0]), math.log10(tpr)
        try:
            tb = 10 ** brentq(h, a_, b_, xtol=1e-4)
        except ValueError:
            br[key] = None; continue
        qq, qqs = fun(np.array(FB + [F0 * 0.99, F0 * 1.01, F0]), sref, tb)
        br[key] = dict(t=float(tb), ratio_25_3=float(qq[1] / qq[0]),
                       slope=float(math.log(qq[3] / qq[2]) / math.log(1.01 / 0.99)), shear_ratio=float(qqs[4] / qq[4]))
    res["branches"] = br
    return res


def crack_checks(name, res):
    """Final review 2026-11-27: (i) the 10 Hz velocities of a squirt candidate at its minimum strength, against the
    tomographic V_P and V_P/V_S from which the frame was derived; (ii) the pressure that closes its cracks, Walsh
    (1965): p_close = (pi/4) E' alpha (alpha = half-aperture/radius, E' = E/(1 - nu^2) of the uncracked frame), against
    the effective pressure at the depth of the frame with hydrostatic pore water."""
    fun = MECH[name][0]
    eps, a = res["s_min"], res["t_peak"]
    Kf, eta = (H["K_w"], H["eta_w"]) if name == "water squirt" else (H["K_g"], H["eta_g"])
    Kd, Gd = (float(x) for x in dilute_dry(H["K_h"], H["G_h"], eps))
    K, G = squirt_moduli(2 * np.pi * np.array([F0]), K_dry=Kd, mu_dry=Gd, K_h=H["K_h"], phi_c=crack_porosity(eps, a),
                         phi_s=H["phi_s"], aspect=a, K_f=Kf, eta=eta, K_s=H["K_s"])
    VP = float(np.sqrt((K.real[0] + 4 / 3 * G.real[0]) / H["rho"])); VS = float(np.sqrt(G.real[0] / H["rho"]))
    E = 9 * H["K_h"] * H["G_h"] / (3 * H["K_h"] + H["G_h"]); nu = (3 * H["K_h"] - 2 * H["G_h"]) / (2 * (3 * H["K_h"] + H["G_h"]))
    Ep = E / (1 - nu ** 2)
    g = 9.81
    p_eff = (H["rho"] - H["rho_w"]) * g * H["depth"]
    return dict(VP_10Hz=VP, VS_10Hz=VS, VpVs_10Hz=VP / VS, dVS_pct=100 * (VS / (H["V_P"] / H["VpVs_ML"]) - 1),
                p_close_MPa=float(np.pi / 4 * Ep * a / 1e6), p_eff_hydro_MPa=float(p_eff / 1e6),
                alpha_close_hydro=float(4 * p_eff / (np.pi * Ep)), E_prime_GPa=float(Ep / 1e9))


def main():
    out = {"target_QK_inv": QT, "f0": F0, "band": FB}
    # (a) partition sensitivity -------------------------------------------------------------------------
    # Butler (2025) MEASURED Q_P and Q_S and derived Q_K with the velocity-form partition (his eq. 2),
    # L = (4/3)(V_S/V_P)^2. His Q_P is recovered from the quoted Q_K, Q_S at his V_P/V_S; the sensitivity to V_P/V_S
    # then holds the MEASURED Q_P and Q_S fixed (final review 2026-11-27), with exact real-part weights:
    # share(x) = 1 - L_S(x) Q_S^-1/Q_P^-1,  L_S = (4/3) G'/M_P' = (4/3) x^-2 c(Q_S)/c(Q_P),  c(Q) = cos^2(d/2) cos d.
    r = np.linspace(H["VpVs_range"][0], H["VpVs_range"][1], 81)
    vpvs_b = {"MaunaLoa": H["VpVs_ML"], "Kilauea": float(np.mean(H["VpVs_KI"]))}

    def c_of(Q):
        d = np.arctan(1.0 / Q)
        return np.cos(d / 2) ** 2 * np.cos(d)
    share = {}
    out["Q_P_butler"] = {}
    for site in ("MaunaLoa", "Kilauea"):
        s = PP[site]; L = (4 / 3) / vpvs_b[site] ** 2
        QP = 1.0 / (L / s["Q_mu"] + (1 - L) / s["Q_K"])
        out["Q_P_butler"][site] = float(QP)
        LS = (4 / 3) / r ** 2 * c_of(s["Q_mu"]) / c_of(QP)
        share[site] = 1.0 - LS * QP / s["Q_mu"]
        out[f"share_{site}"] = dict(lo=float(share[site].min()), hi=float(share[site].max()))
    out["QS_over_QP"] = {site: float(PP[site]["Q_mu"] / out["Q_P_butler"][site]) for site in ("MaunaLoa", "Kilauea")}

    def share_at(site, x):
        return float(np.interp(x, r, share[site]))
    out["share_ML_at_VpVs_ML"] = share_at("MaunaLoa", H["VpVs_ML"])
    out["share_KI_at_VpVs_KI"] = [share_at("Kilauea", v) for v in H["VpVs_KI"]]
    # (b) candidates ------------------------------------------------------------------------------------
    out["mechanisms"] = {}
    cache = ROOT / "build" / "p2_fig05b_hawaii.json"
    if "--replot" in sys.argv and cache.exists():            # layout-only rerun: reuse the analysed mechanisms
        out["mechanisms"] = json.loads(cache.read_text())["mechanisms"]
    else:
        for name in MECH:
            out["mechanisms"][name] = analyse(name)
            if name in ("water squirt", "gas squirt") and out["mechanisms"][name]["reachable"]:
                out["mechanisms"][name]["checks"] = crack_checks(name, out["mechanisms"][name])
            print(name, json.dumps(out["mechanisms"][name]))
    # (c, d) fit to the digitized Butler (2025) Q_K(f) -------------------------------------------------
    import hawaii_fit as HFm
    fcache = ROOT / "build" / "p2_hawaii_fit.json"
    fit = json.loads(fcache.read_text()) if ("--replot" in sys.argv and fcache.exists()) else HFm.run()
    # 0.91 x 174 mm: printed at 0.9\textwidth, so the lettering stays at 8 pt
    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDTH_2COL * 0.91, 2.9), gridspec_kw=dict(width_ratios=[1, 1.35]))
    a = ax[0]
    for k, (site, lab) in enumerate((("MaunaLoa", "Mauna Loa"), ("Kilauea", "Kīlauea"))):
        a.plot(r, 100 * share[site], color=fs.SERIES[k], ls=fs.STYLES[k], label=lab)
    a.plot([H["VpVs_ML"]], [100 * out["share_ML_at_VpVs_ML"]], "o", color=fs.SERIES[0], ms=4)
    a.plot(H["VpVs_KI"], [100 * v for v in out["share_KI_at_VpVs_KI"]], "-", color=fs.SERIES[1], lw=4, alpha=0.6,
           solid_capstyle="butt")
    a.text(0.03, 0.04, r"symbols: $V_P/V_S$ quoted by Butler (2025)" + "\n" + r"measured $Q_P$, $Q_S$ held fixed",
           transform=a.transAxes, fontsize=8, color=fs.INK2)
    a.set(xlabel=r"$V_P/V_S$", ylabel=r"bulk share of $Q_P^{-1}$ (%)", ylim=(0, 100),
          title=f"(a) partition at {F0:g} Hz")
    a.legend(loc="center right", fontsize=8)
    a = ax[1]
    a.axvspan(H["band_meas"][0], H["band_meas"][1], color=fs.BAND, lw=0, zorder=0)
    ff = np.logspace(np.log10(1.0), np.log10(50.0), 120)
    for k, (name, res) in enumerate(out["mechanisms"].items()):
        fun = MECH[name][0]
        s = res["s_min"] if res["reachable"] else res["s_best"]
        q = fun(ff, s, res["t_peak"])[0] / QT
        lab = LABEL[name] if res["reachable"] else f"{LABEL[name]} (max {res['Qpk_max'] / QT:.2f})"
        a.loglog(ff, q, color=fs.SERIES[k], ls=fs.STYLES[k], lw=1.3, label=lab)
    a.plot([F0], [1.0], "s", color=fs.INK, ms=4)
    a.text(45, 0.11, "water squirt, gas squirt and\nmelting–freezing coincide\n(single relaxation time)", fontsize=8,
           color=fs.INK2, va="bottom", ha="right")
    a.axvline(FB[0], color=fs.MUTED, lw=0.6, ls=":"); a.axvline(FB[1], color=fs.MUTED, lw=0.6, ls=":")
    a.set(xlabel="frequency (Hz)", ylabel=r"$Q_K^{-1}\;/\;Q_{K,\mathrm{ML}}^{-1}(10\ \mathrm{Hz})$", ylim=(4e-4, 1.8),
          xlim=(ff[0], ff[-1]), title="(b) peak at 10 Hz, minimum strength")
    a.legend(loc="lower right", fontsize=8, ncol=1, handlelength=2.4)   # lower left touched the patchy-gas curve
    fig.tight_layout(w_pad=1.2)
    fig.savefig(ROOT / "build" / "p2_fig05b_hawaii.pdf"); fig.savefig(ROOT / "build" / "p2_fig05b_hawaii.png", dpi=200)
    plt.close(fig)
    # Supporting Information: fits to the digitized Q_K(f) (illustrative; event-limited data, see the SI text)
    fig2, ax2 = plt.subplots(1, 2, figsize=(fs.SI_LINEWIDTH - 0.2, 4.6))   # SI line width less the savefig pad; legends below
    plot_fit(ax2[0], ax2[1], fit, HFm)
    ax2[0].set_title(ax2[0].get_title(loc="left").replace("(c)", "(a)"))   # titles are left-aligned (figstyle)
    ax2[1].set_title(ax2[1].get_title(loc="left").replace("(d)", "(b)"))
    fig2.tight_layout(w_pad=1.2)
    fig2.savefig(ROOT / "build" / "p2_figS_hawaii_fit.pdf"); fig2.savefig(ROOT / "build" / "p2_figS_hawaii_fit.png", dpi=200)
    (ROOT / "build" / "p2_fig05b_hawaii.json").write_text(json.dumps(out, indent=1))
    write_table(out)


FITCOL = {"constant": fs.MUTED, "power law": fs.INK}
FITSTY = {"constant": ":", "power law": "--"}


def plot_fit(a_ml, a_ki, fit, HFm):
    """(c) Mauna Loa, (d) Kilauea: digitized Q_K^-1(f) and the best-fitting models over the primary band."""
    P = fit["primary"]; b0, b1 = fit["band"]; w0, w1 = fit["band_wide"]
    mech, _ = HFm.mechanisms()
    ff = np.linspace(b0, b1, 120)
    data = HFm.load_digitized()
    for a, vol, title in ((a_ml, "MaunaLoa", "(c) Mauna Loa, fit 3–17 Hz"), (a_ki, "Kilauea", "(d) Kīlauea, fit 3–17 Hz")):
        a.axvspan(b0, b1, color=fs.BAND, lw=0, zorder=0)
        a.axvline(b1, color=fs.MUTED, lw=0.6, ls=":"); a.axvline(w1, color=fs.MUTED, lw=0.6, ls=":")
        fK, QK = data[(vol, "Q_K")]
        m = (fK >= b0) & (fK <= w1) & (QK >= HFm.HF["Q_frame"])
        a.semilogy(fK[m], 1 / QK[m], "o", ms=2.0, color=fs.INK2, mfc="none", mew=0.5, zorder=3,
                   label=r"digitized $Q_K^{-1}$ (Butler 2025)")
        c = (fK >= b0) & (fK <= w1) & (QK < HFm.HF["Q_frame"])
        if c.any():
            a.plot(fK[c], np.full(c.sum(), 1 / HFm.HF["Q_frame"]), "^", ms=3.0, color=fs.INK2, zorder=3,
                   label=rf"$Q_K^{{-1}}>1/{HFm.HF['Q_frame']:g}$ (curve on frame)")
        R = P[vol]["models"]
        for name in ("constant", "power law"):
            r = R[name]
            y = np.full_like(ff, r["p"][0]) if name == "constant" else r["p"][0] - r["p"][1] * np.log(ff / HFm.F0)
            a.plot(ff, np.exp(y), color=FITCOL[name], ls=FITSTY[name], lw=1.0,
                   label=f"{name} (ΔAIC {r['dAIC']:.1f})")
        for k, name in enumerate(MECH):
            r = R[name]
            q = mech[name][0](ff, r["strength"], r["time"])[0]
            a.plot(ff, q, color=fs.SERIES[k], ls=fs.STYLES[k], lw=1.2, label=f"{LABEL[name]} (ΔAIC {r['dAIC']:.1f})")
        a.set(xlabel="frequency (Hz)", ylabel=r"$Q_K^{-1}$", xlim=(b0 - 0.3, w1 + 0.3), title=title)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, ncol=1, handlelength=2.4)   # inside, it hid data
    a_ml.set_ylim(1e-3, 0.3); a_ki.set_ylim(1e-3, 2e-2)   # legends are below the panels, so no headroom is needed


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
    rows = []
    for name, r in out["mechanisms"].items():
        sl = r["strength_label"]; tl = r["time_label"]; tu = f"~{r['time_unit']}" if r["time_unit"] else ""
        if not r["reachable"]:
            rows.append(f"{TEXNAME[name]} & max.\\ $Q_K^{{-1}}={_n(r['Qpk_max'])}$ & ${tl}={_n(r['t_peak'])}${tu} & "
                        f"${_n(r['width_lo'])}$, ${_n(r['width_hi'])}$ & -- & ${_n(r['shear_ratio'])}$ & --\\\\")
            continue
        br = r["branches"]
        def b(k):
            x = br.get(k)
            return "--" if x is None else f"${_n(x['ratio_25_3'])}$"
        pc = r.get("checks", {}).get("p_close_MPa")
        rows.append(f"{TEXNAME[name]} & ${sl}\\geq{_n(r['s_min'])}$ & ${tl}={_n(r['t_peak'])}${tu} & "
                    f"${_n(r['width_lo'])}$, ${_n(r['width_hi'])}$ & {b('peak_below')}, {b('peak_above')} & "
                    f"${_n(r['shear_ratio'])}$ & {'$' + _n(pc) + '$' if pc else '--'}\\\\")
    tex = ("% AUTO-GENERATED by repro/paper2/fig05b_hawaii.py -- do not edit.\n"
           "\\begin{tabular}{lllllll}\n\\hline\n"
           "Mechanism & Strength needed & Time for peak & $Q_K^{-1}(3,25~\\mathrm{Hz})$ & $Q_K^{-1}(25)/Q_K^{-1}(3)$ & "
           "$Q_S^{-1}/Q_K^{-1}$ & $p_{\\mathrm{close}}$\\\\\n"
           " & & at 10~Hz & $/Q_K^{-1}(10~\\mathrm{Hz})$ & peak below, above & at 10~Hz & (MPa)\\\\\n\\hline\n"
           + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")
    (ROOT / "build" / "p2_hawaii_candidates.tex").write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()
