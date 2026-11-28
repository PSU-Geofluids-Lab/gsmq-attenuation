"""
gsmq GUI: forward models and data fits for attenuation and transient rheology from two thermodynamic potentials.

Run with `gsmq-gui` (after `pip install -e ".[gui]"`) or `streamlit run gsmq/gui/app.py` from the repository root.

Tabs
  1 Forward model           pick a model, set its parameters, read out Q^-1(f), M'(f), G(t), J(t), the spectrum,
                            stress-strain loops and the potentials (K, H, B, C_u).
  2 Fit a stress-strain record   time series under strain or stress control -> admissible GSM (gsmq.fit, NNLS):
                            absolute moduli, Q^-1(f) and creep predicted from the record, with the window the
                            record constrains and an ensemble that shows what the smoothing decides.
  3 Fit Q(f) data           Q^-1(f), optionally with M'(f) or V(f) and density -> admissible GSM; without a modulus
                            only Delta_n/C_u is identified.
  4 How it works            the equations, what each data type identifies, the CSV formats.
All computation is in gsmq; this file only collects inputs and draws.
"""
from __future__ import annotations

import io
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:                                   # running from a checkout without installation
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import gsmq  # noqa: E402
from gsmq import examples as X  # noqa: E402
from gsmq import fit as F  # noqa: E402
from gsmq import readouts as R  # noqa: E402
from gsmq.gui import plots as P  # noqa: E402

TWO_PI = 2 * np.pi
STRESS_UNITS = {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "GPa": 1e9}
STRAIN_UNITS = {"strain (dimensionless)": 1.0, "microstrain": 1e-6, "per cent": 1e-2}
TIME_UNITS = {"s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0}
MOD_UNITS = {"Pa": 1.0, "MPa": 1e6, "GPa": 1e9}
VEL_UNITS = {"m/s": 1.0, "km/s": 1e3}

st.set_page_config(page_title="gsmq: attenuation from two potentials", layout="wide")


# ================================================================================================ helpers
def _fmt(x, unit=""):
    if x is None or not np.isfinite(x):
        return "∞" if x is not None and np.isinf(x) else "–"
    return f"{x:.4g}{(' ' + unit) if unit else ''}"


def readout_grids(window_tau, extra=2.0, n=240):
    lo, hi = window_tau
    f = np.logspace(np.log10(1 / (TWO_PI * hi)) - extra, np.log10(1 / (TWO_PI * lo)) + extra, n)
    t = np.logspace(np.log10(lo) - extra, np.log10(hi) + extra, n)
    return f, t


def model_readouts(m, f, t, scale):
    """Q^-1, M'/scale, G/scale, J*scale for a GSM on grids f [Hz], t [s]."""
    w = TWO_PI * f
    return dict(Qinv=m.Qinv(w), M_prime=m.M_prime(w) / scale, G=R.relaxation_modulus(m, t) / scale,
                J=R.creep_compliance(m, t) * scale)


def potentials_tables(model, absolute=True, max_rows=200):
    """Wiechert (generalized Maxwell) and Burgers-chain gauges of the same potentials as DataFrames."""
    u = 1e9 if absolute else 1.0
    uname = "GPa" if absolute else "C_u"
    w = F.wiechert_potentials(model)
    dfw = pd.DataFrame({"τₙ [s]": w["tau"], f"Δₙ (spring) [{uname}]": w["Delta"] / u,
                        f"ηₙ = Δₙτₙ (dashpot) [{uname}·s]": w["eta"] / u})
    b = F.burgers_potentials(model)
    dfb = pd.DataFrame({"retardation τₖ [s]": b["tau_ret"], f"δJₖ [1/{uname}]": b["dJ"] * u,
                        f"kₖ = 1/δJₖ [{uname}]": 1 / b["dJ"] / u, f"ηₖ = τₖ/δJₖ [{uname}·s]": b["tau_ret"] / b["dJ"] / u})
    return dfw.head(max_rows), dfb.head(max_rows), w, b


def show_potentials(model, absolute):
    dfw, dfb, w, b = potentials_tables(model, absolute)
    u = 1e9 if absolute else 1.0
    uname = "GPa" if absolute else "C_u"
    st.markdown("**The potentials.** Any admissible spectrum is the spectrum of a GSM. Two equivalent gauges "
                "(same response, different internal variables):")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("*Generalized Maxwell (Wiechert): αₙ is the viscous strain of arm n*")
        st.latex(r"\Psi=\tfrac12 C_r\varepsilon^2+\tfrac12\sum_n\Delta_n(\varepsilon-\alpha_n)^2,\quad "
                 r"\mathcal D=\tfrac12\sum_n\Delta_n\tau_n\,\dot\alpha_n^2")
        st.caption(f"C_u = {_fmt(model.C_u / u, uname)},  C_r = {_fmt(model.C_relax / u, uname)},  "
                   f"{len(w['tau'])} arms")
        st.dataframe(dfw, hide_index=True, height=240)
    with c2:
        st.markdown("*Generalized Burgers chain: βₖ is the strain of Kelvin element k*")
        st.latex(r"\Psi=\tfrac12 G_U\Big(\varepsilon-\sum_k\beta_k\Big)^2+\tfrac12\sum_k k_k\beta_k^2,\quad "
                 r"\mathcal D=\tfrac12\sum_k\eta_k\dot\beta_k^2\,[+\tfrac12\eta_{ss}\dot b^2]")
        st.caption(f"G_U = {_fmt(model.C_u / u, uname)},  steady viscosity η_ss = "
                   f"{_fmt(b['eta_ss'] / u, uname + '·s')},  {len(b['tau_ret'])} Kelvin elements")
        st.dataframe(dfb, hide_index=True, height=240)
    return w, b


def result_json(model, res=None, settings=None):
    w = F.wiechert_potentials(model)
    out = dict(gsmq_version=gsmq.__version__, convention="e^{+i w t}; Q^-1 = M''/M'; SI units",
               C_u=model.C_u, C_r=model.C_relax, relaxation_spectrum=dict(tau_s=w["tau"].tolist(),
                                                                           Delta=w["Delta"].tolist()))
    tr, dJ, eta = model.retardation_spectrum()
    out["retardation_spectrum"] = dict(tau_s=tr.tolist(), dJ=dJ.tolist(), eta_ss=(eta if np.isfinite(eta) else None))
    if res is not None:
        idf = res.identified()
        out.update(kind=res.kind, normalised=res.normalised, smoothing=res.smooth, noise=res.noise,
                   chi2_red=res.chi2_red, rms=res.rms, window_tau_s=list(res.window),
                   identified=[s for s in idf["text"]])
    if settings:
        out["settings"] = settings
    return json.dumps(out, indent=1)


def read_csv_upload(upload):
    raw = upload.getvalue().decode("utf-8", errors="replace")
    rho = None
    m = re.search(r"rho_kg_m3\s*=\s*([0-9.eE+-]+)", raw)
    if m:
        rho = float(m.group(1))
    df = pd.read_csv(io.StringIO(raw), comment="#")
    df.columns = [str(c).strip() for c in df.columns]
    return df, rho


def guess_column(cols, patterns, default=None):
    """Index of the first column whose lower-case name matches a regex in `patterns` (tried in order), else `default`
    (clipped to the last column; None stays None). Lets a well-labelled file need no clicks."""
    for pat in patterns:
        for i, c in enumerate(cols):
            if re.search(pat, str(c).lower()):
                return i
    return None if default is None else min(default, len(cols) - 1)


def guess_unit(name, table, rules, default):
    """Unit key for a column name: the first (regex, unit) rule that matches, else `default`."""
    n = str(name).lower()
    for pat, unit in rules:
        if re.search(pat, n) and unit in table:
            return list(table).index(unit)
    return list(table).index(default)


QINV_PAT = r"q.?inv|q\^?-1|q⁻¹|1/q|atten"
Q_PAT = r"^q($|[ _(\[])"
PERIOD_PAT = r"period|^t_?p($|[ _(\[])"
FREQ_PAT = r"freq|hz|^f($|[ _(\[])"


def numeric_column(df, col, positive=False):
    """Column `col` of an uploaded table as floats, or None after an error message when it holds text, gaps or (with
    positive=True) values <= 0. Keeps a wrong column choice from ending in a traceback."""
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    bad = ~np.isfinite(v) | ((v <= 0) if positive else False)
    if bad.any():
        what = "positive numbers" if positive else "numbers"
        st.error(f"Column '{col}' has {int(bad.sum())} of {v.size} values that are not {what}. "
                 "Pick another column, or remove those rows from the file.")
        return None
    return v


def example_csv_bytes(ex):
    import tempfile
    with tempfile.NamedTemporaryFile("w+", suffix=".csv", delete=False) as fh:
        path = fh.name
    X.write_csv(ex, path)
    return pathlib.Path(path).read_bytes()


def fit_options(prefix, kind):
    """Common fit settings. Returns dict of keyword arguments for gsmq.fit plus n_boot."""
    with st.expander("Fit settings", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            mode = st.radio("Smoothing", ["auto (discrepancy principle)", "manual"], key=f"{prefix}_smode")
            lam = None
            if mode == "manual":
                lam = 10 ** st.slider("log₁₀ smoothing weight λ", -8.0, 4.0, 0.0, 0.5, key=f"{prefix}_lam")
        with c2:
            per_decade = st.slider("relaxation times per decade", 4, 16, 8, key=f"{prefix}_pd")
            extend = st.slider("grid extends beyond the window by [decades]", 0.0, 3.0,
                               1.0 if kind == "series" else 1.5, 0.5, key=f"{prefix}_ext")
        with c3:
            n_boot = st.slider("ensemble members per λ (0 = off)", 0, 30, 8, key=f"{prefix}_nb")
    kw = dict(smooth="auto" if lam is None else lam, per_decade=per_decade, extend=extend)
    return kw, n_boot


@st.cache_resource(show_spinner="Fitting the potentials…")
def cached_series_fit(t, strain, stress, control, noise, flow, kw_json):
    kw = json.loads(kw_json)
    if control == "strain":
        return F.fit_strain_controlled(t, strain, stress, noise=noise, fluid=flow, **kw)
    return F.fit_stress_controlled(t, stress, strain, noise=noise, steady_flow=flow, **kw)


@st.cache_resource(show_spinner="Fitting the potentials…")
def cached_freq_fit(f, q, sq, Mp, fluid, kw_json):
    kw = json.loads(kw_json)
    return F.fit_frequency(f, q, M_prime=Mp, sigma_lnQ=sq, fluid=fluid, **kw)


@st.cache_resource(show_spinner="Refitting the ensemble (bootstrap × smoothing weights)…")
def cached_ensemble(_res, key, f, t, n_boot):
    return _res.ensemble_readouts(f=f, t=t, n_boot=n_boot)


@st.cache_resource(show_spinner="Building the model…")
def cached_example(name):
    return X.EXAMPLES[name]()


def show_fit_results(res, truth, prefix, n_boot, data_plot):
    """Shared result panel for time-series and frequency fits."""
    absolute = not res.normalised
    scale = 1e9 if absolute else 1.0
    m = res.model
    idf = res.identified()
    c = st.columns(5)
    c[0].metric("unrelaxed modulus C_u", _fmt(m.C_u / scale, "GPa" if absolute else "(= 1, normalised)"))
    c[1].metric("relaxed modulus C_r", _fmt(m.C_relax / scale, "GPa" if absolute else "C_u"))
    c[2].metric("steady viscosity", _fmt(idf.get("eta_ss", np.inf), "Pa·s" if absolute else "C_u·s"))
    c[3].metric("misfit χ²/N", _fmt(res.chi2_red))
    c[4].metric("smoothing λ", f"{res.smooth:.2g}")
    st.markdown("**What these data identify**")
    for s in idf["text"]:
        st.markdown(f"- {s}")

    data_plot()

    f, t = readout_grids(res.window)
    fit_ro = model_readouts(m, f, t, scale)
    cur_f = dict(name="fitted GSM", Qinv=fit_ro["Qinv"], M_prime=fit_ro["M_prime"], color=P.BLUE)
    cur_t = dict(name="fitted GSM", G=fit_ro["G"], J=fit_ro["J"], color=P.BLUE)
    if n_boot > 0:
        key = (prefix, float(res.smooth), int(n_boot), float(res.rms))
        E = cached_ensemble(res, key, f, t, n_boot)
        cur_f.update(Q_band=(E["Qinv"][0], E["Qinv"][2]), M_band=(E["M_prime"][0] / scale, E["M_prime"][2] / scale))
        cur_t.update(G_band=(E["G"][0] / scale, E["G"][2] / scale), J_band=(E["J"][0] * scale, E["J"][2] * scale))
    curves_f, curves_t = [cur_f], [cur_t]
    sp = [dict(name="fitted GSM", tau=m.tau_n, Delta=m.Delta_n, C_u=m.C_u, color=P.BLUE)]
    if truth is not None:
        ts = truth.C_u if not absolute else 1.0
        tro = model_readouts(truth, f, t, scale if absolute else ts)
        curves_f.append(dict(name="truth (example)", Qinv=tro["Qinv"], M_prime=tro["M_prime"], color=P.TRUTH, dash="dash"))
        curves_t.append(dict(name="truth (example)", G=tro["G"], J=tro["J"], color=P.TRUTH, dash="dash"))
        sp.append(dict(name="truth (example)", tau=truth.tau_n, Delta=truth.Delta_n, C_u=truth.C_u, color=P.TRUTH,
                       dash="dash"))
    fw = (1 / (TWO_PI * res.window[1]), 1 / (TWO_PI * res.window[0]))
    data = None
    if res.kind == "frequency":
        d = res.data
        data = dict(f=d["f"], Qinv=d["Qinv"], M_prime=(d["M_prime"] / scale if d["M_prime"] is not None else None))
    st.markdown("**Attenuation and dispersion predicted by the fitted potentials**")
    st.plotly_chart(P.frequency_figure(f, curves_f, data=data, window_f=fw,
                                       mod_label="M′ [GPa]" if absolute else "M′/C_u"), key=f"{prefix}_ff")
    st.markdown("**Relaxation and creep predicted by the same potentials**")
    st.plotly_chart(P.time_figure(t, curves_t, window_t=res.window,
                                  G_label="G(t) [GPa]" if absolute else "G(t)/C_u",
                                  J_label="J(t) [1/GPa]" if absolute else "J(t)·C_u"), key=f"{prefix}_tf")
    st.markdown("**Relaxation spectrum**")
    st.plotly_chart(P.spectrum_figure(sp, window_tau=res.window), key=f"{prefix}_sf")
    show_potentials(m, absolute)
    st.download_button("Download the fitted potentials and spectrum (JSON)", result_json(m, res),
                       file_name=f"gsmq_fit_{prefix}.json", mime="application/json", key=f"{prefix}_dl")
    tab = pd.DataFrame({"freq_Hz": f, "Qinv": fit_ro["Qinv"], ("M_prime_GPa" if absolute else "M_prime_over_Cu"):
                        fit_ro["M_prime"]})
    st.download_button("Download predicted Q⁻¹(f) and M′(f) (CSV)", tab.to_csv(index=False),
                       file_name=f"gsmq_fit_{prefix}_Qf.csv", mime="text/csv", key=f"{prefix}_dl2")


# ================================================================================================ page
st.title("Attenuation and transient rheology from two potentials")
st.caption("A material is two convex functions, a free energy Ψ and a dissipation potential 𝒟. Their Hessians give "
           "one relaxation spectrum, and Q⁻¹(f), dispersion, relaxation, creep and stress–strain loops are exact "
           "read-outs of it. This app runs the forward model and fits the potentials to data. Package: gsmq "
           f"{gsmq.__version__}.")

# ------------------------------------------------------------------------------------------------ 1 forward
def tab_forward():
    MODELS = ["Standard linear solid (Zener)", "Burgers body", "Maxwell–Andrade (creep form)",
              "Broadband olivine (Jackson & Faul 2010)", "Partially molten olivine",
              "Mesoscopic flow in fractured crust (bulk modulus)"]
    name = st.selectbox("Model", MODELS, index=3, key="fw_model")
    c = st.columns(4)
    if name == MODELS[0]:
        k1 = c[0].number_input("unrelaxed spring k₁ [GPa]", 1.0, 500.0, 60.0, key="fw_k1")
        k2 = c[1].number_input("parallel spring k₂ [GPa]", 0.01, 500.0, 30.0, key="fw_k2")
        tau = 10 ** c[2].slider("log₁₀ relaxation time τ [s]", -6.0, 12.0, 1.0, 0.25, key="fw_tau")
        spec = ("sls", k1, k2, tau)
    elif name == MODELS[1]:
        G = c[0].number_input("unrelaxed modulus G_U [GPa]", 1.0, 500.0, 60.0, key="fw_bG")
        r = c[1].number_input("transient compliance δJ·G_U", 0.01, 100.0, 0.5, key="fw_br")
        tK = 10 ** c[2].slider("log₁₀ Kelvin retardation time [s]", -6.0, 12.0, 2.0, 0.25, key="fw_btk")
        tM = 10 ** c[3].slider("log₁₀ Maxwell time η/G_U [s]", -3.0, 16.0, 6.0, 0.25, key="fw_btm")
        spec = ("burgers", G, r, tK, tM)
    elif name == MODELS[2]:
        G = c[0].number_input("unrelaxed modulus G [GPa]", 1.0, 500.0, 60.0, key="fw_aG")
        a = c[1].slider("Andrade exponent α", 0.1, 0.5, 0.3, 0.01, key="fw_aa")
        tM = 10 ** c[2].slider("log₁₀ Maxwell time η/G [s]", -3.0, 16.0, 8.0, 0.25, key="fw_atm")
        z = 10 ** c[3].slider("log₁₀ (Andrade time / Maxwell time)", -3.0, 3.0, 0.0, 0.25, key="fw_az")
        spec = ("andrade", G, a, tM, z)
    elif name in MODELS[3:5]:
        T = c[0].slider("temperature T [K]", 1100.0, 1800.0, 1600.0, 10.0, key="fw_T")
        Pg = c[1].slider("pressure P [GPa]", 0.0, 10.0, 4.7, 0.1, key="fw_P")
        dmm = 10 ** c[2].slider("log₁₀ grain size d [mm]", -2.5, 2.0, np.log10(5.0), 0.05, key="fw_d")
        phi = c[3].slider("melt fraction φ", 0.0, 0.15, 0.02, 0.005, key="fw_phi") if name == MODELS[4] else 0.0
        spec = ("olivine", T, Pg, dmm, phi)
    else:
        Kd = c[0].number_input("drained bulk modulus K_dry [GPa]", 1.0, 100.0, 25.0, key="fw_Kd")
        Ks = c[1].number_input("grain modulus K_s [GPa]", 5.0, 150.0, 60.0, key="fw_Ks")
        ph = c[2].number_input("porosity φ", 0.001, 0.4, 0.05, format="%.3f", key="fw_por")
        fluid = c[3].selectbox("pore fluid", ["water (2.2 GPa, 5e-4 Pa s)", "CO₂ (0.5 GPa, 7e-5 Pa s)"],
                               key="fw_fluid")
        c2 = st.columns(4)
        kap = 10 ** c2[0].slider("log₁₀ permeability κ [m²]", -20.0, -12.0, -16.0, 0.25, key="fw_kap")
        Lh = c2[1].number_input("drainage half-length L [m]", 0.01, 100.0, 0.5, key="fw_L")
        Kf, ef = (2.2e9, 5e-4) if fluid.startswith("water") else (0.5e9, 7e-5)
        spec = ("meso", Kd, Ks, ph, Kf, ef, kap, Lh)

    @st.cache_resource(show_spinner="Building the GSM…")
    def build_model(spec):
        kind = spec[0]
        if kind == "sls":
            _, k1, k2, tau = spec
            return gsmq.StandardLinearSolid(k1 * 1e9, k2 * 1e9, tau * (k1 + k2) * 1e9)
        if kind == "burgers":
            _, G, r, tK, tM = spec
            kK = G * 1e9 / r
            return gsmq.BurgersModel(k_M=G * 1e9, k_K=kK, eta_M=tM * G * 1e9, eta_K=tK * kK)
        if kind == "andrade":
            _, G, a, tM, z = spec
            return gsmq.AndradeCreepModel.from_efroimsky(G * 1e9, tM * G * 1e9, a, zeta=z)
        if kind == "olivine":
            _, T, Pg, dmm, phi = spec
            if phi > 0:
                return gsmq.MushJF10(phi=phi, T=T, P=Pg * 1e9, d=dmm * 1e-3)
            return gsmq.OlivineJF10(T=T, P=Pg * 1e9, d=dmm * 1e-3)
        _, Kd, Ks, ph, Kf, ef, kap, Lh = spec
        return gsmq.MesoscopicFlowModel(Kd * 1e9, Ks * 1e9, ph, Kf, ef, kap, Lh)

    try:
        model = build_model(spec)
    except Exception as exc:                                    # invalid parameter combination
        st.error(f"This parameter combination does not define an admissible model: {exc}")
        return
    tau_lo, tau_hi = float(model.tau_n.min()), float(model.tau_n.max())
    d_lo = float(np.clip(np.floor(np.log10(1 / (TWO_PI * tau_hi))) - 1, -16, 4))
    d_hi = float(np.clip(np.ceil(np.log10(1 / (TWO_PI * tau_lo))) + 1, -14, 6))
    if d_hi - d_lo > 16:
        d_lo = d_hi - 16
    lf = st.slider("frequency range shown, log₁₀ f [Hz]", -16.0, 6.0, (d_lo, d_hi), 0.5, key="fw_frange")
    f = np.logspace(lf[0], lf[1], 300)
    t = np.logspace(-lf[1] - 0.8, -lf[0] - 0.8, 300)
    ro = model_readouts(model, f, t, model.C_u)
    st.caption(f"{model.n_dof} internal variables;  C_u = {model.C_u/1e9:.4g} GPa,  C_r = {model.C_relax/1e9:.4g} GPa;  "
               f"relaxation times {tau_lo:.3g}–{tau_hi:.3g} s;  sum rule ΣΔₙ = C_u − C_r to "
               f"{abs(model.Delta_n.sum() - (model.C_u - model.C_relax)) / model.C_u:.1e}")
    st.plotly_chart(P.frequency_figure(f, [dict(name=name, Qinv=ro["Qinv"], M_prime=ro["M_prime"], color=P.BLUE)]),
                    key="fw_ff")
    st.plotly_chart(P.time_figure(t, [dict(name=name, G=ro["G"], J=ro["J"], color=P.BLUE)]), key="fw_tf")
    cA, cB = st.columns([3, 2])
    with cA:
        st.plotly_chart(P.spectrum_figure([dict(name=name, tau=model.tau_n, Delta=model.Delta_n, C_u=model.C_u,
                                                color=P.BLUE)]), key="fw_sf")
    with cB:
        lp = st.select_slider("loop periods", options=["1 s", "100 s", "1 day", "1 yr", "100 yr"],
                              value=("1 s", "1 yr"), key="fw_loops")
        per = {"1 s": 1.0, "100 s": 100.0, "1 day": 86400.0, "1 yr": 3.156e7, "100 yr": 3.156e9}
        loops = []
        for i, k in enumerate(["1 s", "100 s", "1 day", "1 yr", "100 yr"]):
            if per[lp[0]] <= per[k] <= per[lp[1]]:
                h = R.hysteresis_loop(model, 1.0, TWO_PI / per[k], n=360)
                loops.append(dict(name=f"{k}: Q⁻¹ = {h['Qinv_spectral']:.3g}", eps=h["eps"], sigma=h["sigma"] / model.C_u,
                                  color=P.COLORS[i % len(P.COLORS)]))
        st.plotly_chart(P.loop_figure(loops), key="fw_lf")
    show_potentials(model, True)
    st.download_button("Download this model (JSON)", result_json(model, settings=dict(model=name, spec=list(spec))),
                       file_name="gsmq_forward_model.json", mime="application/json", key="fw_dl")

# ------------------------------------------------------------------------------------------------ 2 time series
def tab_series():
    st.markdown("A record of stress and strain against time from a deformation or forced-oscillation apparatus. "
                "Under **strain control** the stress is the response; under **stress control** (creep) the strain "
                "is. Both are linear in the non-negative strengths, so the fit is a convex non-negative least-squares "
                "problem and its result is an admissible GSM.")
    SRC = {"Example: olivine creep and recovery": "olivine_creep_recovery",
           "Example: standard linear solid, stress relaxation": "sls_relaxation",
           "Example: olivine forced oscillation at 1, 10, 100 s": "olivine_forced_oscillation",
           "Upload a CSV file": None}
    src = st.selectbox("Data", list(SRC), key="ts_src")
    truth = None
    if SRC[src] is not None:
        ex = cached_example(SRC[src])
        t_s, strain, stress, truth = ex["t"], ex["strain"], ex["stress"], ex["truth"]
        control_default = ex["control"]
        noise_default = ex["noise"] / (STRESS_UNITS["MPa"] if control_default == "strain" else 1.0)
        st.caption(ex["description"])
        st.download_button("Download this example as CSV (the upload format)", example_csv_bytes(ex),
                           file_name=f"{SRC[src]}.csv", mime="text/csv", key="ts_exdl")
    else:
        up = st.file_uploader("CSV with a header row: time, strain and stress columns ('#' lines are ignored)",
                              type=["csv", "txt"], key="ts_up")
        if up is None:
            st.info("Upload a file, or pick an example to see the format.")
            return
        df, _ = read_csv_upload(up)
        cols = list(df.columns)
        c = st.columns(3)
        tc = c[0].selectbox("time column", cols, index=guess_column(cols, [r"^t($|[ _(\[])", r"time"], 0), key="ts_tc")
        ec = c[1].selectbox("strain column", cols, index=guess_column(cols, [r"strain", r"eps", r"^e($|[ _(\[])"], 1),
                            key="ts_ec")
        sc = c[2].selectbox("stress column", cols, index=guess_column(cols, [r"stress", r"sig", r"pa($|[ _)\]])"], 2),
                            key="ts_sc")
        c = st.columns(3)
        tu = c[0].selectbox("time unit", list(TIME_UNITS), key="ts_tu", index=guess_unit(
            tc, TIME_UNITS, [(r"day", "day"), (r"hour|_h($|\b)|\(h\)|\[h\]", "h"), (r"min", "min")], "s"))
        eu = c[1].selectbox("strain unit", list(STRAIN_UNITS), key="ts_eu", index=guess_unit(
            ec, STRAIN_UNITS, [(r"micro|ustrain|µ", "microstrain"), (r"percent|pct|%", "per cent")],
            "strain (dimensionless)"))
        su = c[2].selectbox("stress unit", list(STRESS_UNITS), key="ts_su", index=guess_unit(
            sc, STRESS_UNITS, [(r"gpa", "GPa"), (r"mpa", "MPa"), (r"kpa", "kPa")], "Pa"))
        cols_num = [numeric_column(df, tc), numeric_column(df, ec), numeric_column(df, sc)]
        if any(v is None for v in cols_num):
            return
        t_s = cols_num[0] * TIME_UNITS[tu]
        strain = cols_num[1] * STRAIN_UNITS[eu]
        stress = cols_num[2] * STRESS_UNITS[su]
        sig_var = np.nanstd(np.diff(stress)) / max(np.nanstd(stress), 1e-300)
        eps_var = np.nanstd(np.diff(strain)) / max(np.nanstd(strain), 1e-300)
        control_default = "stress" if sig_var < eps_var else "strain"
        noise_default = 0.0
    c = st.columns(3)
    control = c[0].radio("controlled variable", ["strain", "stress"],
                         index=0 if control_default == "strain" else 1, horizontal=True, key="ts_ctrl")
    flow = c[1].toggle("allow steady flow (a fluid: C_r = 0 / Maxwell dashpot)", value=(control == "stress"),
                       key="ts_flow")
    if control == "strain":
        nz = c[2].number_input("stress noise s.d. [MPa] (0 = estimate)", 0.0, 1e6, float(noise_default),
                               format="%.4g", key="ts_noise_s")
        noise = nz * 1e6 if nz > 0 else None
    else:
        nz = c[2].number_input("strain noise s.d. (0 = estimate)", 0.0, 1.0, float(noise_default), format="%.3e",
                               key="ts_noise_e")
        noise = nz if nz > 0 else None
    kw, n_boot = fit_options("ts", "series")
    try:
        res = cached_series_fit(np.asarray(t_s), np.asarray(strain), np.asarray(stress), control, noise, flow,
                                json.dumps(kw))
    except ValueError as exc:
        st.error(f"The fit failed: {exc}")
        return

    def _data_plot():
        d = res.data
        ru = 1e6 if d["response_name"] == "stress" else 1.0
        iu = 1e6 if d["input_name"] == "stress" else 1.0
        tr = None
        if truth is not None:
            tr = ex.get("stress_true" if control == "strain" else "strain_true")
            tr = None if tr is None else tr / ru
        st.markdown("**The record and the fit**")
        st.plotly_chart(P.series_figure(d["t"], d["input"] / iu, d["response"] / ru, d["fitted"] / ru,
                                        d["input_name"] + (" [MPa]" if iu > 1 else ""),
                                        d["response_name"] + (" [MPa]" if ru > 1 else ""), truth=tr), key="ts_series")

    show_fit_results(res, truth, "ts", n_boot, _data_plot)

# ------------------------------------------------------------------------------------------------ 3 Q(f)
def tab_frequency():
    st.markdown("Attenuation at a set of frequencies, from forced oscillation, resonance or seismology. Q⁻¹ alone "
                "fixes only the relaxation strengths **relative to the unrelaxed modulus**; adding the storage "
                "modulus M′(f), or the phase velocity V(f) with a density, makes them absolute.")
    SRC = {"Example: olivine Q⁻¹ and G′ at laboratory periods": "olivine_Q_lab",
           "Example: upper-mantle Q⁻¹ and V_S in a surface-wave band": "mantle_Q_seismic",
           "Upload a CSV file": None}
    src = st.selectbox("Data", list(SRC), key="qf_src")
    truth, Mp, rho = None, None, None
    if SRC[src] is not None:
        ex = cached_example(SRC[src])
        f, q, sq, truth = ex["f"], ex["Qinv"], ex["sigma_lnQ"], ex["truth"]
        st.caption(ex["description"])
        st.download_button("Download this example as CSV (the upload format)", example_csv_bytes(ex),
                           file_name=f"{SRC[src]}.csv", mime="text/csv", key="qf_exdl")
        has_mod = ("M_prime" in ex) or ("V" in ex)
        use_mod = st.toggle("use the modulus / velocity data (absolute moduli)", value=False, disabled=not has_mod,
                            key="qf_usemod")
        if use_mod and "M_prime" in ex:
            Mp = ex["M_prime"]
        elif use_mod and "V" in ex:
            Mp, _ = F.modulus_from_velocity(ex["V"], q, ex["rho"])
    else:
        up = st.file_uploader("CSV with a header row: frequency (or period), Q⁻¹ (or Q), optional σ_lnQ, optional "
                              "M′ or V ('#' lines are ignored; a line '# rho_kg_m3 = 3300' sets the density)",
                              type=["csv", "txt"], key="qf_up")
        if up is None:
            st.info("Upload a file, or pick an example to see the format.")
            return
        df, rho = read_csv_upload(up)
        cols = list(df.columns)
        c = st.columns(4)
        fi = guess_column(cols, [FREQ_PAT, PERIOD_PAT], 0)
        fc = c[0].selectbox("frequency or period column", cols, index=fi, key="qf_fc")
        is_period = bool(re.search(PERIOD_PAT, str(cols[fi]).lower())) and not re.search(FREQ_PAT, str(cols[fi]).lower())
        fkind = c[1].radio("that column is", ["frequency [Hz]", "period [s]"], index=1 if is_period else 0,
                           key="qf_fk")
        qi = guess_column(cols, [QINV_PAT, Q_PAT], 1)
        qc = c[2].selectbox("attenuation column", cols, index=qi, key="qf_qc")
        is_q = bool(re.search(Q_PAT, str(cols[qi]).lower())) and not re.search(QINV_PAT, str(cols[qi]).lower())
        qkind = c[3].radio("that column is", ["Q⁻¹", "Q"], index=1 if is_q else 0, key="qf_qk")
        f = numeric_column(df, fc, positive=True)
        q = numeric_column(df, qc, positive=True)
        if f is None or q is None:
            return
        f = 1 / f if fkind.startswith("period") else f
        q = 1 / q if qkind == "Q" else q
        c = st.columns(4)
        si = guess_column(cols, [r"sig|sd|err|unc"])
        sc = c[0].selectbox("σ of ln Q⁻¹ column (optional)", ["none"] + cols, index=0 if si is None else si + 1,
                            key="qf_sc")
        sq = numeric_column(df, sc, positive=True) if sc != "none" else None
        if sc != "none" and sq is None:
            return
        mc = c[1].selectbox("modulus or velocity column (optional)", ["none"] + cols, key="qf_mc")
        if mc != "none":
            mk = c[2].selectbox("that column is", ["M′ [Pa]", "M′ [GPa]", "V [m/s]", "V [km/s]"], key="qf_mk")
            vals = numeric_column(df, mc, positive=True)
            if vals is None:
                return
            if mk.startswith("M"):
                Mp = vals * (1e9 if "GPa" in mk else 1.0)
            else:
                rho = c[3].number_input("density ρ [kg m⁻³]", 500.0, 15000.0, float(rho or 3300.0), key="qf_rho")
                Mp, _ = F.modulus_from_velocity(vals * (1e3 if "km" in mk else 1.0), q, rho)
    c = st.columns(2)
    fluid = c[0].toggle("fluid (C_r = 0)", value=False, key="qf_fluid")
    if sq is None:
        s = c[1].number_input("σ of ln Q⁻¹ (0 = estimate from the fit)", 0.0, 2.0, 0.0, key="qf_sig")
        sq = s if s > 0 else None
    kw, n_boot = fit_options("qf", "freq")
    try:
        res = cached_freq_fit(np.asarray(f, float), np.asarray(q, float),
                              None if sq is None else np.broadcast_to(np.asarray(sq, float), np.shape(f)).copy(),
                              None if Mp is None else np.asarray(Mp, float), fluid, json.dumps(kw))
    except ValueError as exc:
        st.error(f"The fit failed: {exc}")
        return
    show_fit_results(res, truth, "qf", n_boot, lambda: None)

# ------------------------------------------------------------------------------------------------ 4 about
def tab_about():
    st.markdown("### Two potentials, one spectrum")
    st.latex(r"\Psi=\tfrac12C_u\varepsilon^2+\varepsilon\,\mathbf B^{\mathsf T}\boldsymbol\alpha+"
             r"\tfrac12\boldsymbol\alpha^{\mathsf T}\mathbf K\boldsymbol\alpha,\qquad "
             r"\mathcal D=\tfrac12\dot{\boldsymbol\alpha}^{\mathsf T}\mathbf H\dot{\boldsymbol\alpha}"
             r"\quad\Rightarrow\quad \mathbf H\dot{\boldsymbol\alpha}+\mathbf K\boldsymbol\alpha=-\mathbf B\varepsilon")
    st.latex(r"\mathbf K\mathbf v_n=\lambda_n\mathbf H\mathbf v_n,\quad \tau_n=1/\lambda_n,\quad "
             r"\Delta_n=(\mathbf v_n^{\mathsf T}\mathbf B)^2/\lambda_n\ge0,\qquad "
             r"M(\omega)=C_u-\sum_n\frac{\Delta_n}{1+i\omega\tau_n},\quad Q^{-1}=M''/M'")
    st.markdown("### Fitting the potentials to data")
    st.markdown("Every admissible spectrum is a GSM (the Wiechert gauge above writes its potentials explicitly), "
                "so the fit is for non-negative strengths on a grid of relaxation times. The read-out is linear in "
                "them for each data type:")
    st.latex(r"\text{strain control:}\ \ \sigma(t)=C_r\varepsilon(t)+\sum_n\Delta_n\!\int_0^t e^{-(t-s)/\tau_n}"
             r"\,\mathrm d\varepsilon(s)")
    st.latex(r"\text{stress control:}\ \ \varepsilon(t)=J_U\sigma(t)+\sum_k\delta J_k\!\int_0^t\!\big(1-e^{-(t-s)/\tau_k}"
             r"\big)\mathrm d\sigma(s)+\frac1\eta\int_0^t\sigma\,\mathrm ds")
    st.latex(r"\text{frequency:}\ \ M'=C_r+\sum_n\Delta_n\frac{\omega^2\tau_n^2}{1+\omega^2\tau_n^2},\quad "
             r"M''=\sum_n\Delta_n\frac{\omega\tau_n}{1+\omega^2\tau_n^2},\quad Q^{-1}M'-M''=0")
    st.markdown("""
| Data | Identifies | Window of relaxation times |
|---|---|---|
| strain-controlled record (relaxation, ramps, any history) | absolute C_u, C_r and the spectrum | first sampling interval to record length |
| stress-controlled record (creep, recovery, oscillation) | absolute J_U = 1/C_u, retardation spectrum, steady viscosity | first sampling interval to record length |
| Q⁻¹(f) with M′(f), or with V(f) and ρ | absolute moduli and the spectrum | 1/(2π f_max) to 1/(2π f_min) |
| Q⁻¹(f) alone | Δₙ/C_u only (Q is a ratio of moduli) | 1/(2π f_max) to 1/(2π f_min) |

In every case only the quadratic part of the potentials at the state of the experiment is identified, and only up
to a change of internal variables. Outside the window the smoothing penalty, not the data, sets the spectrum; the
ensemble shows how much the noise and the penalty weight move it there, which is a lower bound on the error of any
extrapolation. Temperature and grain size act on the spectrum through one common shift of the relaxation times, so
Q⁻¹ at one state cannot separate them (Paper 1, identifiability); state inversions use `gsmq.thermometry`.

**CSV formats.** Time series: `time_s, strain, stress_Pa`. Frequency data: `freq_Hz, Qinv` with optional
`sigma_lnQ` and `M_prime_Pa` or `V_m_s` (density in a comment line `# rho_kg_m3 = 3300`). Any column names work;
the app asks which column is which. Download an example in each tab to see the layout.

**Method details.** Convolutions are exact for inputs linear between samples. Curvature penalty on Δₙ per unit
ln τ; automatic weight by the discrepancy principle. Python API: `gsmq.fit` (`fit_time_series`, `fit_frequency`).
""")


# ================================================================================================ layout
tabs = st.tabs(["1 · Forward model", "2 · Fit a stress–strain record", "3 · Fit Q(f) data", "4 · How it works"])
for _tab, _body in zip(tabs, (tab_forward, tab_series, tab_frequency, tab_about)):
    with _tab:
        _body()
