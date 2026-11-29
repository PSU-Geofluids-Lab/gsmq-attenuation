"""Plotly figure builders for the gsmq GUI (pure functions: arrays in, figure out; no Streamlit).

Conventions: data = dark grey markers; fitted or forward model = blue solid; known truth (examples) = black
dashed; ensemble 16-84 per cent = blue band; sensitivity window of the data = grey shading. Log axes carry the
window as a filled rectangle trace in data coordinates (correct on log axes)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
INK, GREY = "#8c8c8c", "#8c8c8c"   # mid-grey: visible on light and dark themes
TRUTH = "#d6336c"
BAND = "rgba(42,120,214,0.18)"
WINDOW = "rgba(110,110,110,0.13)"
COLORS = [BLUE, ORANGE, GREEN, PURPLE, "#e87ba4", "#eda100"]


def _layout(fig, height, titled=False):
    fig.update_layout(height=height, margin=dict(l=60, r=20, t=(80 if titled else 40), b=50), template="simple_white",
                      legend=dict(orientation="h", yanchor="bottom", y=(1.10 if titled else 1.02), xanchor="left", x=0, font=dict(size=11)),
                      font=dict(size=12))
    return fig


def _range(vals, log, pad=0.08):
    v = np.concatenate([np.ravel(np.asarray(x, float)) for x in vals if x is not None and np.size(x)])
    v = v[np.isfinite(v)]
    if log:
        v = v[v > 0]
        if v.size == 0:
            return None
        lo, hi = np.log10(v.min()), np.log10(v.max())
        d = max(hi - lo, 0.2) * pad
        return [lo - d, hi + d]
    if v.size == 0:
        return None
    lo, hi = v.min(), v.max()
    d = max(hi - lo, 1e-30) * pad
    return [lo - d, hi + d]


def _window_trace(x0, x1, yr, ylog, row, col, fig, show_legend):
    """Rectangle spanning the y-range yr (in axis units: log10 values for log axes)."""
    y0, y1 = (10 ** yr[0], 10 ** yr[1]) if ylog else (yr[0], yr[1])
    fig.add_trace(go.Scatter(x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0], fill="toself", fillcolor=WINDOW,
                             line=dict(width=0), mode="lines", hoverinfo="skip", name="sensitivity window of the data",
                             legendgroup="window", showlegend=show_legend), row=row, col=col)


def _band(fig, x, lo, hi, row, col, name, show):
    fig.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([hi, lo[::-1]]), fill="toself",
                             fillcolor=BAND, line=dict(width=0), hoverinfo="skip", name=name, legendgroup="band",
                             showlegend=show), row=row, col=col)


def frequency_figure(f, curves, data=None, window_f=None, mod_label="M'/C_u", height=520):
    """Two stacked panels: Q^-1(f) (log-log) and the storage modulus (log f).
    curves: list of dict(name, Qinv, M_prime, color, dash, [Q_band=(lo, hi)], [M_band=(lo, hi)]).
    data: dict(f, Qinv, [M_prime]) plotted as markers. window_f: (f_lo, f_hi)."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    qvals, mvals = [], []
    for i, c in enumerate(curves):
        if c.get("Q_band") is not None:
            _band(fig, f, *c["Q_band"], 1, 1, "ensemble 16-84 %", i == 0)
            qvals += list(c["Q_band"])
        if c.get("M_band") is not None:
            _band(fig, f, *c["M_band"], 2, 1, "ensemble 16-84 %", False)
            mvals += list(c["M_band"])
        style = dict(color=c.get("color", COLORS[i % len(COLORS)]), dash=c.get("dash", "solid"), width=2)
        fig.add_trace(go.Scatter(x=f, y=c["Qinv"], name=c["name"], line=style, legendgroup=c["name"]), 1, 1)
        fig.add_trace(go.Scatter(x=f, y=c["M_prime"], name=c["name"], line=style, legendgroup=c["name"],
                                 showlegend=False), 2, 1)
        qvals.append(c["Qinv"])
        mvals.append(c["M_prime"])
    if data is not None:
        fig.add_trace(go.Scatter(x=data["f"], y=data["Qinv"], mode="markers", name="data",
                                 marker=dict(color=INK, size=7, symbol="circle-open", line=dict(width=1.6))), 1, 1)
        qvals.append(data["Qinv"])
        if data.get("M_prime") is not None:
            fig.add_trace(go.Scatter(x=data["f"], y=data["M_prime"], mode="markers", showlegend=False,
                                     marker=dict(color=INK, size=7, symbol="circle-open", line=dict(width=1.6))),
                          2, 1)
            mvals.append(data["M_prime"])
    qr, mr = _range(qvals, True), _range(mvals, False)
    if window_f is not None and qr and mr:
        _window_trace(window_f[0], window_f[1], qr, True, 1, 1, fig, True)
        _window_trace(window_f[0], window_f[1], mr, False, 2, 1, fig, False)
    fig.update_xaxes(type="log", exponentformat="power")
    fig.update_xaxes(title_text="frequency f [Hz]", row=2, col=1)
    fig.update_yaxes(type="log", exponentformat="power", title_text="Q⁻¹", row=1, col=1, range=qr)
    fig.update_yaxes(title_text=mod_label, row=2, col=1, range=mr)
    return _layout(fig, height)


def time_figure(t, curves, window_t=None, G_label="G(t)/C_u", J_label="J(t)·C_u", height=480):
    """Relaxation modulus G(t) and creep compliance J(t), side by side, log time.
    curves: list of dict(name, G, J, color, dash, [G_band], [J_band])."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("stress relaxation (strain step)", "creep (stress step)"))
    gv, jv = [], []
    for i, c in enumerate(curves):
        if c.get("G_band") is not None:
            _band(fig, t, *c["G_band"], 1, 1, "ensemble 16-84 %", i == 0)
            gv += list(c["G_band"])
        if c.get("J_band") is not None:
            _band(fig, t, *c["J_band"], 1, 2, "ensemble 16-84 %", False)
            jv += list(c["J_band"])
        style = dict(color=c.get("color", COLORS[i % len(COLORS)]), dash=c.get("dash", "solid"), width=2)
        fig.add_trace(go.Scatter(x=t, y=c["G"], name=c["name"], line=style, legendgroup=c["name"]), 1, 1)
        fig.add_trace(go.Scatter(x=t, y=c["J"], name=c["name"], line=style, legendgroup=c["name"],
                                 showlegend=False), 1, 2)
        gv.append(c["G"])
        jv.append(c["J"])
    gr, jr = _range(gv, False), _range(jv, True)
    if window_t is not None and gr and jr:
        _window_trace(window_t[0], window_t[1], gr, False, 1, 1, fig, True)
        _window_trace(window_t[0], window_t[1], jr, True, 1, 2, fig, False)
    fig.update_xaxes(type="log", exponentformat="power", title_text="time t [s]")
    fig.update_yaxes(title_text=G_label, row=1, col=1, range=gr)
    fig.update_yaxes(type="log", exponentformat="power", title_text=J_label, row=1, col=2, range=jr)
    return _layout(fig, height, titled=True)


def spectrum_figure(curves, window_tau=None, height=420):
    """Relaxation spectra as the cumulative relaxed fraction sum_{tau_n <= tau} Delta_n / C_u (comparable across
    discretisations) with each mode's Delta_n/C_u as markers. curves: list of dict(name, tau, Delta, C_u, color)."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("cumulative relaxation, Σ Δₙ/C_u for τₙ ≤ τ", "mode strengths Δₙ/C_u"))
    allx, ally = [], []
    for i, c in enumerate(curves):
        tau, D = np.asarray(c["tau"]), np.asarray(c["Delta"]) / c["C_u"]
        o = np.argsort(tau)
        tau, D = tau[o], D[o]
        col = c.get("color", COLORS[i % len(COLORS)])
        cum = np.cumsum(D)
        fig.add_trace(go.Scatter(x=np.repeat(tau, 2)[1:], y=np.repeat(cum, 2)[:-1], name=c["name"],
                                 line=dict(color=col, dash=c.get("dash", "solid"), width=2),
                                 legendgroup=c["name"]), 1, 1)
        fig.add_trace(go.Scatter(x=tau, y=np.where(D > 0, D, np.nan), mode="markers", showlegend=False,
                                 marker=dict(color=col, size=6), legendgroup=c["name"]), 1, 2)
        allx.append(tau)
        ally.append(D[D > 0])
    if window_tau is not None and ally:
        _window_trace(window_tau[0], window_tau[1], [0, 1.05], False, 1, 1, fig, True)
        yr = _range(ally, True)
        if yr:
            _window_trace(window_tau[0], window_tau[1], yr, True, 1, 2, fig, False)
    fig.update_xaxes(type="log", exponentformat="power", title_text="relaxation time τ [s]")
    fig.update_yaxes(range=[0, 1.05], title_text="fraction of C_u relaxed", row=1, col=1)
    fig.update_yaxes(type="log", exponentformat="power", title_text="Δₙ/C_u", row=1, col=2)
    return _layout(fig, height, titled=True)


def series_figure(t, inp, resp, fitted, input_label, response_label, truth=None, height=620):
    """Imposed input, measured response with the fit (and the truth for examples), and the residual."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.25, 0.5, 0.25])
    fig.add_trace(go.Scatter(x=t, y=inp, name="imposed " + input_label, line=dict(color=GREY, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=resp, mode="markers", name="measured " + response_label,
                             marker=dict(color=INK, size=4, opacity=0.6)), 2, 1)
    if truth is not None:
        fig.add_trace(go.Scatter(x=t, y=truth, name="truth (example)", line=dict(color=TRUTH, dash="dash", width=1.5)),
                      2, 1)
    fig.add_trace(go.Scatter(x=t, y=fitted, name="fitted GSM", line=dict(color=BLUE, width=2)), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=resp - fitted, mode="markers", name="residual",
                             marker=dict(color=GREEN, size=3)), 3, 1)
    fig.update_xaxes(title_text="time t [s]", row=3, col=1)
    fig.update_yaxes(title_text=input_label, row=1, col=1)
    fig.update_yaxes(title_text=response_label, row=2, col=1)
    fig.update_yaxes(title_text="residual", row=3, col=1)
    return _layout(fig, height)


def loop_figure(loops, height=380):
    """Steady stress-strain loops. loops: list of dict(name, eps, sigma, color)."""
    fig = go.Figure()
    for i, lp in enumerate(loops):
        fig.add_trace(go.Scatter(x=np.append(lp["eps"], lp["eps"][0]), y=np.append(lp["sigma"], lp["sigma"][0]),
                                 name=lp["name"], line=dict(color=lp.get("color", COLORS[i % len(COLORS)]), width=2)))
    fig.update_xaxes(title_text="strain ε/ε₀")
    fig.update_yaxes(title_text="stress σ/(C_u ε₀)")
    return _layout(fig, height)
