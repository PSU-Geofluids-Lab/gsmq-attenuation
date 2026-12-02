"""
Paper 1 -- synthetic inversion at several noise levels (main-text Fig. synthinv; SYNTHETIC ONLY, known truth).

Truth: broadband olivine (OlivineJF10, JF10 bg_only extended Burgers + Maxwell, exact GSM) at the LVZ state of
[jf10] in config/params.toml (the material of Fig. 2). Data: Q^-1 at n_f frequencies in f_band with
multiplicative log-normal noise at each level of [p1_synth_inv].noise; the same standard-normal draws are
reused at every level (common random numbers), so differences between levels are due to the noise amplitude
alone.

(i) SPECTRUM inversion (non-parametric, no microphysics): gsmq.learned.fit_admissible_spectrum, i.e. an
    admissible spectrum (Delta_n >= 0, sum Delta_n < C_u) on a fixed log-tau grid, least squares in ln Q^-1
    plus a curvature penalty on ln Delta_n (SI, inversion methods). Weight w = lam * sigma (chi^2 units).
    Each fit is propagated EXACTLY to Q^-1(f) at all f, to the relaxation modulus G(t)/C_u and to the creep
    compliance J(t) C_u (retardation spectrum of the fitted GSM). Q^-1 fixes only Delta_n/C_u, so all
    read-outs are normalised by C_u. Reported per noise level and weight, over n_draw realisations:
      * in-window error: rms over the data frequencies of ln(Q_fit/Q_true) (median over draws);
      * out-of-window predictions: 16/50/84th percentiles of Q_fit/Q_true at f_out_hi (short period), M2 and
        1/yr, and of J_fit/J_true at the t_out times.
(ii) STATE inversion (T, ln d): grid posterior with the same olivine model (uniform T, log-uniform d prior),
    for every draw; reported: median posterior sd of T, median sd ACROSS the ridge (T minus the noise-free
    maximum-likelihood ridge temperature at each d), and the coverage of the central `cred` interval of T.

Analysis code: gsmq.inversion (fit + pruning, exact normalised read-outs, sum-rule check, grid posterior, ln d
refinement, ridge/coverage statistics). This script holds the configuration wiring, the summary tables and the figure.

Outputs: build/fig_synth_inversion.{pdf,png,json}
Run (from the repository root):  python repro/paper1/fig_synth_inversion.py
"""
from __future__ import annotations
import json, os, pathlib, sys, tomllib
from concurrent.futures import ProcessPoolExecutor
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread per worker
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402
from gsmq import vbr_reference as vr  # noqa: E402
from gsmq import inversion as inv  # noqa: E402
from gsmq.inversion import sumrule_error  # noqa: E402,F401  (re-exported for existing callers)

CFG = tomllib.loads((ROOT / "config" / "params.toml").read_text())
SC, JC, TC = CFG["p1_synth_inv"], CFG["jf10"], CFG["tides"]
TRUTH = dict(T=JC["T_sens"], P=JC["P"], d=JC["d"])
NTAU = JC["ntau"]
W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731
F_OBS = np.logspace(np.log10(SC["f_band"][0]), np.log10(SC["f_band"][1]), SC["n_f"])
F_M2 = TC["f_M2"]
F_YR = 1.0 / SC["t_out"][1]
F_OUT = np.array([SC["f_out_hi"], F_M2, F_YR])            # short period, tidal, annual
T_OUT = np.array(SC["t_out"])
F_PLOT = np.logspace(-9, 2, 221)
T_PLOT = np.logspace(-3, 10, 131)
WINDOW = (1 / (2 * np.pi * F_OBS.max()), 1 / (2 * np.pi * F_OBS.min()))   # sensitivity window in tau [s]


# ------------------------------------------------------------------ truth and its read-outs
def truth_model():
    return gsmq.OlivineJF10(T=TRUTH["T"], P=TRUTH["P"], d=TRUTH["d"], ntau=NTAU)


def readouts(m, f, t):
    """Exact read-outs of a GSM normalised by C_u: Q^-1(f), G(t)/C_u, J(t) C_u (gsmq.inversion.normalised_readouts)."""
    return inv.normalised_readouts(m, f, t)


def synth_data(sig, xi, q_true):
    return inv.lognormal_data(q_true, sig, xi)


# ------------------------------------------------------------------ (i) spectrum inversion
def fit_one(args):
    """One admissible-spectrum fit; returns its read-outs (module-level so it can run in a process pool)."""
    q_obs, sig, lam, seed = args
    # admissible fit, then drop modes carrying < 1e-10 of the total strength (gsmq.inversion.fit_admissible_pruned)
    m, keep = inv.fit_admissible_pruned(W(F_OBS), q_obs, tau_min=SC["tau_grid"][0], tau_max=SC["tau_grid"][1],
                                        n_modes=SC["n_modes"], smooth=lam * sig, seed=seed, C_u=1.0, prune=1e-10)
    fq = np.concatenate([F_OBS, F_OUT, F_PLOT]); tt = np.concatenate([T_OUT, T_PLOT])
    q, G, J = readouts(m, fq, tt)
    chi2 = float(np.mean((np.log(q[:F_OBS.size] / q_obs) / sig) ** 2))
    Delta = np.zeros(SC["n_modes"]); Delta[np.flatnonzero(keep)] = m.Delta_n
    return dict(Delta=Delta, q=q, G=G, J=J, chi2=chi2, sumrule=sumrule_error(m))


def run_spectrum(levels, lams, xi, workers=None):
    """All fits for the given noise levels and weights; xi is (n_draw, n_f). Returns {(sig, lam): [fit dicts]}."""
    m0 = truth_model()
    q_true = m0.Qinv(W(F_OBS))
    jobs = [(synth_data(s, xi[k], q_true), s, lam, k) for s in levels for lam in lams for k in range(len(xi))]
    workers = workers or min(6, os.cpu_count() or 1)
    if workers == 1:                                   # serial (tests; importlib-loaded module cannot be pickled)
        res = [fit_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(fit_one, jobs, chunksize=1))
    out, i = {}, 0
    for s in levels:
        for lam in lams:
            out[(s, lam)] = res[i:i + len(xi)]; i += len(xi)
    return out


def spectrum_stats(fits, m_true):
    """Summary statistics of one (noise, weight) set of fits against the truth."""
    fq = np.concatenate([F_OBS, F_OUT, F_PLOT]); tt = np.concatenate([T_OUT, T_PLOT])
    q_t, G_t, J_t = readouts(m_true, fq, tt)
    nf, no = F_OBS.size, F_OUT.size
    Q = np.array([r["q"] for r in fits]) / q_t
    Jr = np.array([r["J"] for r in fits]) / J_t
    Gr = np.array([r["G"] for r in fits]) / G_t
    rms_in = np.sqrt(np.mean(np.log(Q[:, :nf]) ** 2, axis=1))
    pct = lambda a: np.percentile(a, [16, 50, 84], axis=0)  # noqa: E731
    qo, jo, go = pct(Q[:, nf:nf + no]), pct(Jr[:, :T_OUT.size]), pct(Gr[:, :T_OUT.size])
    qin = np.percentile(Q[:, :nf].ravel(), [16, 50, 84])
    return dict(rms_in_median=float(np.median(rms_in)), rms_in_q84=float(np.percentile(rms_in, 84)),
                Q_ratio_in_pooled=[float(x) for x in qin], sumrule_max=float(max(r["sumrule"] for r in fits)),
                chi2_median=float(np.median([r["chi2"] for r in fits])),
                in_window_ratio_min=float(Q[:, :nf].min()), in_window_ratio_max=float(Q[:, :nf].max()),
                Q_ratio_out={lab: [float(x) for x in qo[:, j]] for j, lab in enumerate(("f_hi", "M2", "annual"))},
                J_ratio_out={lab: [float(x) for x in jo[:, j]] for j, lab in enumerate(("1 day", "1 yr"))},
                G_ratio_out={lab: [float(x) for x in go[:, j]] for j, lab in enumerate(("1 day", "1 yr"))},
                curves=dict(Q=pct(Q[:, nf + no:]).tolist(), J=pct(Jr[:, T_OUT.size:]).tolist(),
                            dens=np.percentile(np.array([r["Delta"] for r in fits]), [16, 50, 84], axis=0).tolist()))


# ------------------------------------------------------------------ (ii) state inversion
def state_grid(Tg=None, dg=None):
    """Q^-1 of the olivine model at the data frequencies on the (d, T) grid (same quadrature as the truth)."""
    if Tg is None:
        Tg = np.arange(SC["T_grid"][0], SC["T_grid"][1] + 1e-9, SC["T_grid"][2])
    if dg is None:
        dg = np.logspace(np.log10(SC["d_grid_mm"][0] * 1e-3), np.log10(SC["d_grid_mm"][1] * 1e-3), SC["n_d"])
    Q = np.array([[vr.eburgers_vbrc(F_OBS, T, TRUTH["P"], d * 1e6, fit=JC["fit"], ntau=NTAU)["Qinv"] for T in Tg]
                  for d in dg])
    return Tg, dg, Q


def refine_d(dg, Q, n_fine):
    """Interpolate ln Q^-1 linearly in ln d onto n_fine log-spaced grain sizes (gsmq.inversion.refine_log_interp).
    ln Q^-1 is almost exactly linear in ln d at fixed T (the band shifts as d^m_a), and a fine d grid is needed
    because at 1% noise the posterior is narrower across the ridge (~1 K) than the ridge-temperature step between
    coarse d nodes."""
    return inv.refine_log_interp(dg, Q, n_fine)


def _d_prior():
    return tuple(x * 1e-3 for x in SC["d_prior_mm"])


def state_posterior(Tg, dg, Q, q_obs, sig):
    """Grid posterior p(d, T), uniform in T, log-uniform in d over d_prior_mm (gsmq.inversion.grid_posterior).
    Returns (p, T mean, T sd, T cdf)."""
    g = inv.grid_posterior(inv.lnQ_loglik(Q, q_obs, sig), Tg, dg, _d_prior(), normalize="joint")
    return g["p"], g["T_mean"], g["T_sd"], g["cdf"]


def state_stats(Tg, dg, Q, q_true, levels, xi):
    """Per noise level: median T sd, median across-ridge sd and coverage of the central `cred` interval
    (gsmq.inversion.state_stats). Returns (by_level, ridge, slope, prior_limited)."""
    return inv.state_stats(Tg, dg, Q, q_true, levels, xi, d_prior=_d_prior(), cred=SC["cred"], T_true=TRUTH["T"])


# ------------------------------------------------------------------ main
def main():
    levels, lams = list(SC["noise"]), list(SC["lam"])
    rng = np.random.default_rng(SC["seed"])
    xi = rng.standard_normal((SC["n_draw"], F_OBS.size))
    m_true = truth_model()
    q_true = m_true.Qinv(W(F_OBS))
    cache = os.environ.get("SYNTH_INV_CACHE")          # optional pickle of the fits (figure iteration only)
    if cache and pathlib.Path(cache).exists():
        import pickle
        fits = pickle.loads(pathlib.Path(cache).read_bytes())
    else:
        fits = run_spectrum(levels, lams, xi)
        if cache:
            import pickle
            pathlib.Path(cache).write_bytes(pickle.dumps(fits))
    spec = {f"{s:g}|{lam:g}": spectrum_stats(fits[(s, lam)], m_true) for s in levels for lam in lams}
    Tg, dg, Q = state_grid()
    dg, Q = refine_d(dg, Q, SC["n_d_fine"])
    # check the interpolation against the forward model at off-node points (max |ln Q| error)
    chk = [(Tg[k], dg[j]) for k, j in ((100, 37), (600, 401), (1100, 777))]
    interp_err = max(float(np.max(np.abs(np.log(vr.eburgers_vbrc(F_OBS, T, TRUTH["P"], d * 1e6, fit=JC["fit"],
                                                                     ntau=NTAU)["Qinv"] / Q[j, k]))))
                     for (T, d), (k, j) in zip(chk, ((100, 37), (600, 401), (1100, 777))))
    print("max |ln Q| interpolation error:", interp_err)
    assert interp_err < 1e-3
    st, ridge, slope, prior_limited = state_stats(Tg, dg, Q, q_true, levels, xi)
    # plotted realisation: draw 0 at every level (same xi)
    post = {s: state_posterior(Tg, dg, Q, synth_data(s, xi[0], q_true), s) for s in levels}

    fq = np.concatenate([F_OBS, F_OUT, F_PLOT]); tt = np.concatenate([T_OUT, T_PLOT])
    q_t, G_t, J_t = readouts(m_true, fq, tt)
    out = dict(truth=TRUTH, ntau=NTAU, f_obs_Hz=F_OBS.tolist(), noise=levels, lam=lams, n_draw=int(SC["n_draw"]),
               seed=int(SC["seed"]), tau_grid=SC["tau_grid"], n_modes=int(SC["n_modes"]),
               window_s=list(WINDOW), f_out_Hz=F_OUT.tolist(), t_out_s=T_OUT.tolist(),
               truth_Q_out=q_t[F_OBS.size:F_OBS.size + F_OUT.size].tolist(),
               truth_J_out=J_t[:T_OUT.size].tolist(), truth_G_out=G_t[:T_OUT.size].tolist(),
               interp_err_lnQ=interp_err, tau_H=float(m_true.tau_H), tau_L=float(m_true.tau_L), tau_M=float(m_true.tau_M),
               spectrum={k: {kk: vv for kk, vv in v.items() if kk != "curves"} for k, v in spec.items()},
               state=dict(by_noise={f"{s:g}": v for s, v in st.items()}, ridge_dT_dlnd=slope,
                          prior_limited_T_sd=prior_limited, d_prior_mm=SC["d_prior_mm"], cred=SC["cred"]))
    (ROOT / "build").mkdir(exist_ok=True)
    (ROOT / "build" / "fig_synth_inversion.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k in ("spectrum", "state")}, indent=1))
    figure(m_true, spec, levels, lams, xi, q_true, Tg, dg, post, ridge, st, prior_limited, q_t, J_t)


def figure(m_true, spec, levels, lams, xi, q_true, Tg, dg, post, ridge, st, prior_limited, q_t, J_t):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E401
    import figstyle as fs
    fs.apply()
    nf, no = F_OBS.size, F_OUT.size
    col = {s: fs.SERIES[i] for i, s in enumerate(levels)}
    lab = {s: f"{100 * s:g}%" for s in levels}
    lam_mod, lam_str = lams[0], lams[-1]
    fig, ax = plt.subplots(2, 3, figsize=(fs.WIDTH_2COL, 4.9))
    tau = np.logspace(np.log10(SC["tau_grid"][0]), np.log10(SC["tau_grid"][1]), SC["n_modes"])

    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    kS, kM = f"|{lam_str:g}", f"{levels[0]:g}|{lam_mod:g}"      # strong-weight sets; moderate weight at lowest noise

    def ratio_axis(a, ticks):
        a.set_yscale("log")
        a.yaxis.set_major_locator(FixedLocator(ticks)); a.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
        a.yaxis.set_minor_locator(NullLocator())

    def moderate_envelope(a, xx, curve):
        lo, _, hi = map(np.array, spec[kM]["curves"][curve])
        a.plot(xx, lo, color=fs.INK2, lw=0.7, ls=(0, (4, 2)))
        a.plot(xx, hi, color=fs.INK2, lw=0.7, ls=(0, (4, 2)))

    # (a) recovered spectrum (strong weight), truth
    a = ax[0, 0]
    a.axvspan(*WINDOW, color=fs.BAND, zorder=0, lw=0)
    band = m_true.tau_n < 10 * m_true.tau_H
    tb, db = fs.density_per_lntau(m_true.tau_n[band], m_true.Delta_n[band] / m_true.C_u)
    tb, db = tb[1:-1], db[1:-1]                                   # drop the half-weight end nodes of the quadrature
    for s in levels[::-1]:
        lo, md, hi = (fs.density_per_lntau(tau, np.maximum(np.array(v), 1e-12))[1]
                      for v in spec[f"{s:g}" + kS]["curves"]["dens"])
        a.fill_between(tau, lo, hi, color=col[s], alpha=0.16, lw=0)
        a.loglog(tau, md, color=col[s], ls=fs.STYLES[levels.index(s)], lw=1.0, label=lab[s])
    a.loglog(tb, db, color=fs.INK, lw=1.3, label="truth")
    lo, _, hi = (fs.density_per_lntau(tau, np.maximum(np.array(v), 1e-12))[1] for v in spec[kM]["curves"]["dens"])
    a.plot(tau, lo, color=fs.INK2, lw=0.7, ls=(0, (4, 2)), label=f"moderate, {lab[levels[0]]}")
    a.plot(tau, hi, color=fs.INK2, lw=0.7, ls=(0, (4, 2)))
    a.text(0.98, 0.98, "Maxwell mode at $\\tau_M$\n" r"off scale $\rightarrow$", transform=a.transAxes,
           ha="right", va="top", fontsize=8, color=fs.INK2)
    a.text(np.sqrt(WINDOW[0] * WINDOW[1]), 0.03, "data\nwindow", transform=a.get_xaxis_transform(),
           ha="center", va="bottom", fontsize=8, color=fs.MUTED)
    a.set(xlabel=r"relaxation time $\tau$ (s)", ylabel=r"$\Delta_n/C_u$ per $\ln\tau$", ylim=(1e-4, 100),
          xlim=(SC["tau_grid"][0], SC["tau_grid"][1]), title="(a) recovered spectrum")
    a.set_xticks([1e-4, 1e-1, 1e2, 1e5, 1e8])
    a.legend(loc="upper left", fontsize=8, handlelength=2.0, ncol=2, columnspacing=0.8, bbox_to_anchor=(0, 0.84))

    # (b) Q^-1 ratio pred/true
    a = ax[0, 1]
    a.axvspan(F_OBS.min(), F_OBS.max(), color=fs.BAND, zorder=0, lw=0)
    for s in levels[::-1]:
        lo, md, hi = map(np.array, spec[f"{s:g}" + kS]["curves"]["Q"])
        a.fill_between(F_PLOT, lo, hi, color=col[s], alpha=0.16, lw=0)
        a.plot(F_PLOT, md, color=col[s], ls=fs.STYLES[levels.index(s)], lw=1.0)
    moderate_envelope(a, F_PLOT, "Q")
    a.axhline(1, color=fs.INK, lw=0.8)
    for fr, t_ in ((F_M2, r"M$_2$"), (F_YR, "1 yr"), (SC["f_out_hi"], f"{SC['f_out_hi']:g} Hz")):
        a.axvline(fr, color=fs.MUTED, lw=0.6, ls=":")
        a.text(fr, 0.03, t_, transform=a.get_xaxis_transform(), rotation=90, ha="right", va="bottom", fontsize=8,
               color=fs.MUTED)
    a.set_xscale("log")
    ratio_axis(a, [0.25, 0.5, 1, 2, 4])
    a.set(xlabel="frequency (Hz)", ylabel=r"predicted / true $Q^{-1}$", ylim=(0.2, 6), xlim=(1e-9, 1e2),
          title=r"(b) $Q^{-1}$ in and out of window")
    a.set_xticks([1e-8, 1e-5, 1e-2, 1e1])

    # (c) creep compliance ratio
    a = ax[0, 2]
    a.axvspan(*WINDOW, color=fs.BAND, zorder=0, lw=0)
    for s in levels[::-1]:
        lo, md, hi = map(np.array, spec[f"{s:g}" + kS]["curves"]["J"])
        a.fill_between(T_PLOT, lo, hi, color=col[s], alpha=0.16, lw=0)
        a.plot(T_PLOT, md, color=col[s], ls=fs.STYLES[levels.index(s)], lw=1.0)
    moderate_envelope(a, T_PLOT, "J")
    a.axhline(1, color=fs.INK, lw=0.8)
    for t_, l_ in zip(T_OUT, ("1 day", "1 yr")):
        a.axvline(t_, color=fs.MUTED, lw=0.6, ls=":")
        a.text(t_, 0.97, l_, transform=a.get_xaxis_transform(), rotation=90, ha="right", va="top", fontsize=8,
               color=fs.MUTED)
    a.set_xscale("log")
    ratio_axis(a, [0.5, 1, 2, 4])
    a.set(xlabel="time after stress step (s)", ylabel=r"predicted / true $J(t)$", ylim=(0.45, 5),
          xlim=(T_PLOT[0], T_PLOT[-1]), title="(c) creep compliance")
    a.set_xticks([1e-2, 1e1, 1e4, 1e7, 1e10])

    # (d) half-width of the 16-84% range of ln(predicted/true) against noise, both weights
    a = ax[1, 0]
    x = 100 * np.array(levels)
    hw = lambda q: 100 * 0.5 * (np.log(q[2]) - np.log(q[0]))  # noqa: E731
    qty = (("in window", lambda v: v["Q_ratio_in_pooled"], fs.INK),
           (r"$Q^{-1}$ at M$_2$", lambda v: v["Q_ratio_out"]["M2"], fs.SERIES[4]),
           (r"$J$ at 1 yr", lambda v: v["J_ratio_out"]["1 yr"], fs.SERIES[6]))
    for k, (lam, mk, ls) in enumerate(((lam_mod, "o", "-"), (lam_str, "s", ":"))):
        for name, get, c in qty:
            y = [hw(get(spec[f"{s:g}|{lam:g}"])) for s in levels]
            a.loglog(x * (0.95 if k == 0 else 1.05), y, marker=mk, color=c, ls=ls, ms=3.2, lw=0.9,
                     mfc=c if k == 0 else "white")
    a.loglog([0.7, 30], [0.7, 30], color=fs.MUTED, lw=0.6, ls="--")
    for name, get, c in qty:
        a.plot([], [], color=c, lw=1.4, label=name)
    a.set(xlabel=r"noise in $\ln Q^{-1}$ (%)", ylabel=r"16–84% half-width of $\ln$(pred/true) (%)",
          title="(d) spread against noise", xlim=(0.7, 30), ylim=(0.02, 400))
    a.legend(loc="lower right", fontsize=8, handlelength=1.6, borderaxespad=0.2)   # markers and dashed line: caption

    # (e) (T, d) posterior, plotted realisation
    a = ax[1, 1]
    lo, hi = SC["d_prior_mm"]
    a.axhspan(lo, hi, color=fs.BAND, zorder=0, lw=0)
    for s in levels:
        p = post[s][0]
        pm = p / p.max()
        # highest-posterior-density regions enclosing 95 and 68 % (gsmq.inversion.hpd_contour_levels); the cells
        # have equal measure in (T, ln d) (uniform T step, log-spaced d, prior uniform in T and ln d)
        lv, pr = inv.hpd_contour_levels(pm, (0.95, 0.68))
        a.contour(Tg, dg * 1e3, pm, levels=lv, colors=[col[s]], linestyles=[fs.STYLES[levels.index(s)]],
                  linewidths=[0.55 if q_ > 0.9 else 1.3 for q_ in pr])
    a.plot(ridge, dg * 1e3, color=fs.INK, lw=0.6, ls="--")
    a.plot(TRUTH["T"], TRUTH["d"] * 1e3, "*", color=fs.INK, ms=8, zorder=5)
    for s in levels:
        a.plot([], [], color=col[s], ls=fs.STYLES[levels.index(s)], label=lab[s])
    a.plot([], [], color=fs.INK, lw=0.6, ls="--", label="ridge")
    a.plot([], [], color=fs.INK2, lw=1.3, label="68%"); a.plot([], [], color=fs.INK2, lw=0.55, label="95%")
    a.set_yscale("log")
    a.set(xlabel="temperature (K)", ylabel="grain size (mm)", xlim=(1400, 1850), ylim=(0.12, 60),
          title=r"(e) $T$–$d$ posterior (68, 95%)")
    a.legend(loc="lower right", fontsize=8, handlelength=2.0, ncol=2, columnspacing=0.8)
    a.text(1405, hi * 0.85, "grain-size prior", fontsize=8, color=fs.MUTED, va="top")

    # (f) T marginal
    a = ax[1, 2]
    dT = Tg[1] - Tg[0]
    for s in levels:
        pT = post[s][0].sum(axis=0) / dT
        a.plot(Tg, pT * 1e3, color=col[s], ls=fs.STYLES[levels.index(s)], lw=1.1,
               label=f"{lab[s]}: sd {st[s]['T_sd_median']:.0f} K")  # median over draws
    pmax = max(post[s][0].sum(axis=0).max() for s in levels) / dT * 1e3
    a.vlines(TRUTH["T"], 0, 1.12 * pmax, color=fs.INK, lw=0.8)
    a.text(TRUTH["T"], 1.13 * pmax, "truth", ha="center", va="bottom", fontsize=8, color=fs.INK2)
    a.set(xlabel="temperature (K)", ylabel=r"$p(T)$ (10$^{-3}$ K$^{-1}$)", xlim=(1400, 1850),
          title=r"(f) temperature marginal")
    a.set_ylim(0, 2.4 * pmax)
    a.legend(loc="upper left", fontsize=8, handlelength=2.0)
    a.text(0.98, 0.68, f"ridge slope × prior sd\nof $\\ln d$: {prior_limited:.0f} K", transform=a.transAxes,
           ha="right", va="top", fontsize=8, color=fs.INK2)
    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    fig.savefig(ROOT / "build" / "fig_synth_inversion.pdf")
    fig.savefig(ROOT / "build" / "fig_synth_inversion.png", dpi=200)


if __name__ == "__main__":
    main()
