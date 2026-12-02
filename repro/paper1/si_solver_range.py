"""
Paper 1 SI (Section S3, the secular route): how a dense eigensolver and the secular equation behave as the
spectrum widens, and whether every model of the papers builds without failure over the full parameter range
in which it is fitted or extrapolated.

Part A  Synthetic generalized Burgers chains: J_U = 1, Kelvin retardation times log-spaced over D decades
        (D = 2..30; 4 and 12 per decade; dJ_n proportional to tau_n^0.3, sum dJ_n = J_U), with and without
        a Maxwell dashpot 5 decades beyond the band. Each chain is solved three ways:
          secular  GSMModel.from_retardation (roots of J(-lambda) = 0, residues)
          dsygvd   scipy.linalg.eigh(K, H), SciPy's default for the full generalized problem (LAPACK
                   divide and conquer)
          dsygv    scipy.linalg.eigh(K, H, driver="gv") (LAPACK implicit QL/QR)
        and scored against the secular route by the largest relative error of a rate, the relative error
        of sum Delta_n, and the number of non-positive eigenvalues.
Part B  The secular route against a 90-digit eigensolver (mpmath.eigsy of H^-1/2 K H^-1/2 built from the same
        inputs) for three chains spanning 27 to 35 decades: rates, strengths weighted by sum Delta_n, and
        M*(w) over the whole band.
Part C  Every chain model of the papers over its fitting and extrapolation range: OlivineJF10 (both
        calibrations), MushJF10, the Yamauchi-Takei pre-melting and McCarthy master-curve chains (both modes).
        For each state: the model builds, the number of modes equals the number of retardation elements
        (+1 with a Maxwell dashpot), the sum rule holds, and M*(w) from the relaxation spectrum times J*(w)
        evaluated directly from the retardation inputs equals 1 over w in [1e-3 lambda_min, 1e3 lambda_max]
        (an eigensolver-free check). The default dense driver is run on the same matrices for comparison.

Outputs: build/p1_si_solver.tex (macros \\nSv...), build/p1_si_solver.json, build/p1_si_solver.png
Run (from the repository root): python repro/paper1/si_solver_range.py      (about 2-4 min)
"""
from __future__ import annotations
import json, math, pathlib, sys, time, warnings
import numpy as np
from scipy import linalg

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq.core import GSMModel                                   # noqa: E402
from gsmq.materials import OlivineJF10, MushJF10                  # noqa: E402
from gsmq import vbr_bridge as vb                                 # noqa: E402

BUILD = ROOT / "build"; BUILD.mkdir(exist_ok=True)
T0 = time.time()
OUT, MAC = {}, {}
EPS = np.finfo(float).eps


def sci(v, sig=1):
    v = float(v)
    if v == 0:
        return "0"
    e = math.floor(math.log10(abs(v))); m = v / 10 ** e
    if round(m, sig - 1) >= 10:
        m /= 10; e += 1
    ms = f"{m:.{sig - 1}f}" if sig > 1 else f"{m:.0f}"
    return f"10^{{{e}}}" if ms == "1" else f"{ms}\\times10^{{{e}}}"


def put(name, latex, note=""):
    MAC[name] = (latex, note)


# ------------------------------------------------------------------ A. synthetic chains
def chain(D, per_dec=4, alpha=0.3, maxwell_dec=None):
    n = int(round(D * per_dec)) + 1
    tau = np.logspace(0.0, D, n)
    w = tau ** alpha
    dJ = w / w.sum()
    eta = np.inf if maxwell_dec is None else tau.max() * 10.0 ** maxwell_dec     # J_U = 1: tau_M = eta
    return 1.0, dJ, tau, eta


def dense(m, driver):
    try:
        lam, V = linalg.eigh(m.K, m.H, driver=driver)
    except (linalg.LinAlgError, ValueError):
        return None
    Dd = (m.B @ V) ** 2 / lam
    o = np.argsort(lam)
    return lam[o], Dd[o]


def score(m, res):
    lam_ref = np.sort(1.0 / m.tau_n)
    if res is None:
        return dict(rate=np.inf, sum=np.inf, nonpos=-1)
    lam, Dd = res
    if lam.size != lam_ref.size:                                     # secular route dropped a pole-pinned root
        lam_ref = lam_ref[np.argmin(np.abs(np.log(np.abs(lam)[:, None] + 1e-300) - np.log(lam_ref)[None, :]), axis=1)]
    with np.errstate(invalid="ignore"):
        rate = float(np.max(np.abs(lam / lam_ref - 1.0)))
    return dict(rate=rate, sum=float(abs(Dd[lam > 0].sum() / m.Delta_n.sum() - 1.0)), nonpos=int(np.sum(lam <= 0)))


warnings.simplefilter("ignore")
SPANS = [2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 18, 20, 22, 24, 27, 30]
A = []
for per_dec in (4, 12):
    for mx in (None, 5):
        for D in SPANS:
            m = GSMModel.from_retardation(*chain(D, per_dec, maxwell_dec=mx))
            lam = 1.0 / m.tau_n
            row = dict(D=D, per_dec=per_dec, maxwell=mx is not None, n=int(lam.size),
                       span_rates=float(np.log10(lam.max() / lam.min())),
                       sumrule_secular=float(abs(m.Delta_n.sum() - m.C_u + m.C_relax) / m.C_u))
            for drv, tag in (("gvd", "dsygvd"), ("gv", "dsygv")):
                row[tag] = score(m, dense(m, drv))
            A.append(row)
OUT["A_synthetic"] = A


def first_fail(rows, tag, tol=1e-6):
    """Smallest band span D at which the dense route errs by more than tol in a rate."""
    bad = [r["D"] for r in rows if not (r[tag]["rate"] <= tol)]
    return min(bad) if bad else None


def last_ok(rows, tag, tol=1e-10):
    ok = [r["D"] for r in rows if r[tag]["rate"] <= tol]
    return max(ok) if ok else None


sub4 = [r for r in A if r["per_dec"] == 4 and not r["maxwell"]]
sub12 = [r for r in A if r["per_dec"] == 12 and not r["maxwell"]]
sub4m = [r for r in A if r["per_dec"] == 4 and r["maxwell"]]
put("nSvGvdFailFour", f"{first_fail(sub4, 'dsygvd')}", "dsygvd: smallest band span [decades] with rate error > 1e-6 (4 per decade)")
put("nSvGvdFailTwelve", f"{first_fail(sub12, 'dsygvd')}", "dsygvd: same, 12 per decade")
put("nSvGvdOkFour", f"{last_ok(sub4, 'dsygvd', 1e-10)}", "dsygvd: largest span with rate error <= 1e-10 (4 per decade)")
gv_worst = max(r["dsygv"]["rate"] for r in A)
put("nSvGvWorst", sci(gv_worst), "dsygv: worst rate error over all synthetic chains (to 30 decades)")
put("nSvGvdSumLost", f"{100 * min(1.0, max(r['dsygvd']['sum'] for r in sub4 if r['D'] >= 20)):.0f}",
    "dsygvd: sum Delta lost [%] for spans >= 20 decades (worst)")
nonpos_D = min(r["D"] for r in A if r["dsygvd"]["nonpos"] > 0)
put("nSvGvdNonposD", f"{nonpos_D}", "dsygvd: smallest span with non-positive eigenvalues [decades]")
put("nSvSecSumWorst", sci(max(r["sumrule_secular"] for r in A)), "secular: worst sum-rule residual over synthetic chains")
put("nSvEpsInvDec", f"{-math.log10(EPS):.1f}", "log10(1/eps) for IEEE double")

# ------------------------------------------------------------------ B. secular vs 90-digit arithmetic
try:
    import mpmath as mp
    mp.mp.dps = 90
    B = []
    for D, pdec, mx in ((27, 2, None), (30, 2, 5), (20, 4, 10)):
        J_U, dJ, tau, eta = chain(D, pdec, maxwell_dec=mx)
        m = GSMModel.from_retardation(J_U, dJ, tau, eta)
        o = np.argsort(1.0 / m.tau_n); lam_s = (1.0 / m.tau_n)[o]; D_s = m.Delta_n[o]
        dJm = [mp.mpf(x) for x in dJ]; tm = [mp.mpf(x) for x in tau]
        k = [1 / x for x in dJm]; et = [t / x for t, x in zip(tm, dJm)]
        if np.isfinite(eta):
            k.append(mp.mpf(0)); et.append(mp.mpf(eta))
        n = len(k); s = [1 / mp.sqrt(e) for e in et]
        C = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                C[i, j] = (mp.mpf(J_U) ** -1 + (k[i] if i == j else 0)) * s[i] * s[j]
        E, Q = mp.eigsy(C)
        lam = np.array([float(E[i]) for i in range(n)]); oo = np.argsort(lam)
        Dm = np.array([float(mp.fsum(-(1 / mp.mpf(J_U)) * s[i] * Q[i, kk] for i in range(n)) ** 2 / E[kk])
                       for kk in range(n)])[oo]
        lam = lam[oo]
        w = np.logspace(np.log10(lam.min()) - 2, np.log10(lam.max()) + 2, 400)

        def Mw(L, Dd):
            return 1.0 / J_U - np.sum(Dd[None, :] / (1 + 1j * w[:, None] / L[None, :]), axis=1)
        B.append(dict(D=D, per_dec=pdec, maxwell=mx is not None, n=n, span=float(np.log10(lam.max() / lam.min())),
                      rate=float(np.max(np.abs(lam_s / lam - 1))),
                      strength_weighted=float(np.max(np.abs(D_s - Dm)) / Dm.sum()),
                      M=float(np.max(np.abs(Mw(lam_s, D_s) / Mw(lam, Dm) - 1)))))
    OUT["B_mp90"] = B
    put("nSvMpSpanMax", f"{max(b['span'] for b in B):.0f}", "largest rate span checked at 90 digits [decades]")
    put("nSvMpRate", sci(max(b["rate"] for b in B)), "secular vs 90 digits: worst rate error")
    put("nSvMpStrength", sci(max(b["strength_weighted"] for b in B)), "secular vs 90 digits: worst |dDelta|/sum Delta")
    put("nSvMpM", sci(max(b["M"] for b in B)), "secular vs 90 digits: worst relative error of M*(w)")
except ImportError:                                                  # mpmath is a SymPy dependency
    OUT["B_mp90"] = "mpmath not available"


# ------------------------------------------------------------------ C. the models of the papers over their ranges
def J_direct(m, w):
    J = m.J_U + np.sum(m.dJ_ret[None, :] / (1 + 1j * w[:, None] * m.tau_ret[None, :]), axis=1)
    if np.isfinite(m.eta_ss):
        J = J + 1.0 / (1j * w * m.eta_ss)
    return J


def check_model(make):
    rec = dict(ok=False)
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            m = make()
    except Exception as e:                                           # a failure is a result, recorded
        rec["error"] = f"{type(e).__name__}: {e}"[:200]
        return rec
    rec["warnings"] = sorted({str(x.message)[:120] for x in wl})
    lam = 1.0 / m.tau_n
    n_exp = m.dJ_ret.size + (1 if np.isfinite(m.eta_ss) else 0)
    w = np.logspace(np.log10(lam.min()) - 3, np.log10(lam.max()) + 3, 600)
    dual = float(np.max(np.abs(m.complex_modulus(w) * J_direct(m, w) - 1.0)))
    d = score(m, dense(m, "gvd"))
    rec.update(ok=bool(dual < 1e-8), all_modes=bool(lam.size == n_exp), n=int(lam.size), n_expected=int(n_exp),
               span=float(np.log10(lam.max() / lam.min())),
               span_band=float(np.log10(m.tau_ret.max() / m.tau_ret.min())), dual=dual,
               sumrule=float(abs(m.Delta_n.sum() - (m.C_u - m.C_relax)) / m.C_u), gvd_rate=d["rate"],
               gvd_nonpos=d["nonpos"])
    return rec


C = {}
Ts = np.linspace(900.0, 2000.0, 12); Ps = np.array([0.0, 3e9, 8e9, 15e9]); ds = np.logspace(-6, np.log10(5e-2), 7)
for fit in ("bg_only", "bg_peak"):
    rows = []
    for T in Ts:
        for P in Ps:
            for d in ds:
                r = check_model(lambda: OlivineJF10(T=T, P=P, d=d, fit=fit))
                r.update(T=float(T), P=float(P), d=float(d)); rows.append(r)
    C[f"OlivineJF10_{fit}"] = rows
rows = []
PHIS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.19)           # MushJF10 needs c_mu phi < 0.8 (phi < 0.2)
put("nSvPhiMaxPct", f"{100 * max(PHIS):.0f}", "largest melt fraction of the mush states [%]")
for phi in PHIS:
    for T in (1300.0, 1500.0, 1700.0):
        for d in (1e-3, 5e-3, 2e-2):
            r = check_model(lambda: MushJF10(phi=phi, T=T, P=3e9, d=d)); r.update(phi=phi, T=T, d=d); rows.append(r)
C["MushJF10"] = rows
for name, fn in (("premelt_YT16", vb.premelt_gsm), ("master_McCarthy11", vb.mxw_gsm)):
    for mode in ("calibrated", "exact"):
        rows = []
        if name == "premelt_YT16":
            for Tn in (0.6, 0.8, 0.9, 0.94, 0.97, 0.99, 1.0, 1.01, 1.03, 1.05):
                for phi in (0.0, 0.01, 0.05):
                    r = check_model(lambda: fn(70e9, 1e5, Tn, phi=phi, mode=mode)); r.update(Tn=Tn, phi=phi); rows.append(r)
        else:
            for tau_m in (1e-2, 1.0, 1e3, 1e6, 1e9, 1e12):
                r = check_model(lambda: fn(70e9, tau_m, mode=mode)); r.update(tau_m=tau_m); rows.append(r)
        C[f"{name}_{mode}"] = rows
OUT["C_models"] = C

summary = {}
for k, rows in C.items():
    good = [r for r in rows if r.get("ok")]
    summary[k] = dict(states=len(rows), ok=len(good),
                      span_max=max((r["span"] for r in good), default=float("nan")),
                      dual_max=max((r["dual"] for r in good), default=float("nan")),
                      sum_max=max((r["sumrule"] for r in good), default=float("nan")),
                      gvd_fail=sum(1 for r in good if not (r["gvd_rate"] <= 1e-6)),
                      missing_modes=sum(r["n_expected"] - r["n"] for r in good),
                      states_missing=sum(1 for r in good if not r["all_modes"]),
                      errors=sorted({r["error"] for r in rows if "error" in r})[:3])
OUT["C_summary"] = summary
n_states = sum(s["states"] for s in summary.values()); n_ok = sum(s["ok"] for s in summary.values())
put("nSvStates", f"{n_states}", "model states checked (all chain models, full ranges)")
put("nSvStatesOk", f"{n_ok}", "model states that build and pass")
put("nSvDualWorst", sci(max(s["dual_max"] for s in summary.values())), "worst |M* J* - 1| over all states")
put("nSvSumWorst", sci(max(s["sum_max"] for s in summary.values())), "worst sum-rule residual over all states")
put("nSvSpanMaxModels", f"{max(s['span_max'] for s in summary.values()):.0f}", "widest rate span among the model states [decades]")
put("nSvMcSpan", f"{max(summary[k]['span_max'] for k in ('premelt_YT16_exact', 'master_McCarthy11_exact')):.0f}",
    "master-curve chains (exact mode): widest rate span [decades]")
put("nSvDmax", f"{max(SPANS)}", "widest band span of the synthetic chains [decades]")
olv = C["OlivineJF10_bg_only"] + C["OlivineJF10_bg_peak"]
put("nSvOlSpanMin", f"{min(r['span'] for r in olv if r.get('ok')):.0f}", "OlivineJF10 rate span, min over range [decades]")
put("nSvOlSpanMax", f"{max(r['span'] for r in olv if r.get('ok')):.0f}", "OlivineJF10 rate span, max over range [decades]")
put("nSvOlGvdWorst", sci(max(r["gvd_rate"] for r in olv if r.get("ok"))), "OlivineJF10: worst dsygvd rate error over range")
gvd_fail_states = sum(s["gvd_fail"] for s in summary.values())
put("nSvGvdFailStates", f"{gvd_fail_states}", "model states where dsygvd errs by > 1e-6 in a rate")
put("nSvTmin", f"{Ts.min():.0f}"); put("nSvTmax", f"{Ts.max():.0f}")
put("nSvPmax", f"{Ps.max() / 1e9:.0f}")
put("nSvDmin", "1"); put("nSvDmaxMm", f"{ds.max() * 1e3:.0f}")

# ------------------------------------------------------------------ figure
sys.path.insert(0, str(ROOT / "repro"))
import figstyle as fs                                                 # noqa: E402
import matplotlib; matplotlib.use("Agg")                              # noqa: E402
import matplotlib.pyplot as plt                                       # noqa: E402
fs.apply()
fig, ax = plt.subplots(1, 2, figsize=(fs.SI_LINEWIDTH - 0.45, 0.36 * fs.WIDTH_2COL))   # SI line width less the savefig pad: 8 pt
floor = 1e-17
for per_dec, ls in ((4, "-"), (12, "--")):
    rows = [r for r in A if r["per_dec"] == per_dec and not r["maxwell"]]
    D = [r["D"] for r in rows]
    for tag, col, lab in (("dsygvd", fs.SERIES[1], "divide and conquer"),
                          ("dsygv", fs.SERIES[0], "QR")):
        y = [min(max(r[tag]["rate"], floor), 1e3) for r in rows]
        ax[0].semilogy(D, y, ls, color=col, marker="o", ms=3, label=lab if per_dec == 4 else None)
ax[0].axhline(1e-6, color=fs.MUTED, lw=0.6, ls=":")
ax[0].axvline(-math.log10(EPS), color=fs.MUTED, lw=0.6)
ax[0].text(-math.log10(EPS) + 0.3, 1e-15, r"$\log_{10}(1/\epsilon)$", color=fs.INK2, fontsize=8)
ax[0].set_xlabel("span of the retardation times (decades)")
ax[0].set_ylabel("largest relative error of a rate")
ax[0].set_ylim(1e-16, 1e8)
ax[0].legend(loc="upper left", fontsize=8, handlelength=1.8)   # above the curves at left; line style (4 or 12 per decade): caption
ax[0].set_title("(a) dense solvers on Burgers chains")
for k, mk, col in (("OlivineJF10_bg_only", "o", fs.SERIES[0]), ("OlivineJF10_bg_peak", "s", fs.SERIES[2]),
                   ("MushJF10", "^", fs.SERIES[3]), ("premelt_YT16_exact", "D", fs.SERIES[1]),
                   ("premelt_YT16_calibrated", "v", fs.SERIES[4]), ("master_McCarthy11_exact", "P", fs.SERIES[6]),
                   ("master_McCarthy11_calibrated", "X", fs.SERIES[5])):
    good = [r for r in C[k] if r.get("ok")]
    ax[1].semilogy([r["span"] for r in good], [max(r["dual"], floor) for r in good], mk, color=col, ms=3,
                   mfc="none", mew=0.8, label=k.replace("_", " "))
ax[1].set_xlabel("span of the relaxation rates (decades)")
ax[1].set_ylabel(r"max $|M^*(\omega)\,J^*(\omega)-1|$")
ax[1].set_ylim(1e-17, 1e-8)
ax[1].legend(loc="upper left", fontsize=8, ncol=2)
ax[1].set_title("(b) secular solver, every model state")
fig.tight_layout(w_pad=1.5)
fig.savefig(BUILD / "p1_si_solver.pdf"); fig.savefig(BUILD / "p1_si_solver.png"); plt.close(fig)

# ------------------------------------------------------------------ write
(BUILD / "p1_si_solver.json").write_text(json.dumps(dict(out=OUT, macros={k: v[0] for k, v in MAC.items()}),
                                                     indent=1, default=float))
with open(BUILD / "p1_si_solver.tex", "w") as f:
    f.write("% generated by repro/paper1/si_solver_range.py -- do not edit\n")
    for k, (v, note) in MAC.items():
        f.write(f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}  % {note}\n")
print(json.dumps(summary, indent=1, default=float))
for k, (v, note) in MAC.items():
    print(f"{k:22s} {v:24s} {note}")
print(f"done in {time.time() - T0:.0f} s")
