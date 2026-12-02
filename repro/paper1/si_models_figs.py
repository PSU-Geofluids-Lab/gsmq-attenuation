"""
Paper 1 SI, Section S5: the two multi-panel figures of the model library.

Fig. S1  build/p1_si_models_linear.{pdf,png}     one panel per linear model (classical, band, bulk)
Fig. S2  build/p1_si_models_nonlinear.{pdf,png}  power-law tangent, dislocation back stress, SCAM, bipotentials
         build/p1_si_models_figs.json            settings and a few plotted values per panel
Run (from the repository root):  python repro/paper1/si_models_figs.py      (about 2 min; the dislocation panel integrates the
nonlinear model at 14 points)

Parameters: repro/paper1/si_models_params.py (the same sets as si_models_checks.py, which writes the macros
quoted in the captions). Lines are GSM read-outs; open markers are the published closed forms or independent
integrations. Style: repro/figstyle.py.
"""
from __future__ import annotations
import json, math, pathlib, sys, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt   # noqa: E702

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro")); sys.path.insert(0, str(HERE))
import gsmq                                                                 # noqa: E402
from gsmq import rheology_library as rl, vbr_bridge as vb, vbr_reference as vr   # noqa: E402
from gsmq.bipotential import dp_bipotential, ArmstrongFrederick             # noqa: E402
from gsmq.dislocation import breithaupt_stress_dip_model                    # noqa: E402
import figstyle as fs                                                       # noqa: E402
import si_models_params as P                                                # noqa: E402

fs.apply()
plt.rcParams.update({"axes.titleweight": "normal"})
C, LS, INK2 = fs.SERIES, fs.STYLES, fs.INK2
MK = dict(ls="none", marker="o", mfc="none", ms=3.6, mew=0.8)
OUT = {}
warnings.simplefilter("ignore")


def panel(ax, tag, title):
    ax.set_title(f"({tag}) {title}", fontsize=8)


# =============================================================================== Fig. S1 (linear)
fig, AX = plt.subplots(4, 3, figsize=(0.95 * fs.SI_LINEWIDTH - 0.2, 225 * fs.MM))   # printed at 0.95\textwidth of the SI: 8 pt
ax = AX.ravel()

# (a) Maxwell
G, eta = P.MAXWELL["k"], P.MAXWELL["eta"]; tau = eta / G
mx = gsmq.MaxwellModel(G, eta)
x = np.logspace(-3, 3, 200); xm = np.logspace(-3, 3, 13)
M = mx.complex_modulus(x / tau); Ma = mx.modulus_analytical(xm / tau)
ax[0].loglog(x, M.real / G, color=C[0], ls=LS[0], label=r"$M'/G$")
ax[0].loglog(x, M.imag / G, color=C[1], ls=LS[1], label=r"$M''/G$")
ax[0].loglog(x, M.imag / M.real, color=C[2], ls=LS[2], label=r"$Q^{-1}$")
for k, q in enumerate((Ma.real / G, Ma.imag / G, Ma.imag / Ma.real)):
    ax[0].plot(xm, q, mec=C[k], **MK)
ax[0].set(xlabel=r"$\omega\tau_M$", ylabel="dimensionless", ylim=(1e-3, 1e6), xticks=[1e-2, 1, 1e2])
ax[0].legend(loc="upper right", fontsize=8)
panel(ax[0], "a", "Maxwell")

# (b) Kelvin-Voigt and its SLS approximants
Gk, ek = P.KV["G"], P.KV["eta"]; tkv = ek / Gk
x = np.logspace(-2, 5, 200)
ax[1].loglog(x, x, color=INK2, lw=2.2, label=r"KV, $\omega\tau_{KV}$")
for k, r in enumerate(P.KV_RATIOS):
    s = gsmq.StandardLinearSolid(r * Gk, Gk, ek)
    ax[1].loglog(x, s.Qinv(x / tkv), color=C[k], ls=LS[k + 1], label=rf"SLS, $k_1/G=10^{{{int(math.log10(r))}}}$")
ax[1].set(xlabel=r"$\omega\tau_{KV}$", ylabel=r"$Q^{-1}$", ylim=(1e-2, 1e12))   # headroom: legend above the curves
ax[1].legend(loc="upper left", fontsize=8)
panel(ax[1], "b", "Kelvin–Voigt as an SLS limit")

# (c) SLS
x = np.logspace(-3, 3, 300)
for k, r in enumerate(P.SLS_RATIOS):
    k1 = 70e9; k2 = r * k1; t_ = 1.0; e_ = t_ * (k1 + k2)
    s = gsmq.StandardLinearSolid(k1, k2, e_)
    Cr = k1 * k2 / (k1 + k2); D_ = k1 ** 2 / (k1 + k2)
    ax[2].loglog(x, s.Qinv(x), color=C[k], ls=LS[k], label=rf"$k_2/k_1={r:g}$")
    ax[2].plot([math.sqrt(Cr / k1)], [D_ / (2 * math.sqrt(Cr * k1))], ls="none", marker="o", color=C[k], ms=4)
ax[2].set(xlabel=r"$\omega\tau$", ylabel=r"$Q^{-1}$", ylim=(1e-3, 1e5), xticks=[1e-2, 1, 1e2])   # legend above the peaks
ax[2].legend(loc="upper right", fontsize=8)
panel(ax[2], "c", "standard linear solid")

# (d) Burgers
bu = gsmq.BurgersModel(**P.BURGERS)
f = np.logspace(-12, -3, 300); fm = np.logspace(-12, -3, 19)
ax[3].loglog(f, bu.Qinv(2 * np.pi * f), color=C[0], ls=LS[0], label="Burgers (GSM)")
J = bu.compliance_analytical(2 * np.pi * fm)
ax[3].plot(fm, -J.imag / J.real, mec=C[0], **MK, label="closed form")
ax[3].loglog(f, gsmq.MaxwellModel(P.BURGERS["k_M"], P.BURGERS["eta_M"]).Qinv(2 * np.pi * f), color=C[1], ls=LS[1],
             label="Maxwell alone")
tb, Db = bu.relaxation_spectrum_analytical()
for tv in tb:
    ax[3].axvline(1 / (2 * np.pi * tv), color=INK2, lw=0.6, ls=":")
fs.bands(ax[3], ("tidal",))
ax[3].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", ylim=(1e-8, 1e3))
ax[3].legend(loc="lower left", fontsize=8)
panel(ax[3], "d", "Burgers")
OUT["burgers_tau"] = tb.tolist()

# (e) Andrade: Q^-1(f), pseudo-Andrade
ap = P.ANDRADE
a3 = rl.AndradeCreepModel.from_tobie(ap["G"], ap["eta"], ap["alpha"], ap["beta_norm"], **P.ANDRADE_GRID)
wM2 = P.omega(P.P_M2)
pa = rl.pseudo_andrade_maxwell(a3, wM2)
f = np.logspace(-12, 1, 300); fm = np.logspace(-12, 1, 14)
ax[4].loglog(f, a3.Qinv(2 * np.pi * f), color=C[0], ls=LS[0], label="Maxwell–Andrade\n(GSM chain)")
J = a3.compliance_analytical(2 * np.pi * fm)
ax[4].plot(fm, -J.imag / J.real, mec=C[0], **MK, label="closed form")
ax[4].loglog(f, mx.Qinv(2 * np.pi * f), color=C[1], ls=LS[1], label="Maxwell")
ax[4].loglog(f, pa.Qinv(2 * np.pi * f), color=C[2], ls=LS[2], label="pseudo-Andrade\nat M2")
ax[4].axvline(1 / P.P_M2, color=INK2, lw=0.6, ls=":")
ax[4].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", ylim=(1e-6, 1e19), yticks=[1e-5, 1, 1e5, 1e10, 1e15])
ax[4].legend(loc="upper right", fontsize=8, handlelength=1.6)   # above the curves
panel(ax[4], "e", "Andrade (compliance form)")

# (f) Andrade in time: creep of Maxwell-Andrade, relaxation of pure Andrade (Mittag-Leffler)
Ga = ap["G"]
pure = rl.AndradeCreepModel(Ga, a3.beta, ap["alpha"], **P.ANDRADE_GRID)
t = np.logspace(0, 12, 200); tm = np.logspace(0, 12, 13)
ax[5].loglog(t, a3.creep_function(t) * Ga, color=C[0], ls=LS[0], label=r"$G\,J(t)$, Maxwell–Andrade")
ax[5].plot(tm, a3.creep_analytical(tm) * Ga, mec=C[0], **MK, label=r"$1+G\beta t^{\alpha}+Gt/\eta$")
ax[5].loglog(t, pure.relaxation_function(t) / Ga, color=C[1], ls=LS[1], label=r"$G(t)/G$, pure Andrade")
ax[5].plot(tm, rl.andrade_relaxation_function(tm, Ga, a3.beta, ap["alpha"]) / Ga, mec=C[1], **MK,
           label="Mittag-Leffler")
ax[5].set(xlabel="time t (s)", ylabel="dimensionless", ylim=(1e-2, 1e6), xticks=[1, 1e4, 1e8, 1e12])   # legend above the curves
ax[5].legend(loc="upper left", fontsize=8)
panel(ax[5], "f", "Andrade: creep and relaxation")

# (g) Sundberg-Cooper
sp = P.SUNDBERG
sc = rl.SundbergCooperModel(sp["G"], sp["eta"], sp["G_SC"], sp["eta_SC"], sp["alpha"], a3.beta, **P.ANDRADE_GRID)
f = np.logspace(-12, 1, 300)
ax[6].loglog(f, sc.Qinv(2 * np.pi * f), color=C[0], ls=LS[0], label="Sundberg–Cooper\n(GSM chain)")
J = sc.compliance_analytical(2 * np.pi * fm)
ax[6].plot(fm, -J.imag / J.real, mec=C[0], **MK, label="closed form")
ax[6].loglog(f, a3.Qinv(2 * np.pi * f), color=C[1], ls=LS[1], label="Maxwell–Andrade")
ax[6].axvline(1 / (2 * np.pi * sc.tau_SC), color=INK2, lw=0.6, ls=":")
ax[6].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", ylim=(1e-6, 1e9), yticks=[1e-6, 1e-3, 1, 1e3, 1e6, 1e9])
ax[6].legend(loc="upper right", fontsize=8, handlelength=1.6)   # above the curves
panel(ax[6], "g", "Sundberg–Cooper")

# (h) Extended Burgers (JF10), main-text P and d
st = P.JF10_STATE
f = np.logspace(-6, 2, 200); fm = np.logspace(-6, 2, 9)
ramp = fs.seq_ramp(len(P.JF10_FIG_T))
for k, T in enumerate(P.JF10_FIG_T):
    ol = gsmq.OlivineJF10(T=T, P=st["P"], d=st["d"], fit=st["fit"], ntau=st["ntau"])
    ax[7].loglog(f, ol.Qinv(2 * np.pi * f), color=ramp[k], ls="-", label=f"{T:.0f} K")
    ref = vr.eburgers_vbrc(fm, T, P_Pa=st["P"], d_um=st["d"] * 1e6, fit=st["fit"], ntau=st["ntau"])
    ax[7].plot(fm, ref["Qinv"], mec=ramp[k], **MK)
    if T == st["T"]:
        pj = vr.JF10[st["fit"]]; al, DB = pj["alf"], pj["DeltaB"]
        fb = np.logspace(-4, -0.5, 60); wb = 2 * np.pi * fb
        den = ol.tau_H ** al - ol.tau_L ** al
        J1 = (1 + DB * (al * np.pi / 2 / np.sin(np.pi * al / 2) * wb ** (-al) - ol.tau_L ** al) / den) / ol.G_U
        J2 = DB * al * np.pi / 2 / np.cos(np.pi * al / 2) * wb ** (-al) / den / ol.G_U + 1 / (wb * ol.eta_ss)
        ax[7].loglog(fb, J2 / J1, color=C[1], ls=LS[1], lw=1.0, label="band closed form")
ax[7].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", ylim=(1e-6, 1e4), xticks=[1e-6, 1e-4, 1e-2, 1])
ax[7].legend(loc="upper right", fontsize=8, handlelength=1.6)   # above the curves
panel(ax[7], "h", "extended Burgers (JF10)")

# (i) Cole: loss compliance
cp = P.COLE
cole = {k: rl.ColeModel(G=cp["G"], eta=cp["eta"], dD=cp["dD"], alpha_g=cp["alpha_g"], tau_d=cp["tau_d"], mode=k)
        for k in ("exact", "fk", "calibrated")}
x = np.logspace(-4, 4, 200); wx = x / cp["tau_d"]
Jp = rl.cole_published_Jstar(wx, cp["G"], np.inf, cp["dD"], cp["alpha_g"], cp["tau_d"])
ax[8].semilogx(x, -Jp.imag / cp["dD"], color=INK2, lw=2.2, label="printed (T25 eq. 14)")
for k, (key, lab) in enumerate((("exact", "exact chain,\nprinted sech density"),
                                ("fk", "Fuoss–Kirkwood chain"), ("calibrated", "closest admissible chain"))):
    m = cole[key]
    Ja = m.compliance(wx) - 1 / (1j * wx * m.eta)
    ax[8].semilogx(x, -Ja.imag / cp["dD"], color=C[k], ls=LS[k + 1], label=lab)
ax[8].set(xlabel=r"$\omega\tau_d$", ylabel=r"$J_2/\delta D$ (anelastic)", ylim=(0, 0.8), xticks=[1e-3, 1, 1e3],
          yticks=[0, 0.1, 0.2, 0.3, 0.4])   # legend above the peak
ax[8].legend(loc="upper left", fontsize=8)
panel(ax[8], "i", "Cole–Durell (ice)")
OUT["cole_peaks"] = {k: m.loss_peak()[1] for k, m in cole.items()}

# (j) Yamauchi-Takei
pp = P.PREMELT; C24 = vb.YT24_DIRECT_MELT
p = np.logspace(-14, 2, 160); wp = 1 / (p * pp["tau_m"])
for k, (Tn, phi) in enumerate(P.PREMELT_STATES):
    kw = dict(beta_B=C24["beta_B"], Beta_p=C24["Beta_p"], Delta_poro=C24["Lambda_poro"] * phi) if phi > 0 else {}
    qp = vb.Qinv_from_Jstar(vb.premelt_Jstar(wp, pp["Gu"], pp["tau_m"], Tn, phi=phi, **kw))
    if phi > 0:
        ex = vb.premelt_yt24_gsm(pp["Gu"], pp["tau_m"], Tn, phi, mode="exact"); ca = vb.premelt_yt24_gsm(pp["Gu"], pp["tau_m"], Tn, phi)
    else:
        ex = vb.premelt_gsm(pp["Gu"], pp["tau_m"], Tn, mode="exact"); ca = vb.premelt_gsm(pp["Gu"], pp["tau_m"], Tn)
    lab = rf"$T/T_s$={Tn:.2f}" + (rf", $\phi$={100*phi:.0f}%" if phi > 0 else "")
    ax[9].loglog(p, qp, color=C[k], ls="-", lw=1.8, label=lab)
    ax[9].loglog(p, ex.Qinv(wp), color=C[k], ls="--", lw=0.9)
    ax[9].loglog(p, ca.Qinv(wp), color=INK2, ls=":", lw=0.9)
ax[9].set(xlabel=r"normalised period $p=1/(\omega\tau_M)$", ylabel=r"$Q^{-1}$", ylim=(1e-4, 100), xticks=[1e-12, 1e-6, 1])
ax[9].legend(loc="upper left", fontsize=8)
panel(ax[9], "j", "Yamauchi–Takei (2016, 2024)")

# (k) McCarthy master curve
mp = P.MXW
wp = 1 / (p * mp["tau_m"])
mxe, mxc = vb.mxw_gsm(mp["Gu"], mp["tau_m"], mode="exact"), vb.mxw_gsm(mp["Gu"], mp["tau_m"])
ax[10].loglog(p, vb.Qinv_from_Jstar(vb.mxw_Jstar(wp, mp["Gu"], mp["tau_m"])), color=C[0], lw=1.8, label="printed (narrow kernel)")
ax[10].loglog(p, mxe.Qinv(wp), color=C[1], ls="--", lw=1.0, label="exact: printed\n" r"$X(\tau)$ as density")
ax[10].loglog(p, mxc.Qinv(wp), color=INK2, ls=":", lw=1.0, label="closest admissible")
ax[10].set(xlabel=r"normalised period $p=1/(\omega\tau_M)$", ylabel=r"$Q^{-1}$", ylim=(1e-4, 100), xticks=[1e-12, 1e-6, 1])
ax[10].legend(loc="upper left", fontsize=8, handlelength=1.6)   # above the curves
panel(ax[10], "k", "master curve (McCarthy 2011)")

# (l) bulk Maxwell vs bulk SLS: volumetric relaxation modulus
bp = P.BULK; tK = bp["zeta"] / bp["K"]
bm = rl.bulk_maxwell(bp["K"], bp["zeta"]); bs = rl.bulk_sls(bp["K"], bp["K_R"], tK)
t = np.logspace(-3, 3, 200) * tK
ax[11].semilogx(t / tK, rl.relaxation_function(bm, t) / bp["K"], color=C[0], ls=LS[0], label="bulk Maxwell\n(T25 eq. 19)")
ax[11].semilogx(t / tK, rl.relaxation_function(bs, t) / bp["K"], color=C[1], ls=LS[1], label=r"bulk SLS")
tmk = np.logspace(-3, 1, 9)
ax[11].plot(tmk, np.exp(-tmk), mec=C[0], **MK, label=r"$e^{-t/\tau}$")
ax[11].axhline(bp["K_R"] / bp["K"], color=INK2, lw=0.6, ls=":")
ax[11].set(xlabel=r"$t/\tau$, $\tau=\zeta/K_U$", ylabel=r"$K(t)/K_U$", ylim=(-0.03, 1.75), xticks=[1e-2, 1, 1e2],
           yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax[11].legend(loc="upper right", fontsize=8, handlelength=1.2)   # above the curves
panel(ax[11], "l", "bulk Maxwell vs bulk SLS")

fig.tight_layout(h_pad=0.8, w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(P.BUILD / f"p1_si_models_linear.{ext}")
plt.close(fig)
print("Fig. S1 written")

# =============================================================================== Fig. S2 (nonlinear)
fig, AX = plt.subplots(3, 3, figsize=(0.85 * fs.SI_LINEWIDTH - 0.3, 165 * fs.MM))   # printed at 0.85\textwidth of the SI: 8 pt
ax = AX.ravel()

# (a) power-law tangent
pl = P.POWERLAW
tan = rl.powerlaw_tangent_maxwell(pl["G"], pl["A"], pl["n"], pl["sigma0"])
sec = gsmq.MaxwellModel(pl["G"], tan.eta_sec)
taut = tan.eta_tan / pl["G"]


def nonlinear_modulus(wv, d=1e-9):
    """Integrated small-amplitude modulus of the nonlinear power-law body (gsmq.rheology_library)."""
    return rl.powerlaw_integrated_modulus(wv, pl["G"], pl["A"], pl["n"], pl["sigma0"], taut, d)


x = np.logspace(-2.5, 2.5, 200); xm = np.logspace(-2, 2, 9)
Mnl = np.array([nonlinear_modulus(v / taut) for v in xm])
ax[0].loglog(x, tan.Qinv(x / taut), color=C[0], ls=LS[0], label="tangent")
ax[0].loglog(x, sec.Qinv(x / taut), color=C[1], ls=LS[1], label="secant")
ax[0].plot(xm, Mnl.imag / Mnl.real, mec=INK2, **MK, label="nonlinear")
ax[0].set(xlabel=r"$\omega\tau_{\tan}$", ylabel=r"$Q^{-1}$", ylim=(1e-3, 1e9), xticks=[1e-2, 1, 1e2], yticks=[1e-2, 1, 1e2, 1e4, 1e6, 1e8])
ax[0].legend(loc="upper right", fontsize=8, handlelength=1.6)   # above the curves
panel(ax[0], "a", "power-law creep\nabout a bias")
OUT["powerlaw_nonlinear_Qinv"] = (Mnl.imag / Mnl.real).tolist()

# (b) Breithaupt stress reductions
m0, sig0, sr0 = breithaupt_stress_dip_model()
t = np.linspace(0, 1000, 2000)
reds = P.DISL_REDUCTIONS_PCT
for k, red in enumerate(reds):
    _, ep = m0.transient(t, lambda tt, r=red: sig0 * (1 - r / 100), sr0)
    ax[1].plot(t, ep * 1e3, color=C[k], ls=LS[k], label=f"{red}%")
    # direct label at the end of each curve (a legend did not fit beside the curves at 8 pt); curves that end
    # close to a neighbour are labelled on the side away from it (5% and 69% above, 40% and 79% below)
    below = k in (1, len(reds) - 1)
    ax[1].annotate(f"{red}%", (t[-1], ep[-1] * 1e3), xytext=(-2, -2 if below else 2),
                   textcoords="offset points", ha="right", va="top" if below else "bottom",
                   fontsize=8, color=C[k])
ax[1].axhline(0, color=INK2, lw=0.6)
# same convention as main-text Fig. 5a: eps_p in units of 1e-3 on a symmetric-log axis (no curve clipped)
ax[1].set_yscale("symlog", linthresh=0.05, linscale=0.6)
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator  # noqa: E402
_yt = [-10, -1, -0.1, 0, 0.1, 1, 10, 100]
ax[1].yaxis.set_major_locator(FixedLocator(_yt)); ax[1].yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in _yt]))
ax[1].yaxis.set_minor_locator(NullLocator())
ax[1].set(xlabel="time after reduction (s)", ylabel=r"plastic strain $\varepsilon_p$ ($10^{-3}$)", ylim=(-12, 300))   # headroom for the label of the top curve
panel(ax[1], "b", "dislocation:\nstress reductions")

# (c) exact tangent vs nonlinear, two biases
dc = gsmq.DislocationCreep(T=P.DISL["T"], d=P.DISL["d"], large_grain=True)
f = np.logspace(-5.5, -1, 200)
OUT["disl_points"] = {}
for k, bias in enumerate(P.DISL["biases"]):
    tg = dc.tangent_gsm(bias)
    ax[2].loglog(f, tg.Qinv(2 * np.pi * f), color=C[k], ls="-", label=f"exact tangent, {bias/1e6:.0f} MPa")
    ax[2].loglog(f, dc.tangent_sls(bias).Qinv(2 * np.pi * f), color=C[k], ls="--", lw=0.9)   # Hein SLS at sigma_p = bias
    q = []
    for fq in P.DISL_F:
        r = dc.forced_oscillation_full(fq, P.DISL_AMP, bias, ncyc=30, ppc=300)
        q.append(r["Qinv"])
    ax[2].plot(P.DISL_F, q, mec=C[k], **MK)
    OUT["disl_points"][f"{bias/1e6:.0f}MPa"] = q
ax[2].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", xticks=[1e-5, 1e-3, 1e-1])
ax[2].legend(loc="lower left", fontsize=8)
panel(ax[2], "c", "dislocation:\nexact tangent")

# (d) SCAM stress-strain; (e) damage viscosity; (f) brittle creep
sm = gsmq.SCAMModel()
for k, pc in enumerate(P.SCAM["pc"]):
    e, dsig, Dm = sm.constant_strain_rate(rate=P.SCAM["rate"], pc=pc)
    ip = int(np.argmax(dsig))
    ax[3].plot(e, dsig, color=C[k], ls=LS[k], label=f"{pc/1e6:.0f}")
    ax[3].plot([e[ip]], [dsig[ip]], ls="none", marker="o", color=C[k], ms=3.5)
    s_ = dsig * 1e6 / 1.5
    Dd = np.array([sm.D_dot(ds * 1e6, pc, d) for ds, d in zip(dsig, Dm)])
    ok = Dd > 0
    etaD = sm.G0 * sm.f(Dm[ok]) ** 2 / (abs(sm.fp) * Dd[ok])
    ax[4].semilogy(e[ok], etaD, color=C[k], ls=LS[k], label=f"{pc/1e6:.0f}")
ax[3].set(xlabel="axial strain (%)", ylabel="differential stress (MPa)", ylim=(-50, 2000), yticks=[0, 500, 1000, 1500])   # legend above
ax[3].legend(loc="upper left", title="$p_c$ (MPa)", title_fontsize=8, fontsize=8, handlelength=1.4)   # above the loading curves
panel(ax[3], "d", "SCAM: constant strain rate")
ax[4].set(xlabel="axial strain (%)", ylabel=r"$\eta_D$ (Pa s)", ylim=(1e12, 1e22))
# no legend: same paths and line styles as (d) (caption)
panel(ax[4], "e", "SCAM: damage viscosity")
for k, fr in enumerate(P.SCAM["holds"]):
    r = sm.brittle_creep(hold_fraction=fr, pc=150e6)
    ax[5].loglog(r["t"] / r["t_failure"], r["strain_rate"], color=C[k], ls=LS[k], label=f"{100*fr:.0f}%")
ax[5].set(xlabel=r"$t/t_f$", ylabel=r"strain rate (s$^{-1}$)", xlim=(1e-5, 1.2), ylim=(3e-10, 1e-1), xticks=[1e-4, 1e-2, 1])
ax[5].legend(loc="upper left", title="hold at (of peak)", title_fontsize=8, fontsize=8, ncol=3, handlelength=1.4,
             columnspacing=0.6)   # one row above the curves
panel(ax[5], "f", "SCAM: brittle creep, 150 MPa")

# (g, h) Armstrong-Frederick
afp = P.AF
af = ArmstrongFrederick(E=afp["E"], a=afp["a"], gamma=afp["gamma"], sigma_y=afp["sigma_y"])
em = afp["eps_max"]
eps = np.concatenate([np.linspace(0, em, 401)[1:], np.linspace(em, -em, 801)[1:], np.linspace(-em, em, 801)[1:]])
S, X, Dc, pcum = [], [], [], []
p_acc = 0.0; ep_old = 0.0
for e_ in eps:
    s_, x_ = af.step_strain(e_); S.append(s_); X.append(x_); Dc.append(af.Dcum)
    p_acc += abs(af.ep - ep_old); ep_old = af.ep; pcum.append(p_acc)
S, X, Dc, pcum = map(np.array, (S, X, Dc, pcum))
ax[6].plot(eps * 100, S, color=C[0], ls=LS[0], label=r"stress $\sigma$")
ax[6].plot(eps * 100, X, color=C[1], ls=LS[1], label=r"back stress $\sigma_{\mathrm{b}}$")
for sgn in (1, -1):
    ax[6].axhline(sgn * afp["a"] / afp["gamma"], color=INK2, lw=0.6, ls=":")
ax[6].set(xlabel="strain (%)", ylabel="stress (MPa)", ylim=(-450, 750))   # legend above the loop
ax[6].legend(loc="upper left", fontsize=8)
panel(ax[6], "g", "Armstrong–Frederick cycle")
ax[7].plot(pcum * 100, Dc, color=C[0], ls=LS[0], label=r"$\sum\mathcal{D}\,\Delta t$ (return map)")
Xs = afp["a"] / afp["gamma"]
ax[7].plot(pcum * 100, (afp["sigma_y"] + afp["gamma"] / afp["a"] * Xs ** 2) * pcum, color=C[1], ls=LS[1],
           lw=0.9, label=r"$(\sigma_y+\gamma\sigma_{\mathrm{b},s}^2/a)\,p$")
ax[7].plot(pcum * 100, afp["sigma_y"] * pcum, color=C[2], ls=LS[2], lw=0.9, label=r"$\sigma_y\,p$")
ax[7].set(xlabel=r"accumulated plastic strain $p$ (%)", ylabel=r"dissipated energy (MJ m$^{-3}$)", ylim=(-1, 52))   # legend above
ax[7].legend(loc="upper left", fontsize=8)
panel(ax[7], "h", "AF: cumulative dissipation")

# (i) Drucker-Prager: Fenchel-Young gap
dpp = P.DP; kk, a_f, a_g = dpp["k"], dpp["a_f"], dpp["a_g"]
rng = np.random.default_rng(3)


def dev(r):
    A = r.normal(size=(3, 3)); A = 0.5 * (A + A.T); return A - np.trace(A) / 3 * np.eye(3)


eeq = lambda e: math.sqrt(2 * np.tensordot(e, e))   # noqa: E731
gap_r, gap_g = [], []
for _ in range(dpp["n_rand"]):
    pmean = rng.uniform(-30, kk / a_f); s0 = dev(rng); t0 = math.sqrt(0.5 * np.tensordot(s0, s0))
    sg = s0 * (kk - a_f * pmean) * rng.uniform(0, 1) / t0 + pmean * np.eye(3)
    e = dev(rng) * rng.uniform(0.1, 3); fl = e + (a_g * eeq(e) + rng.exponential(1.0)) / 3 * np.eye(3)
    gap_r.append((dp_bipotential(fl, sg, kk, a_f, a_g) - float(np.tensordot(sg, fl))) / eeq(e))
for _ in range(dpp["n_graph"]):
    pmean = rng.uniform(-20, kk / a_f - 1); s0 = dev(rng); t0 = math.sqrt(0.5 * np.tensordot(s0, s0))
    e = rng.uniform(0.1, 2) * s0 / t0 / 2; fl = e + a_g * eeq(e) / 3 * np.eye(3)
    sg = s0 * (kk - a_f * pmean) / t0 + pmean * np.eye(3)
    b = dp_bipotential(fl, sg, kk, a_f, a_g); wdot = float(np.tensordot(sg, fl))
    gap_g.append(abs(b - wdot) / abs(wdot))
gap_r = np.array(gap_r); gap_g = np.array(gap_g)
bins = np.linspace(-17, 3, 41)
ax[8].hist(np.log10(np.maximum(gap_r, 1e-17)), bins=bins, color=C[0], alpha=0.75,
           label="random admissible pairs,\n" + r"gap / $\varepsilon_{\rm eq}$")
ax[8].hist(np.log10(np.maximum(gap_g, 1e-17)), bins=bins, color=C[1], alpha=0.75,
           label="on the flow rule,\n" + r"|gap| / $\sigma:\dot{\varepsilon}_p$")
ax[8].set(xlabel=r"$\log_{10}$ (normalised" "\nFenchel–Young gap)", ylabel="number of pairs", ylim=(0, 3600))   # legend above the bars
ax[8].legend(loc="upper left", fontsize=8)
panel(ax[8], "i", "Drucker–Prager bipotential")
OUT["dp_min_gap_random"] = float(gap_r.min()); OUT["dp_max_gap_graph"] = float(gap_g.max())
OUT["dp_n"] = [len(gap_r), len(gap_g)]

fig.tight_layout(h_pad=0.8, w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(P.BUILD / f"p1_si_models_nonlinear.{ext}")
plt.close(fig)
(P.BUILD / "p1_si_models_figs.json").write_text(json.dumps(OUT, indent=1))
print("Fig. S2 written;", {k: v for k, v in OUT.items() if k.startswith("dp")})
