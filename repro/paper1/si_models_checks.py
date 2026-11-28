"""
Paper 1 SI, Section S5 (model library): every closed form written in paper1/si/SI_models*.tex is checked
here against an independent gsmq computation, and every number quoted in the worked examples is
computed here and written as a LaTeX macro.

Outputs
    build/p1_si_models_numbers.tex   macros \\nSM... (worked-example numbers and check residuals)
    build/p1_si_models_checks.json   the same values with notes
    build/p1_si_models_log.txt       human-readable log (one line per check, with the residual)
Run (from the repository root):  python repro/paper1/si_models_checks.py      (about 1-2 min)

A residual is max |formula / gsmq - 1| over the stated grid unless the note says "absolute".
Nothing here changes gsmq; parameters come from repro/paper1/si_models_params.py.
"""
from __future__ import annotations
import json, math, pathlib, re, sys, time, warnings
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar, brentq
from scipy.special import gamma as Gam

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import gsmq                                                              # noqa: E402
from gsmq import rheology_library as rl, vbr_bridge as vb, vbr_reference as vr   # noqa: E402
from gsmq.bipotential import dp_bipotential, check_bipotential, ArmstrongFrederick   # noqa: E402
from gsmq.dislocation import breithaupt_stress_dip_model                # noqa: E402
import si_models_params as P                                            # noqa: E402

T0 = time.time()
NUMS, LOG = {}, []


# ------------------------------------------------------------------ formatting helpers
def sci(v, sig=2):
    """LaTeX number: plain decimal for 1e-3 <= |v| < 1e4, else m x 10^e (m dropped when 1)."""
    v = float(v)
    if v == 0:
        return "0"
    if 1e-3 <= abs(v) < 1e4:
        s = f"{float(f'{v:.{sig}g}'):g}"      # round to sig figures, never exponent form
        return s
    e = math.floor(math.log10(abs(v)))
    m = f"{v / 10 ** e:.{sig}g}"
    if m == "10":
        m, e = "1", e + 1
    return f"10^{{{e}}}" if m == "1" else f"{m}\\times10^{{{e}}}"


def resid(v):
    """Residual rounded UP to one significant figure (so the quoted bound is never optimistic)."""
    v = abs(float(v))
    if v == 0:
        return "0"
    e = math.floor(math.log10(v))
    m = math.ceil(v / 10 ** e - 1e-9)
    if m >= 10:
        m, e = 1, e + 1
    return f"10^{{{e}}}" if m == 1 else f"{m}\\times10^{{{e}}}"


def fixed(v, nd):
    return f"{float(v):.{nd}f}"


def put(name, value, latex, note):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(name)
    if name in NUMS:
        raise ValueError(f"duplicate macro {name}")
    NUMS[name] = dict(value=float(value), latex=latex, note=note)


def chk(name, value, note, limit=None):
    """Record a residual; `limit` is the tolerance the check must meet (asserted)."""
    put(name, value, resid(value), "RESIDUAL: " + note)
    status = ""
    if limit is not None:
        status = "PASS" if abs(value) <= limit else "FAIL"
        if status == "FAIL":
            LOG.append(f"!! {name}: {value:.3e} exceeds {limit:.1e}  ({note})")
    LOG.append(f"[check] {name:28s} {value:10.3e}  {status:4s}  {note}")


def num(name, value, note, sig=2, latex=None):
    put(name, value, latex if latex is not None else sci(value, sig), note)
    LOG.append(f"[num]   {name:28s} {value:12.5g}  {note}")


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a / b - 1)))


def section(title):
    LOG.append(""); LOG.append(f"=== {title}  ({time.time() - T0:.0f} s)")


# ================================================================== (A1) Maxwell
section("A1 Maxwell (Tobie et al. 2025 Fig. 2, eq. 18)")
G, eta = P.MAXWELL["k"], P.MAXWELL["eta"]
mx = gsmq.MaxwellModel(G, eta)
tauM = eta / G
wM2 = P.omega(P.P_M2)
w = np.logspace(-14, 2, 400)
num("SMMxG", G / 1e9, "silicate shear modulus [GPa] (T25 Fig. 3)", latex=f"{G/1e9:.0f}")
num("SMMxEta", eta, "silicate viscosity [Pa s] (T25 Fig. 3)")
num("SMMxTau", tauM, "Maxwell time eta/G [s]")
num("SMMxTauYr", tauM / 3.15576e7, "Maxwell time [yr]", latex=f"{tauM/3.15576e7:.0f}")
num("SMMxQMtwo", float(mx.Qinv(np.array([wM2]))[0]), "Q^-1 of the silicate Maxwell body at M2")
num("SMMxWtauMtwo", wM2 * tauM, "omega tau_M at M2")
chk("SMChkMxEqEighteen", rel(mx.complex_modulus(w), mx.modulus_analytical(w)),
    "GSM M*(w) vs T25 eq. 18, f in 1e-14..1e2 rad/s", 1e-10)
tt = np.logspace(-2, 13, 200)
chk("SMChkMxCreep", rel(mx.creep_function(tt), mx.creep_analytical(tt)), "J(t) Gibbs route vs 1/G + t/eta", 1e-10)
chk("SMChkMxRelax", rel(mx.relaxation_function(tt[tt < 20 * tauM]), mx.relaxation_analytical(tt[tt < 20 * tauM])),
    "G(t) vs G exp(-t/tau_M)", 1e-10)
# Europa: the viscosity that maximises Im mu at fixed period (T25 Fig. 4)
Gi = P.ICE["G"]; wE = P.omega(P.P_EUROPA)
res = minimize_scalar(lambda le: -float(gsmq.MaxwellModel(Gi, 10 ** le).M_double_prime(np.array([wE]))[0]),
                      bounds=(10, 18), method="bounded", options=dict(xatol=1e-12))
eta_opt = Gi / wE
num("SMMxEtaOpt", eta_opt, "Europa (3.55 d): viscosity maximising Im mu of Maxwell ice, eta* = G/omega [Pa s]")
num("SMMxIceG", Gi / 1e9, "ice shear modulus [GPa] (T25 Fig. 3)", latex=f"{Gi/1e9:.1f}")
num("SMMxEuropaDays", P.P_EUROPA / 86400, "Europa tidal period [d]", latex="3.55")
chk("SMChkMxEtaOpt", abs(10 ** res.x / eta_opt - 1), "numerical argmax_eta M'' vs G/omega", 1e-6)
chk("SMChkMxLossMax", abs(-res.fun / (Gi / 2) - 1), "max_eta M'' vs G/2", 1e-9)

# ================================================================== (A2) Kelvin-Voigt
section("A2 Kelvin-Voigt")
Gk, ek = P.KV["G"], P.KV["eta"]
tauKV = ek / Gk
num("SMKvTau", tauKV, "tau_KV = eta_KV/G_KV [s] (T25 silicate Kelvin element)")
num("SMKvTauDays", tauKV / 86400, "tau_KV [d]", latex=f"{tauKV/86400:.1f}")
num("SMKvQMtwo", wM2 * tauKV, "Q^-1 = omega tau_KV at M2", sig=3)
x = np.logspace(-3, 1, 81)                             # omega tau_KV
for r_, nm in zip(P.KV_RATIOS, ("Two", "Four", "Six")):
    s = gsmq.StandardLinearSolid(r_ * Gk, Gk, ek)
    err = rel(s.compliance(x / tauKV), 1 / (Gk + 1j * x * Gk))
    bound = float(np.max(np.sqrt(1 + x ** 2))) / r_
    num(f"SMKvErr{nm}", err, f"max |J*_SLS/J*_KV - 1| for k1/G = {r_:.0e}, w tau_KV in 1e-3..10")
    LOG.append(f"         predicted sqrt(1+(w tau)^2)/ratio = {bound:.3e}")
    assert abs(err / bound - 1) < 1e-3, (err, bound)     # the bound is attained at w tau_KV = 10
kv = gsmq.KelvinVoigtModel(Gk, ek)
chk("SMChkKvCreep", rel(kv.creep_function(tt[tt > 1]) - kv.J_U, kv.creep_analytical(tt[tt > 1])),
    "KelvinVoigtModel J(t) vs (1/G)(1 - exp(-t/tau)) (k1/G = 1e12, after removing the unrelaxed compliance 1/k1)", 1e-9)

# ================================================================== (A3) SLS
section("A3 Standard linear solid")
k1, k2, es = P.SLS["k1"], P.SLS["k2"], P.SLS["eta"]
s = gsmq.StandardLinearSolid(k1, k2, es)
tau_s = es / (k1 + k2); Cr = k1 * k2 / (k1 + k2); Dl = k1 ** 2 / (k1 + k2)
num("SMSlsKone", k1 / 1e9, "k1 [GPa]", latex=f"{k1/1e9:.0f}")
num("SMSlsKtwo", k2 / 1e9, "k2 [GPa]", latex=f"{k2/1e9:.0f}")
num("SMSlsEta", es, "eta [Pa s]")
num("SMSlsTau", tau_s, "tau = eta/(k1+k2) [s]", latex=f"{tau_s:.0f}")
num("SMSlsDelta", Dl / 1e9, "Delta [GPa]", latex=f"{Dl/1e9:.0f}")
num("SMSlsCr", Cr / 1e9, "C_r [GPa]", latex=f"{Cr/1e9:.0f}")
num("SMSlsTauRet", tau_s * k1 / Cr, "tau_ret = tau C_u/C_r [s]", latex=f"{tau_s*k1/Cr:.0f}")
xs = math.sqrt(Cr / k1); qpk = Dl / (2 * math.sqrt(Cr * k1)); q1 = Dl / (2 * Cr + Dl)
num("SMSlsXpeak", xs, "omega tau at the Q^-1 peak = sqrt(C_r/C_u)", latex=fixed(xs, 3))
num("SMSlsQpeak", qpk, "Q^-1 peak = Delta/(2 sqrt(C_r C_u))", latex=fixed(qpk, 3))
num("SMSlsQone", q1, "Q^-1 at omega tau = 1 = Delta/(2 C_r + Delta)", latex=fixed(q1, 3))
r_ = minimize_scalar(lambda lx: -float(s.Qinv(np.array([math.exp(lx) / tau_s]))[0]), bounds=(-6, 6),
                     method="bounded", options=dict(xatol=1e-12))
chk("SMChkSlsPeak", max(abs(math.exp(r_.x) / xs - 1), abs(-r_.fun / qpk - 1)),
    "numerical Q^-1 maximum (location, height) vs closed form", 1e-6)
chk("SMChkSlsCreep", rel(s.creep_function(tt[tt < 1e3]), s.creep_analytical(tt[tt < 1e3])),
    "J(t) vs 1/k1 + (1/k2)(1 - exp(-t k2/eta))", 1e-10)

# ================================================================== (A4) Burgers
section("A4 Burgers (T25 silicate parameters)")
bp = P.BURGERS
bu = gsmq.BurgersModel(**bp)
tau_b, D_b = bu.relaxation_spectrum_analytical()
num("SMBuTauFast", tau_b[0], "fast relaxation time [s]")
num("SMBuTauSlow", tau_b[1], "slow relaxation time [s]")
num("SMBuEtaK", bp["eta_K"], "Kelvin (and Sundberg-Cooper) dashpot eta_K [Pa s] (T25 Fig. 3)")
num("SMBuDeltaFast", D_b[0] / 1e9, "fast strength [GPa]", sig=4)
num("SMBuDeltaSlow", D_b[1] / 1e9, "slow strength [GPa]", sig=4)
chk("SMChkBuGep", max(rel(np.sort(bu.tau_n), tau_b), rel(bu.Delta_n[np.argsort(bu.tau_n)], D_b)),
    "closed-form quadratic roots/residues vs dense GEP of (K, H)", 1e-10)
chk("SMChkBuSum", abs(D_b.sum() / bp["k_M"] - 1), "sum rule Delta_1 + Delta_2 = k_M (C_r = 0)", 1e-12)
chk("SMChkBuJ", rel(bu.compliance(w), bu.compliance_analytical(w)), "J* GEP route vs series-compliance form", 1e-10)
tf_approx = bp["eta_K"] / (bp["k_M"] + bp["k_K"])
ts_approx = bp["eta_M"] * (bp["k_M"] + bp["k_K"]) / (bp["k_M"] * bp["k_K"])
num("SMBuFastApproxErr", abs(tau_b[0] / tf_approx - 1), "|tau_fast/(eta_K/(k_M+k_K)) - 1| (eta_K << eta_M)")
num("SMBuSlowApproxErr", abs(tau_b[1] / ts_approx - 1), "|tau_slow/(eta_M(k_M+k_K)/(k_M k_K)) - 1|")
# secondary Q^-1 maximum: the Kelvin element + unrelaxed spring behaves as an SLS
r_ = minimize_scalar(lambda lw: -float(bu.Qinv(np.array([math.exp(lw)]))[0]), bounds=(math.log(1e-8), math.log(1e-3)),
                     method="bounded", options=dict(xatol=1e-12))
w_sec = math.exp(r_.x); q_sec = -r_.fun
kM, kK, eK = bp["k_M"], bp["k_K"], bp["eta_K"]
w_sls = math.sqrt(kK * (kM + kK)) / eK
D_ = kM ** 2 / (kM + kK); Cr_ = kM * kK / (kM + kK)
q_sls = D_ / (2 * math.sqrt(Cr_ * kM))
num("SMBuFsec", w_sec / (2 * math.pi), "frequency of the secondary Q^-1 maximum [Hz]")
num("SMBuPsecDays", 2 * math.pi / w_sec / 86400, "its period [d]", latex=f"{2*math.pi/w_sec/86400:.0f}")
num("SMBuQsec", q_sec, "secondary Q^-1 maximum", latex=fixed(q_sec, 3))
chk("SMChkBuSecPeak", max(abs(w_sec / w_sls - 1), abs(q_sec / q_sls - 1)),
    "secondary maximum vs the SLS formula for the Kelvin element + k_M (location, height)", 2e-2)

# ================================================================== (B1) Andrade
section("B1 Andrade (Tobie/Efroimsky compliance form)")
ap = P.ANDRADE
a3 = rl.AndradeCreepModel.from_tobie(ap["G"], ap["eta"], ap["alpha"], ap["beta_norm"], **P.ANDRADE_GRID)
al = ap["alpha"]; beta = a3.beta; Ga = ap["G"]; tauMa = ap["eta"] / Ga
Cden = beta * Gam(1 + al) * math.sin(al * math.pi) / math.pi
num("SMAnAlpha", al, "Andrade exponent", latex=f"{al:.1f}")
num("SMAnBeta", beta, "beta = 1/(G tau_M^alpha) [Pa^-1 s^-alpha]")
num("SMAnC", Cden, "retardation density prefactor C = beta Gamma(1+a) sin(a pi)/pi")
num("SMAnNdof", a3.n_dof, "internal variables of the AndradeCreepModel chain", latex=f"{a3.n_dof:d}")
num("SMAnPerDecade", P.ANDRADE_GRID["per_decade"], "modes per decade", latex=f"{P.ANDRADE_GRID['per_decade']:d}")
num("SMAnTauMin", P.ANDRADE_GRID["tau_min"], "chain window, shortest retardation time [s]")
num("SMAnTauMax", P.ANDRADE_GRID["tau_max"], "chain window, longest retardation time [s]")
fA = np.logspace(-12, 2, 300); wA = 2 * np.pi * fA
chk("SMChkAnJ", rel(a3.compliance(wA), a3.compliance_analytical(wA)),
    "chain J*(w) vs 1/G + beta Gamma(1+a)(iw)^-a + 1/(iw eta), f = 1e-12..1e2 Hz", 1e-6)
tA = np.logspace(-2, 12, 200)
chk("SMChkAnCreep", rel(a3.creep_function(tA), a3.creep_analytical(tA)),
    "chain J(t) vs 1/G + beta t^a + t/eta, t = 1e-2..1e12 s", 1e-6)
# Mellin identity by direct quadrature (independent of the chain)
errm = 0.0
for ww in (1e-9, 1e-4, 1.0):
    c = -math.log(ww)                                   # v = ln(w tau), tau = exp(v + c)
    f_re = lambda v: Cden * math.exp(al * (v + c)) / (1 + math.exp(2 * v))                    # noqa: E731
    f_im = lambda v: -Cden * math.exp(al * (v + c)) * math.exp(v) / (1 + math.exp(2 * v))     # noqa: E731
    kq = dict(limit=800, epsabs=0, epsrel=1e-13)
    Iq = (quad(f_re, -300, 0, **kq)[0] + quad(f_re, 0, 100, **kq)[0]
          + 1j * (quad(f_im, -300, 0, **kq)[0] + quad(f_im, 0, 100, **kq)[0]))
    errm = max(errm, abs(Iq / (beta * Gam(1 + al) * (1j * ww) ** (-al)) - 1))
chk("SMChkAnMellin", errm, "quadrature of C tau^a/(1+i w tau) d ln tau vs beta Gamma(1+a)(iw)^-a", 1e-7)
chk("SMChkAnCreepId", abs(Cden * Gam(1 - al) / al / beta - 1), "C Gamma(1-a)/a = beta (creep identity)", 1e-12)
qM2 = float(a3.Qinv(np.array([wM2]))[0])
J1a = 1 / Ga + beta * Gam(1 + al) * math.cos(al * math.pi / 2) * wM2 ** (-al)
J2a = beta * Gam(1 + al) * math.sin(al * math.pi / 2) * wM2 ** (-al) + 1 / (wM2 * ap["eta"])
qband = Gam(1 + al) * math.sin(al * math.pi / 2) * (wM2 * tauMa) ** (-al)
num("SMAnQMtwo", qM2, "Maxwell-Andrade Q^-1 at M2 (GSM chain)", sig=3)
num("SMAnQMtwoInv", 1 / qM2, "Q at M2", latex=f"{1/qM2:.0f}")
num("SMAnQMtwoBand", qband, "band approximation Gamma(1+a) sin(a pi/2)(w tau_A)^-a with zeta = 1", sig=3)
num("SMAnMxRatio", qM2 / float(mx.Qinv(np.array([wM2]))[0]), "Andrade/Maxwell Q^-1 ratio at M2", sig=2)
chk("SMChkAnQparts", abs(qM2 / (J2a / J1a) - 1), "chain Q^-1(M2) vs J2/J1 of the closed form", 1e-6)
# zeta mapping
for bn, nm in ((0.1, "Lo"), (10.0, "Hi")):
    num(f"SMAnZeta{nm}", bn ** (-1 / al), f"zeta for beta G tau_M^a = {bn} (alpha = {al})")
z2 = rl.AndradeCreepModel.zeta_from_beta(beta, Ga, ap["eta"], al)
chk("SMChkAnZeta", abs(z2 - 1), "zeta_from_beta(from_tobie(beta_norm=1)) = 1", 1e-12)
Jr = vb.rudge_diffusion_Jstar(wA, Ga, tauMa, al, tauMa)
chk("SMChkAnRudge", rel(Jr, a3.compliance_analytical(wA)), "Rudge-form compliance (tau_A = tau_M) vs Tobie/Efroimsky form", 1e-12)
# pure Andrade relaxation = Mittag-Leffler
pure = rl.AndradeCreepModel(Ga, beta, al, **P.ANDRADE_GRID)
tml = np.logspace(0, 12, 13)
chk("SMChkAnML", rel(pure.relaxation_function(tml), rl.andrade_relaxation_function(tml, Ga, beta, al)),
    "pure Andrade G(t) of the chain vs G E_a(-c t^a) (Mittag-Leffler), t = 1..1e12 s", 1e-4)
# pseudo-Andrade at M2
pa = rl.pseudo_andrade_maxwell(a3, wM2)
num("SMPaEta", pa.eta, "pseudo-Andrade Maxwell viscosity at M2 [Pa s]")
num("SMPaEtaRatio", ap["eta"] / pa.eta, "eta/eta_eff", sig=2)
Mpp = lambda m, ww: float(np.imag(m.complex_modulus(np.array([ww])))[0])   # noqa: E731
chk("SMChkPaMatch", abs(Mpp(pa, wM2) / Mpp(a3, wM2) - 1), "pseudo-Andrade M'' = Andrade M'' at M2", 1e-9)
num("SMPaLowRatio", Mpp(pa, wM2 / 10) / Mpp(a3, wM2 / 10), "M''_pseudo/M''_Andrade at omega_M2/10", sig=2)
num("SMPaHighRatio", Mpp(pa, wM2 * 10) / Mpp(a3, wM2 * 10), "M''_pseudo/M''_Andrade at 10 omega_M2", sig=2)
tday = 86400.0
Jp_ = float(pa.creep_function(np.array([tday]))[0]) - 1 / Ga
Ja_ = float(a3.creep_function(np.array([tday]))[0]) - 1 / Ga
num("SMPaCreepRatio", Jp_ / Ja_, "anelastic creep J(1 d) - 1/G, pseudo/Andrade", sig=2)

# ================================================================== (B2) Sundberg-Cooper
section("B2 Sundberg-Cooper (T25 silicates)")
sp = P.SUNDBERG
sc = rl.SundbergCooperModel(sp["G"], sp["eta"], sp["G_SC"], sp["eta_SC"], sp["alpha"], beta, **P.ANDRADE_GRID)
num("SMScNdof", sc.n_dof, "internal variables", latex=f"{sc.n_dof:d}")
num("SMScTau", sc.tau_SC, "tau_SC = eta_SC/G_SC [s]")
chk("SMChkScJ", rel(sc.compliance(wA), sc.compliance_analytical(wA)), "chain J* vs T25 closed form", 1e-6)
chk("SMChkScCreep", rel(sc.creep_function(tA), sc.creep_analytical(tA)), "chain J(t) vs closed form", 1e-6)
chk("SMChkScCompose", float(np.max(np.abs(sc.compliance(wA) - a3.compliance(wA) - 1 / (sp["G_SC"] + 1j * wA * sp["eta_SC"]))
                                      / np.abs(a3.compliance(wA)))),
    "J_SC - J_Andrade = 1/(G_SC + i w eta_SC) (series = added compliances), relative to |J_Andrade|", 1e-6)
fsc = np.logspace(-9, -5, 400)
qsc = sc.Qinv(2 * np.pi * fsc); qa_ = a3.Qinv(2 * np.pi * fsc)
i = int(np.argmax(qsc / qa_))
num("SMScFpeak", fsc[i], "frequency of the largest Q^-1 excess of Sundberg-Cooper over Maxwell-Andrade [Hz]")
num("SMScExcess", qsc[i] / qa_[i], "Q^-1_SC/Q^-1_Andrade there", sig=2)
num("SMScQpeak", qsc[i], "Q^-1_SC there", sig=2)

# ================================================================== (B3) Extended Burgers (JF10)
section("B3 Extended Burgers (Jackson & Faul 2010), main-text reference state")
st = P.JF10_STATE
ol = gsmq.OlivineJF10(T=st["T"], P=st["P"], d=st["d"], fit=st["fit"], ntau=st["ntau"])
pj = vr.JF10[st["fit"]]
alj, DB = pj["alf"], pj["DeltaB"]
num("SMJfAlpha", alj, "JF10 band exponent (bg_only)", latex=f"{alj:.3f}")
num("SMJfDeltaB", DB, "JF10 band strength Delta_B (bg_only)", latex=f"{DB:.2f}")
num("SMJfNdof", ol.n_dof, "internal variables of OlivineJF10 at the reference state", latex=f"{ol.n_dof:d}")
fb = 0.01; wb = 2 * np.pi * fb
den = ol.tau_H ** alj - ol.tau_L ** alj
J1b = (1 / ol.G_U) * (1 + DB * (alj * math.pi / 2 / math.sin(math.pi * alj / 2) * wb ** (-alj) - ol.tau_L ** alj) / den)
J2b = (1 / ol.G_U) * DB * alj * math.pi / 2 / math.cos(math.pi * alj / 2) * wb ** (-alj) / den + 1 / (wb * ol.eta_ss)
qb_as = J2b / J1b; qb = float(ol.Qinv(np.array([wb]))[0])
num("SMJfF", fb, "frequency of the band-interior example [Hz]")
num("SMJfQ", qb, "OlivineJF10 Q^-1 at that frequency", sig=3)
num("SMJfQasym", qb_as, "band-interior closed form J2/J1", sig=3)
chk("SMChkJfAsym", abs(qb_as / qb - 1), "band-interior closed form vs OlivineJF10 at 0.01 Hz", 1e-2)
num("SMJfOmegaTauL", wb * ol.tau_L, "omega tau_L at the example frequency")
num("SMJfOmegaTauH", wb * ol.tau_H, "omega tau_H at the example frequency")
# VBRc transcription at the same quadrature (1 mm, 0.2 GPa, 1573 K as in tests)
fv = np.logspace(-4, 1, 60)
ol5 = gsmq.OlivineJF10(T=1573.0, P=0.2e9, d=1e-3, fit=st["fit"], ntau=500)
refv = vr.eburgers_vbrc(fv, 1573.0, P_Pa=0.2e9, d_um=1000.0, fit=st["fit"], ntau=500)
chk("SMChkJfVbrc", rel(ol5.Qinv(2 * np.pi * fv), refv["Qinv"]), "OlivineJF10 vs VBRc transcription (ntau = 500)", 1e-8)

# ================================================================== (B4) Cole (ice)
section("B4 Cole-Durell ice model (T25 eq. 14)")
cp = P.COLE
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cole = {k: rl.ColeModel(G=cp["G"], eta=cp["eta"], dD=cp["dD"], alpha_g=cp["alpha_g"], tau_d=cp["tau_d"], mode=k)
            for k in ("exact", "fk", "calibrated")}
ag = cp["alpha_g"]
pub, ex_pk = cole["exact"].loss_peak()
num("SMCoAlphaG", ag, "alpha_g", latex=f"{ag:.2f}")
num("SMCoTauD", cp["tau_d"], "tau_d [s]", latex=f"{cp['tau_d']:.0f}")
num("SMCoDD", cp["dD"], "delta D [1/Pa]")
num("SMCoEta", cp["eta"], "ice viscosity [Pa s]")
num("SMCoPeakPub", pub, "printed peak loss J2/dD at w tau_d = 1 (alpha_g/2)", latex=fixed(pub, 3))
num("SMCoPeakExact", ex_pk, "exact loss of the sech density at w tau_d = 1, in dD", latex=fixed(ex_pk, 3))
num("SMCoOver", 100 * (pub / ex_pk - 1), "printed peak loss overstates the exact one by [%]", latex=f"{100*(pub/ex_pk-1):.0f}")
ex_q = (ag / (2 * math.pi)) * 2 * quad(lambda u: 1 / (math.cosh(ag * u) * math.cosh(u)), 0, 200, limit=400)[0]
chk("SMChkCoPeakQuad", abs(ex_pk / ex_q - 1), "chain peak vs (a/2pi) int sech(a u) sech(u) du (quadrature)", 1e-6)
num("SMCoPeakFk", cole["fk"].loss_peak()[1], "FK-density chain peak loss / dD", latex=fixed(cole["fk"].loss_peak()[1], 3))
num("SMCoCalMis", 100 * cole["calibrated"].calib_misfit, "calibrated chain: max |Q^-1/Q^-1_printed - 1| over w tau_d 1e-6..1e6 [%]",
    latex=f"{100*cole['calibrated'].calib_misfit:.1f}")
num("SMCoNdof", cole["exact"].n_dof, "internal variables (exact chain)", latex=f"{cole['exact'].n_dof:d}")
# printed J1 is the narrow-kernel integral of X; printed J2 is the exact FK loss
e1, e2 = 0.0, 0.0
for sv in (-3.0, -0.7, 0.0, 1.3, 4.0):
    I = quad(lambda u: float(rl.cole_X(u, ag)), -200.0, -sv, limit=400)[0]
    e1 = max(e1, abs(I - (1 - 2 / math.pi * math.atan(math.exp(ag * sv)))))
    # Debye loss kernel w tau/(1 + w^2 tau^2) = 1/(2 cosh(u + s)) with u = ln(tau/tau_d), s = ln(w tau_d)
    L = quad(lambda u: float(rl.fuoss_kirkwood_density(u, ag)) * 0.5 / math.cosh(u + sv),
             -200.0, 200.0, limit=800, points=[-sv, 0.0])[0]
    e2 = max(e2, abs(L - ag / (2 * math.cosh(ag * sv))))
chk("SMChkCoNkStorage", e1, "int_{-inf}^{-s} X du = 1 - (2/pi) arctan(e^{a s}) (absolute, units of dD)", 1e-9)
chk("SMChkCoFkLoss", e2, "exact Debye loss of the FK density = (a/2) sech(a s) (absolute, units of dD)", 1e-8)
xk = np.logspace(-2, 2, 9); wk = xk / cp["tau_d"]
J2p = lambda ww: -np.imag(rl.cole_published_Jstar(ww, cp["G"], np.inf, cp["dD"], ag, cp["tau_d"]))  # noqa: E731
J1kk = rl.kk_storage_from_loss(J2p, wk, 1 / cp["G"])
J1p = np.real(rl.cole_published_Jstar(wk, cp["G"], np.inf, cp["dD"], ag, cp["tau_d"]))
kkp = float(np.max(np.abs(J1kk - J1p))) / cp["dD"]
num("SMCoKKpub", kkp, "printed pair: max |J1 - KK[J2]|/dD over w tau_d 1e-2..1e2")
m_ex = cole["exact"]
anel = lambda ww: m_ex.compliance(ww) - 1 / (1j * ww * m_ex.eta)                    # noqa: E731
J1kk2 = rl.kk_storage_from_loss(lambda ww: -np.imag(anel(ww)), wk, 1 / cp["G"])
chk("SMChkCoKKchain", float(np.max(np.abs(J1kk2 - np.real(anel(wk))))) / cp["dD"],
    "exact chain: |J1 - KK[J2]|/dD (absolute)", 1e-5)

# ================================================================== (B5) Yamauchi-Takei 2016 / 2024
section("B5 Yamauchi & Takei pre-melting (2016) + melt (2024)")
pp = P.PREMELT
C24 = vb.YT24_DIRECT_MELT
num("SMYtBetaB", C24["beta_B"], "YT24 beta_B", latex=f"{C24['beta_B']:.2f}")
num("SMYtBetaP", C24["Beta_p"], "YT24 beta_P", latex=f"{C24['Beta_p']:.2f}")
num("SMYtLambda", C24["Lambda_poro"], "YT24 Lambda_N", latex=f"{C24['Lambda_poro']:.0f}")
num("SMYtPref", pp["p_ref"], "normalised period of the worked example")
import inspect                                                          # noqa: E402
_d = {k: v.default for k, v in inspect.signature(vb.premelt_X).parameters.items()}
num("SMYtAB", _d["A_B"], "YT16 A_B (gsmq default = VBRc xfit_premelt)", latex=f"{_d['A_B']:.3f}")
num("SMYtAlphaB", _d["alpha_B"], "YT16 alpha_B", latex=f"{_d['alpha_B']:.2f}")
num("SMYtTauP", _d["tau_pp"], "YT16 peak centre tau'_P")
num("SMYtGu", pp["Gu"] / 1e9, "illustrative G_U of the YT and master-curve examples [GPa]", latex=f"{pp['Gu']/1e9:.0f}")
num("SMYtTauM", pp["tau_m"], "illustrative tau_M [s]")
wref = 1 / (pp["p_ref"] * pp["tau_m"])
num("SMYtTauMOneHz", 1 / (2 * math.pi * pp["p_ref"]), "tau_M for which p_ref is 1 Hz [s]")
YTG, YTC = [], []
for (Tn, phi), nm in zip(P.PREMELT_STATES, ("A", "B", "C")):
    kw = dict(beta_B=C24["beta_B"], Beta_p=C24["Beta_p"], Delta_poro=C24["Lambda_poro"] * phi) if phi > 0 else {}
    Ap, sp_ = vb.premelt_ApSigp(Tn, phi=phi, **({"Beta_p": C24["Beta_p"]} if phi > 0 else {}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if phi > 0:
            ex = vb.premelt_yt24_gsm(pp["Gu"], pp["tau_m"], Tn, phi, mode="exact")
            ca = vb.premelt_yt24_gsm(pp["Gu"], pp["tau_m"], Tn, phi)
        else:
            ex = vb.premelt_gsm(pp["Gu"], pp["tau_m"], Tn, mode="exact")
            ca = vb.premelt_gsm(pp["Gu"], pp["tau_m"], Tn)
    qpub = float(vb.Qinv_from_Jstar(vb.premelt_Jstar(np.array([wref]), pp["Gu"], pp["tau_m"], Tn, phi=phi, **kw))[0])
    num(f"SMYtTn{nm}", Tn, f"state {nm}: T/T_s", latex=f"{Tn:.2f}")
    num(f"SMYtPhi{nm}", 100 * phi, f"state {nm}: melt fraction [%]", latex=f"{100*phi:.0f}")
    num(f"SMYtAp{nm}", float(np.ravel(Ap)[0]), f"state {nm}: A_P", latex=f"{float(np.ravel(Ap)[0]):.3f}")
    num(f"SMYtSig{nm}", float(np.ravel(sp_)[0]), f"state {nm}: sigma_P", latex=f"{float(np.ravel(sp_)[0]):.2f}")
    num(f"SMYtQpub{nm}", qpub, f"state {nm}: Q^-1 printed (YT eq. 7) at p_ref", sig=3)
    num(f"SMYtQex{nm}", float(ex.Qinv(np.array([wref]))[0]), f"state {nm}: Q^-1 exact-density GSM", sig=3)
    num(f"SMYtQca{nm}", float(ca.Qinv(np.array([wref]))[0]), f"state {nm}: Q^-1 calibrated GSM", sig=3)
    YTG.append(100 * (float(ex.Qinv(np.array([wref]))[0]) / qpub - 1)); YTC.append(100 * abs(float(ca.Qinv(np.array([wref]))[0]) / qpub - 1))
    num(f"SMYtMis{nm}", 100 * ca.calib_misfit, f"state {nm}: calibrated max misfit in Q^-1 [%], p 1e-14..1e2",
        latex=f"{100*ca.calib_misfit:.1f}")
    num(f"SMYtAeta{nm}", float(vb.premelt_viscosity_factor(Tn, phi)[0]), f"state {nm}: A_eta(T', phi)", sig=2)
    # exact GSM vs independent quadrature of X with Debye kernels
    Xf = lambda u: float(vb.premelt_X(np.array([math.exp(u)]), Tn, phi, **({"beta_B": C24["beta_B"],
                                                                              "Beta_p": C24["Beta_p"]} if phi > 0 else {}))[0])
    pr = pp["p_ref"]
    re_ = quad(lambda u: Xf(u) / (1 + (math.exp(u) / pr) ** 2), math.log(1e-24), math.log(1e3), limit=800, points=[math.log(pr), math.log(6e-5)])[0]
    im_ = quad(lambda u: Xf(u) * (math.exp(u) / pr) / (1 + (math.exp(u) / pr) ** 2), math.log(1e-24), math.log(1e3), limit=800, points=[math.log(pr), math.log(6e-5)])[0]
    Ju = (1 + (C24["Lambda_poro"] * phi if phi > 0 else 0)) / pp["Gu"]
    Jq = Ju + (re_ - 1j * im_) / pp["Gu"] + 1 / (1j * wref * pp["tau_m"] * pp["Gu"])
    chk(f"SMChkYtQuad{nm}", abs(float(vb.Qinv_from_Jstar(np.array([Jq]))[0]) / float(ex.Qinv(np.array([wref]))[0]) - 1),
        f"state {nm}: exact GSM Q^-1 vs direct quadrature of X (trapezoid grid, 12 per decade)", 5e-3)
    assert np.all(ca.Delta_n > 0) and np.all(ex.Delta_n > 0)

num("SMYtExGapMin", min(YTG), "exact-density minus printed Q^-1 at p_ref, smallest over states [%]", latex=f"{min(YTG):.0f}")
num("SMYtExGapMax", max(YTG), "largest over states [%]", latex=f"{max(YTG):.0f}")
num("SMYtCalRef", max(YTC), "calibrated vs printed Q^-1 at p_ref, largest over states [%]", latex=f"{max(YTC):.1f}")

# ================================================================== (B6) McCarthy master curve
section("B6 McCarthy et al. (2011) master curve")
mp = P.MXW
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mxe, mxc = vb.mxw_gsm(mp["Gu"], mp["tau_m"], mode="exact"), vb.mxw_gsm(mp["Gu"], mp["tau_m"])
wref = 1 / (mp["p_ref"] * mp["tau_m"])
num("SMMcQpub", float(vb.Qinv_from_Jstar(vb.mxw_Jstar(np.array([wref]), mp["Gu"], mp["tau_m"]))[0]), "printed Q^-1 at p_ref", sig=3)
num("SMMcQex", float(mxe.Qinv(np.array([wref]))[0]), "exact-density GSM Q^-1 at p_ref", sig=3)
num("SMMcQca", float(mxc.Qinv(np.array([wref]))[0]), "calibrated GSM Q^-1 at p_ref", sig=3)
num("SMMcMis", 100 * mxc.calib_misfit, "calibrated max misfit [%]", latex=f"{100*mxc.calib_misfit:.1f}")
num("SMMcXref", float(vb.mxw_X(np.array([mp["p_ref"]]))[0]), "X(p_ref)", sig=3)
num("SMMcSlope", 0.39 - 0.28 / (1 + 2.6 * mp["p_ref"] ** 0.1), "local exponent 0.39 - 0.28/(1+2.6 p^0.1) at p_ref", latex=fixed(0.39 - 0.28 / (1 + 2.6 * mp["p_ref"] ** 0.1), 3))

# ================================================================== (C) Bulk Maxwell vs bulk SLS
section("C Bulk Maxwell vs bulk SLS, T25 eqs. 19-20")
bpar = P.BULK
bm = rl.bulk_maxwell(bpar["K"], bpar["zeta"])
bs = rl.bulk_sls(bpar["K"], bpar["K_R"], bpar["zeta"] / bpar["K"])
tauK = bpar["zeta"] / bpar["K"]
num("SMBkK", bpar["K"] / 1e9, "K_U [GPa]", latex=f"{bpar['K']/1e9:.0f}")
num("SMBkZeta", bpar["zeta"], "bulk viscosity zeta [Pa s]")
num("SMBkKR", bpar["K_R"] / 1e9, "K_R of the bulk SLS [GPa]", latex=f"{bpar['K_R']/1e9:.0f}")
num("SMBkTau", tauK, "tau = zeta/K [s]")
wbk = np.logspace(-10, 0, 300)
chk("SMChkBkEqNineteen", rel(bm.complex_modulus(wbk), bm.modulus_analytical(wbk)), "bulk Maxwell GSM vs T25 eq. 19", 1e-10)
num("SMBkKlow", float(bm.M_prime(np.array([1e-3 / tauK]))[0]) / 1e9, "bulk Maxwell Re K at omega tau = 1e-3 [GPa]", sig=2)
num("SMBkSlsKlow", float(bs.M_prime(np.array([1e-3 / tauK]))[0]) / 1e9, "bulk SLS Re K at omega tau = 1e-3 [GPa]", sig=3)
qk_pk = (bpar["K"] - bpar["K_R"]) / (2 * math.sqrt(bpar["K"] * bpar["K_R"]))
num("SMBkSlsQpeak", qk_pk, "bulk SLS Q_K^-1 peak", latex=fixed(qk_pk, 3))
num("SMBkSlsTauRet", tauK * bpar["K"] / bpar["K_R"], "bulk SLS retardation time [s]")
r_ = minimize_scalar(lambda lw: -float(bs.Qinv(np.array([math.exp(lw)]))[0]), bounds=(math.log(1e-8), math.log(1e-2)),
                     method="bounded", options=dict(xatol=1e-12))
chk("SMChkBkSlsPeak", abs(-r_.fun / qk_pk - 1), "numerical Q_K^-1 maximum of bulk_sls vs (K_U-K_R)/(2 sqrt(K_U K_R))", 1e-8)
shear = rl.AndradeCreepModel.from_tobie(P.BULK_SHEAR["G"], P.BULK_SHEAR["eta"], P.BULK_SHEAR["alpha"], tau_min=1e-6, tau_max=1e16)
rng = np.random.default_rng(7)
e20 = 0.0
for iso_bulk in (bm, bs):
    iso = rl.IsotropicGSM(shear, iso_bulk)
    for _ in range(5):
        E = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); E = 0.5 * (E + E.T) * 1e-8
        ww = 10 ** rng.uniform(-8, -3)
        e20 = max(e20, abs(iso.dissipation_rate(ww, E) / iso.dissipation_from_potentials(ww, E) - 1))
chk("SMChkBkEqTwenty", e20, "T25 eq. 20 vs time-averaged adot^T H adot of the two channels (10 random strain tensors)", 1e-8)

# ================================================================== (D1) power-law tangent
section("D1 Power-law (Glen) creep: tangent Maxwell")
pl = P.POWERLAW
tan = rl.powerlaw_tangent_maxwell(pl["G"], pl["A"], pl["n"], pl["sigma0"])
num("SMPlA", pl["A"], "Glen A [Pa^-n s^-1]")
num("SMPlN", pl["n"], "stress exponent", latex=f"{pl['n']:.0f}")
num("SMPlSigma", pl["sigma0"] / 1e3, "bias stress [kPa]", latex=f"{pl['sigma0']/1e3:.0f}")
num("SMPlEdot", tan.edot0, "bias strain rate [1/s]")
num("SMPlEtaSec", tan.eta_sec, "secant viscosity [Pa s]")
num("SMPlEtaTan", tan.eta_tan, "tangent viscosity [Pa s]")
num("SMPlTauTan", tan.eta_tan / pl["G"], "tangent Maxwell time [s]", sig=2)
num("SMPlTauSec", tan.eta_sec / pl["G"], "secant Maxwell time [s]", sig=2)
ad0 = tan.edot0; h = 1e-4 * ad0
_, d1p, _ = rl.powerlaw_dissipation_potential(ad0 + h, pl["A"], pl["n"])
_, d1m, _ = rl.powerlaw_dissipation_potential(ad0 - h, pl["A"], pl["n"])
_, _, d2 = rl.powerlaw_dissipation_potential(ad0, pl["A"], pl["n"])
Dp, _, _ = rl.powerlaw_dissipation_potential(ad0 + h, pl["A"], pl["n"]); Dm, _, _ = rl.powerlaw_dissipation_potential(ad0 - h, pl["A"], pl["n"])
D0, d10, _ = rl.powerlaw_dissipation_potential(ad0, pl["A"], pl["n"])
chk("SMChkPlGrad", abs(float((Dp - Dm) / (2 * h)) / pl["sigma0"] - 1), "dD/dadot at edot0 (finite difference) = sigma0", 1e-7)
chk("SMChkPlHess", abs(float((d1p - d1m) / (2 * h)) / tan.eta_tan - 1), "d2D/dadot2 at edot0 (finite difference of the gradient) = eta_tan", 1e-7)


def nonlinear_modulus(wv, d=1e-9):
    """Integrated small-amplitude modulus of the nonlinear power-law body (gsmq.rheology_library)."""
    return rl.powerlaw_integrated_modulus(wv, pl["G"], pl["A"], pl["n"], pl["sigma0"], tan.eta_tan / pl["G"], d)


taut = tan.eta_tan / pl["G"]
wt_ = np.array([0.1, 1.0, 10.0]) / taut
Mnl = np.array([nonlinear_modulus(v) for v in wt_])
sec = gsmq.MaxwellModel(pl["G"], tan.eta_sec)
chk("SMChkPlNonlin", rel(Mnl, tan.complex_modulus(wt_)), "integrated nonlinear small-amplitude modulus vs tangent Maxwell (w tau_tan = 0.1, 1, 10)", 1e-4)
num("SMPlSecDev", rel(Mnl, sec.complex_modulus(wt_)), "same vs the secant Maxwell body (max relative)", sig=2)
num("SMPlQtanOne", float(tan.Qinv(np.array([1 / taut]))[0]), "tangent Q^-1 at w tau_tan = 1", latex="1")
num("SMPlQsecOne", float(sec.Qinv(np.array([1 / taut]))[0]), "secant Q^-1 at w tau_tan = 1", latex=fixed(float(sec.Qinv(np.array([1 / taut]))[0]), 2))
ed = P.COMPOSITE["eta_diff"]
cm = rl.composite_tangent_maxwell(pl["G"], ed, pl["A"], pl["n"], pl["sigma0"])
edf = lambda sg: sg / ed + pl["A"] * sg ** pl["n"]                                    # noqa: E731
hs = 1e-4 * pl["sigma0"]
chk("SMChkPlComposite", abs((edf(pl["sigma0"] + hs) - edf(pl["sigma0"] - hs)) / (2 * hs) * cm.eta_tan - 1),
    "composite: 1/eta_tan = d edot/d sigma (finite difference)", 1e-7)
num("SMPlEtaDiff", ed, "composite example: diffusion viscosity [Pa s]")
num("SMPlCompEtaTan", cm.eta_tan, "composite tangent viscosity [Pa s]")

# ================================================================== (D2) dislocation back stress
section("D2 Dislocation back stress (Breithaupt 2023; Hein 2025): exact tangent")
dp = P.DISL
dc = gsmq.DislocationCreep(T=dp["T"], d=dp["d"], large_grain=True)
num("SMDiSigRef", dc.sig_ref / 1e6, "sigma_ref = sigma_P R T/Q [MPa]", latex=f"{dc.sig_ref/1e6:.0f}")
num("SMDiEU", dc.E_U / 1e9, "E_U [GPa]", latex=f"{dc.E_U/1e9:.0f}")
num("SMDiM", dc.M / 1e9, "hardening modulus M [GPa]", latex=f"{dc.M/1e9:.0f}")
for bias, nm in zip(dp["biases"], ("Lo", "Hi")):
    tg = dc.tangent_gsm(bias)
    pt = dc.tangent_fd_partials(bias); sr = pt["sig_rho_ss"]      # independent finite-difference partials
    s_ = bias - sr
    f0 = dc.Aprime * sr ** 2 * math.sinh(s_ / dc.sig_ref)
    fs = dc.Aprime * sr ** 2 * math.cosh(s_ / dc.sig_ref) / dc.sig_ref
    fr = 2 * f0 / sr - fs
    gs = dc.M * fs
    lam = dc.M * (fs + 3 * f0 / sr)
    dJ = fs * (fs - 2 * f0 / sr) / (dc.M * (fs + 3 * f0 / sr) ** 2)
    eta_ = sr * (fs + 3 * f0 / sr) / (5 * f0 * fs)
    num(f"SMDiBias{nm}", bias / 1e6, f"bias {nm} [MPa]", latex=f"{bias/1e6:.0f}")
    num(f"SMDiSr{nm}", sr / 1e6, f"steady Taylor stress at bias {nm} [MPa]", sig=4)
    num(f"SMDiS{nm}", s_ / 1e3, f"effective stress sigma - sigma_rho at bias {nm} [kPa]", sig=2)
    num(f"SMDiEdot{nm}", f0, f"steady creep rate at bias {nm} [1/s]")
    num(f"SMDiTau{nm}", 1 / lam, f"tangent tau = 1/lambda_d at bias {nm} [s]", sig=3)
    num(f"SMDiDJ{nm}", dJ * dc.E_U, f"tangent dJ E_U at bias {nm}", sig=3)
    num(f"SMDiEta{nm}", eta_, f"tangent dashpot eta at bias {nm} [Pa s]")
    num(f"SMDiRatio{nm}", (f0 / sr) / fs, f"recovery/glide ratio (f/sigma_rho)/f_sigma at bias {nm}")
    chk(f"SMChkDiParts{nm}", max(abs(fs / pt["a"] - 1), abs(fr / pt["b"] - 1), abs(gs / pt["c"] - 1), abs(lam / pt["lam"] - 1)),
        f"closed-form partials (f_sigma, f_rho, g_sigma, lambda_d) vs finite differences of the model rates at bias {nm} (step below the effective stress)", 1e-6)
    chk(f"SMChkDiBurgers{nm}", max(abs(dJ / tg.dJ_ret[0] - 1), abs(1 / lam / tg.tau_ret[0] - 1), abs(eta_ / tg.eta_ss - 1)),
        f"closed-form (dJ, tau, eta) vs DislocationCreep.tangent_gsm (40-digit, automatic) at bias {nm}", 1e-7)
    # eta = inverse slope of steady creep along steady states
    hb = 1e-4 * bias
    ess = lambda b_: dc.Rpipe * dc.steady_state_sig_rho(b_) ** 5                  # noqa: E731
    chk(f"SMChkDiSteady{nm}", abs((ess(bias + hb) - ess(bias - hb)) / (2 * hb) * eta_ - 1),
        f"1/eta = d(edot_ss)/d(sigma) along steady states at bias {nm} (finite difference)", 1e-3)
    if nm == "Hi":
        # nonlinear forced oscillation vs tangent at three frequencies
        errs = []
        for fq in (1e-4, 1e-3, 1e-2):
            r = dc.forced_oscillation_full(fq, P.DISL_AMP, bias, ncyc=30, ppc=300)
            J = tg.compliance(np.array([2 * np.pi * fq]))[0]
            errs.append(abs(r["Qinv"] / (-J.imag / J.real) - 1))
        chk("SMChkDiNonlin", max(errs), "nonlinear small-amplitude Q^-1 (0.25 MPa) vs exact tangent at 1e-4, 1e-3, 1e-2 Hz, 20 MPa bias", 1e-3)
num("SMDiHeinDJ", dc.E_U / dc.M, "Hein SLS strength dJ E_U = E_U/M (large grain, sigma_d = 0)", sig=3)
# Breithaupt stress-dip threshold: reverse creep starts when sigma_new < sigma_rho0
m0, sig0, sr0 = breithaupt_stress_dip_model()
thr = 1 - sr0 / sig0
num("SMDiDipSig", sig0 / 1e6, "stress before reduction [MPa]", latex=f"{sig0/1e6:.0f}")
num("SMDiDipSr", sr0 / 1e6, "Taylor stress before reduction [MPa]", latex=f"{sr0/1e6:.0f}")
for _k, _r in zip("ABCD", P.DISL_REDUCTIONS_PCT):
    num(f"SMDiRed{_k}", _r, f"SI Fig. S2(b) stress reduction {_k} [%]", latex=f"{_r:g}")
num("SMDiDipThr", 100 * thr, "reduction beyond which the initial plastic rate reverses [%]", latex=f"{100*thr:.0f}")
for red in (100 * thr - 1, 100 * thr + 1):
    rate = m0.eps_dot(sig0 * (1 - red / 100), sr0)
    assert (rate > 0) == (red < 100 * thr), "threshold sign"
LOG.append(f"         initial plastic rate sign flips at {100*thr:.2f}% reduction (checked at +/- 1%)")
tdip = np.linspace(0, 1000, 20001)
_, ep40 = m0.transient(tdip, lambda tt: sig0 * 0.60, sr0)
_, ep69 = m0.transient(tdip, lambda tt: sig0 * 0.31, sr0)
num("SMDiDipFortyMin", -ep40.min() * 1e6, "40% reduction: largest reverse plastic strain [microstrain]", sig=2)
num("SMDiDipFortyT", tdip[np.argmin(ep40)], "40% reduction: time of the reverse-strain minimum [s]", latex=f"{tdip[np.argmin(ep40)]:.0f}")
num("SMDiDipFortyEnd", ep40[-1] * 1e3, "40% reduction: plastic strain at 1000 s [x1e-3]", sig=2)
num("SMDiDipSixtyNineEnd", ep69[-1] * 1e3, "69% reduction: plastic strain at 1000 s [x1e-3]", sig=2)

# ================================================================== (D3) SCAM
section("D3 SCAM brittle damage (Petit et al. 2024), Westerly granite")
sm = gsmq.SCAMModel()
for pc, nm in zip(P.SCAM["pc"], ("A", "B", "C")):
    e, dsig, Dm_ = sm.constant_strain_rate(rate=P.SCAM["rate"], pc=pc)
    ip = int(np.argmax(dsig))
    num(f"SMScamPc{nm}", pc / 1e6, f"confining pressure {nm} [MPa]", latex=f"{pc/1e6:.0f}")
    num(f"SMScamPeak{nm}", dsig[ip], f"peak differential stress at p_c {nm} [MPa]", latex=f"{dsig[ip]:.0f}")
    num(f"SMScamEpk{nm}", e[ip], f"axial strain at peak {nm} [%]", latex=f"{e[ip]:.2f}")
    num(f"SMScamDpk{nm}", Dm_[ip], f"damage at peak {nm}", latex=f"{Dm_[ip]:.3f}")
num("SMScamGzero", sm.G0 / 1e9, "G0 [GPa]", latex=f"{sm.G0/1e9:.1f}")
num("SMScamDzero", sm.D0, "D0", latex=f"{sm.D0:.4f}")
num("SMScamN", sm.n, "Charles-law exponent n", latex=f"{sm.n:.2f}")
num("SMScamGamma", sm.gamma, "f(1) = gamma", latex=f"{sm.gamma:.3f}")
tfs = []
for fr, nm in zip(P.SCAM["holds"], ("A", "B", "C")):
    r = sm.brittle_creep(hold_fraction=fr, pc=150e6)
    tfs.append(r["t_failure"])
    num(f"SMScamHold{nm}", 100 * fr, f"hold fraction {nm} [%]", latex=f"{100*fr:.0f}")
    num(f"SMScamTf{nm}", r["t_failure"], f"time to failure at hold {nm} [s]")
    if nm == "B":
        # the Maxwell form integrates the damaged-elastic relation exactly: e(t) - e(0) = s (1/f(D) - 1/f(D0))/(2 G0)
        s_h = r["hold_MPa"] * 1e6 / 1.5
        pred = s_h / (2 * sm.G0) * (1 / sm.f(r["D"]) - 1 / sm.f(r["D"][0]))
        chk("SMChkScamMaxwell", float(np.max(np.abs(r["strain"] - pred)) / np.max(np.abs(pred))),
            "creep strain from the Maxwell form (eta_D) vs s/(2 G0 f(D)) (relative to the final strain)", 1e-6)
assert tfs[0] > tfs[1] > tfs[2]
e, dsig, Dm_, minD = gsmq.run_scam_bipotential(rate=P.SCAM["rate"], pc=150e6)
num("SMScamMinD", minD, "minimum damage dissipation Y Ddot along the 150 MPa path [W/m^3]")
viol = 0; ntest = 0
for Dv in (0.14, 0.2, 0.4, 0.7):
    ds = np.linspace(0, 1500e6, 301)
    rates = np.array([sm.D_dot(x_, 150e6, Dv) for x_ in ds])
    viol += int(np.sum(np.diff(rates) < -1e-30)); ntest += len(ds) - 1
num("SMScamMonoTested", ntest, "increments tested for monotonicity of Ddot in the driving stress", latex=f"{ntest:d}")
chk("SMChkScamMono", viol, "decreasing increments of Ddot(dsig) at fixed (p_c, D) (count)", 0)

# ================================================================== (D4) bipotentials
section("D4 Bipotentials: Armstrong-Frederick and Drucker-Prager")
afp = P.AF
num("SMAfE", afp["E"] / 1e3, "E [GPa]", latex=f"{afp['E']/1e3:.0f}")
num("SMAfA", afp["a"] / 1e3, "a [GPa]", latex=f"{afp['a']/1e3:.0f}")
num("SMAfGamma", afp["gamma"], "gamma", latex=f"{afp['gamma']:.0f}")
num("SMAfSy", afp["sigma_y"], "sigma_y [MPa]", latex=f"{afp['sigma_y']:.0f}")
num("SMAfXsat", afp["a"] / afp["gamma"], "saturation back stress a/gamma [MPa]", latex=f"{afp['a']/afp['gamma']:.0f}")
errs = []
for nsteps in (400, 800, 1600):
    af = ArmstrongFrederick(E=afp["E"], a=afp["a"], gamma=afp["gamma"], sigma_y=afp["sigma_y"])
    eps = np.linspace(0, afp["eps_max"], nsteps + 1)[1:]
    sig, X = af.simulate(eps)
    ep = eps - sig / afp["E"]
    Xc = afp["a"] / afp["gamma"] * (1 - np.exp(-afp["gamma"] * np.maximum(ep, 0)))
    errs.append(float(np.max(np.abs(X - Xc))) / (afp["a"] / afp["gamma"]))
num("SMAfErrCoarse", errs[0], "backward-Euler X vs closed form (a/g)(1 - exp(-g eps_p)), 400 steps, rel. to a/g")
num("SMAfOrder", math.log2(errs[1] / errs[2]), "observed order of convergence (800 -> 1600 steps)", latex=fixed(math.log2(errs[1] / errs[2]), 2))
chk("SMChkAfClosed", errs[2], "AF return map, monotonic loading, 1600 steps: max |X - X_exact|/(a/gamma)", 1e-2)
af = ArmstrongFrederick(E=afp["E"], a=afp["a"], gamma=afp["gamma"], sigma_y=afp["sigma_y"])
em = afp["eps_max"]
cyc = np.concatenate([np.linspace(0, em, 801)[1:], np.linspace(em, -em, 1601)[1:], np.linspace(-em, em, 1601)[1:],
                      np.linspace(em, -em, 1601)[1:], np.linspace(-em, em, 1601)[1:]])
D_hist = []; S = []
for e_ in cyc:
    S.append(af.step_strain(e_)[0]); D_hist.append(af.Dcum)
S = np.array(S); D_hist = np.array(D_hist)
last = slice(len(cyc) - 3200, len(cyc))
area = -float(np.sum(0.5 * (S[last][1:] + S[last][:-1]) * np.diff(cyc[last])))   # oint sigma d eps (clockwise)
area = abs(area)
dcyc = D_hist[-1] - D_hist[len(cyc) - 3201]
num("SMAfLoop", area, "last-cycle loop area [MPa] (energy per volume per cycle, MJ/m^3)", sig=4)
num("SMAfDcyc", dcyc, "last-cycle cumulative dissipation [MPa]", sig=4)
chk("SMChkAfCycle", abs(area / dcyc - 1), "stabilised cycle: loop area vs sum of dissipation increments", 5e-3)
num("SMAfMinInc", af.min_D_inc, "minimum dissipation increment (>0)")
dpp = P.DP
kk, af_, ag_ = dpp["k"], dpp["a_f"], dpp["a_g"]
num("SMDpK", kk, "cohesion k", latex=f"{kk:.0f}")
num("SMDpAf", af_, "friction a_f", latex=f"{af_:.1f}")
num("SMDpAg", ag_, "dilatancy a_g", latex=f"{ag_:.1f}")
pdp = -10.0
tau_y = kk - af_ * pdp
sdev = np.diag([1.0, -1.0, 0.0]); sdev = sdev * tau_y / math.sqrt(0.5 * np.tensordot(sdev, sdev))
sig_dp = sdev + pdp * np.eye(3)
e_dev = 1e-3 * sdev / np.linalg.norm(sdev)
eeq = math.sqrt(2 * np.tensordot(e_dev, e_dev))
flux_ok = e_dev + ag_ * eeq / 3 * np.eye(3)
flux_as = e_dev + af_ * eeq / 3 * np.eye(3)
b_ok = dp_bipotential(flux_ok, sig_dp, kk, af_, ag_); w_ok = float(np.tensordot(sig_dp, flux_ok))
b_as = dp_bipotential(flux_as, sig_dp, kk, af_, ag_); w_as = float(np.tensordot(sig_dp, flux_as))
num("SMDpP", pdp, "worked state: mean stress p (tension positive)", latex=f"{pdp:.0f}")
num("SMDpTau", tau_y, "worked state: tau = k - a_f p on the yield surface", latex=f"{tau_y:.0f}")
num("SMDpEeq", eeq, "worked state: eps_eq of the plastic rate")
num("SMDpWd", w_ok / eeq, "dissipation per unit eps_eq on the flow rule = k - (a_f - a_g) p", latex=f"{w_ok/eeq:.0f}")
chk("SMChkDpExtremal", abs(b_ok - w_ok) / abs(w_ok), "b = sigma:eps_p on the non-associated flow rule (worked state)", 1e-12)
chk("SMChkDpWd", abs(w_ok / eeq / (kk - (af_ - ag_) * pdp) - 1), "sigma:eps_p/eps_eq = k - (a_f - a_g) p", 1e-12)
num("SMDpGapAssoc", (b_as - w_as) / eeq, "Fenchel-Young gap per eps_eq with the associated dilatancy a_f (> 0)", sig=3)
chk("SMChkDpGapAssoc", abs((b_as - w_as) / eeq / ((kk / af_ - pdp) * (af_ - ag_)) - 1),
    "gap with dilatancy a_f equals (k/a_f - p)(a_f - a_g) eps_eq", 1e-12)

# ================================================================== settings quoted in the figure captions
section("Figure settings")
num("SMDiAmp", P.DISL_AMP / 1e6, "stress amplitude of the nonlinear small-amplitude runs [MPa]", latex=f"{P.DISL_AMP/1e6:.2f}")
num("SMScamRate", P.SCAM["rate"], "SCAM constant strain rate [1/s]")
num("SMAfEpsMax", 100 * P.AF["eps_max"], "AF strain amplitude [%]", latex=f"{100*P.AF['eps_max']:.0f}")
num("SMBkShG", P.BULK_SHEAR["G"] / 1e9, "shear channel of the eq. 20 check: G [GPa]", latex=f"{P.BULK_SHEAR['G']/1e9:.0f}")
num("SMBkShEta", P.BULK_SHEAR["eta"], "shear channel: eta [Pa s]")
num("SMDpNrand", P.DP["n_rand"], "Fig. S2i random pairs", latex=f"{P.DP['n_rand']:d}")
num("SMDpNgraph", P.DP["n_graph"], "Fig. S2i on-graph pairs", latex=f"{P.DP['n_graph']:d}")
num("SMJfTlo", P.JF10_FIG_T[0], "Fig. S1h lowest T [K]", latex=f"{P.JF10_FIG_T[0]:.0f}")
num("SMJfThi", P.JF10_FIG_T[-1], "Fig. S1h highest T [K]", latex=f"{P.JF10_FIG_T[-1]:.0f}")

# ================================================================== write
lines = ["% Generated by repro/paper1/si_models_checks.py -- do not edit. Worked-example numbers and residuals",
         "% of the SI model library (Section S5). RESIDUAL = max |formula/gsmq - 1| unless noted."]
for k, v in NUMS.items():
    lines.append(f"\\newcommand{{\\n{k}}}{{\\ensuremath{{{v['latex']}}}}}  % {v['note']}")
(P.BUILD / "p1_si_models_numbers.tex").write_text("\n".join(lines) + "\n")
(P.BUILD / "p1_si_models_checks.json").write_text(json.dumps(NUMS, indent=1))
nfail = sum(1 for l in LOG if l.startswith("!!"))
LOG.insert(0, f"repro/paper1/si_models_checks.py  --  {len(NUMS)} macros, "
              f"{sum(1 for l in LOG if l.startswith('[check]'))} checks, {nfail} failures, {time.time()-T0:.0f} s")
(P.BUILD / "p1_si_models_log.txt").write_text("\n".join(LOG) + "\n")
print("\n".join(LOG))
if nfail:
    sys.exit(1)
