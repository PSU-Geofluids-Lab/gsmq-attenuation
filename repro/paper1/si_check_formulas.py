"""
Paper 1 SI -- numerical checks of the closed-form results written in the SI (model library,
Clausius-Duhem energy balance, bipotential and Armstrong-Frederick return map) against gsmq.

Each check compares a formula typed in paper1/si/*.tex with an independent gsmq computation and
records the worst relative (or absolute) error. Nothing here changes gsmq.

Outputs: build/p1_si_checks.json and build/p1_si_checks.tex (macros \\nChk... with the errors)
Run (from the repository root):  python repro/paper1/si_check_formulas.py
"""
from __future__ import annotations
import json, math, pathlib, sys
import numpy as np
from scipy.optimize import minimize_scalar

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import gsmq  # noqa: E402
from gsmq.core import GSMModel  # noqa: E402
from gsmq.bipotential import dp_bipotential, check_bipotential, ArmstrongFrederick  # noqa: E402

rng = np.random.default_rng(2026)
w = np.logspace(-6, 4, 401)          # angular frequency grid [rad/s] for the parameter sets below
R = {}


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


# ---------------------------------------------------------------- S-B.1 general recipe (Wiechert)
tau = 10 ** rng.uniform(-3, 3, 12); Dl = rng.uniform(0.1, 1.0, 12); Cu = Dl.sum() * 1.3
m = GSMModel.from_spectrum(tau, Dl, C_u=Cu)
x = w[None, :] * tau[:, None]
Mp = Cu - np.sum(Dl[:, None] / (1 + x ** 2), axis=0)
Mpp = np.sum(Dl[:, None] * x / (1 + x ** 2), axis=0)
R["wiechert_Q"] = rel(m.Qinv(w), Mpp / Mp)

# ---------------------------------------------------------------- S-B.2 Maxwell
errs, errs_parts, peak = [], [], []
for k, eta in ((70e9, 1e19), (1.0, 1.0), (30e9, 3e10)):
    mx = gsmq.MaxwellModel(k, eta); t_ = eta / k
    M = mx.complex_modulus(w)
    xx = w * t_
    errs_parts.append(max(rel(M.real, k * xx ** 2 / (1 + xx ** 2)), rel(M.imag, k * xx / (1 + xx ** 2))))
    errs.append(rel(mx.Qinv(w), 1 / xx))
    r_ = minimize_scalar(lambda lx: -float(mx.M_double_prime(np.array([np.exp(lx) / t_]))[0]),
                         bounds=(-5, 5), method="bounded", options=dict(xatol=1e-10))
    peak.append(abs(math.exp(r_.x) - 1.0))
    assert abs(mx.C_relax) == 0.0 and abs(mx.tau_n[0] - t_) / t_ < 1e-12
R["maxwell_Q"] = max(errs); R["maxwell_parts"] = max(errs_parts); R["maxwell_Mpp_peak_wtau"] = max(peak)

# ---------------------------------------------------------------- S-B.3 SLS: moduli, peak location/height
e_loc, e_hgt, e_ret, e_geo = [], [], [], []
for k1, k2, eta in ((80e9, 240e9, 1e11), (80e9, 20e9, 5e10), (1.0, 0.05, 1.0), (1.0, 50.0, 1.0)):
    s = gsmq.StandardLinearSolid(k1, k2, eta)
    t_ = eta / (k1 + k2); Cr = k1 * k2 / (k1 + k2); D_ = k1 ** 2 / (k1 + k2)
    assert rel(s.tau_n[0], t_) < 1e-12 and rel(s.C_relax, Cr) < 1e-12 and rel(s.Delta_n[0], D_) < 1e-12
    res = minimize_scalar(lambda lx: -float(s.Qinv(np.array([np.exp(lx) / t_]))[0]),
                          bounds=(-12, 12), method="bounded", options=dict(xatol=1e-12))
    wt_num = math.exp(res.x); q_num = -res.fun
    e_loc.append(abs(wt_num - math.sqrt(Cr / k1)) / math.sqrt(Cr / k1))
    e_hgt.append(abs(q_num - D_ / (2 * math.sqrt(Cr * k1))) / q_num)
    tr, dJ, _ = s.retardation_spectrum()
    e_ret.append(rel(tr[0], t_ * k1 / Cr))
    e_geo.append(abs(wt_num / t_ - 1 / math.sqrt(t_ * tr[0])) * t_ / wt_num)
R["sls_peak_location"] = max(e_loc); R["sls_peak_height"] = max(e_hgt)
R["sls_tau_ret"] = max(e_ret); R["sls_peak_geometric_mean"] = max(e_geo)

# ---------------------------------------------------------------- S-B.4 Kelvin-Voigt as the k1 -> inf SLS
k2, eta = 50e9, 1e10
kv = []
for fac in (1e4, 1e6, 1e8):
    s = gsmq.StandardLinearSolid(fac * k2, k2, eta)
    ww = np.logspace(-3, 1, 50)                           # omega*eta/k2 = 2e-4 .. 0.2
    kv.append(rel(s.complex_modulus(ww), k2 + 1j * ww * eta))
R["kelvin_voigt_limit"] = kv                               # decreases ~ 1/fac

# ---------------------------------------------------------------- S-B.5 Burgers (v2, diagonal H)
eJ, eL, eQ, eR = [], [], [], []
for kM, kK, eM, eK in ((70e9, 30e9, 1e19, 1e17), (1.0, 2.0, 5.0, 0.3), (60e9, 60e9, 1e18, 1e18)):
    b = gsmq.BurgersModel(kM, kK, eM, eK)
    J = 1 / b.complex_modulus(w)
    J1 = 1 / kM + kK / (kK ** 2 + w ** 2 * eK ** 2)
    J2 = 1 / (w * eM) + w * eK / (kK ** 2 + w ** 2 * eK ** 2)
    eJ.append(max(rel(J.real, J1), rel(-J.imag, J2)))
    eQ.append(rel(b.Qinv(w), J2 / J1))
    a2, a1, a0 = eM * eK, -(eM * (kM + kK) + eK * kM), kM * kK
    lam = np.sort(np.roots([a2, a1, a0]).real)
    eL.append(rel(np.sort(b.eigenvalues), lam))
    tr, dJ, eta_ss = b.retardation_spectrum()
    eR.append(max(rel(tr[0], eK / kK), rel(dJ[0], 1 / kK), rel(eta_ss, eM)))
R["burgers_compliance"] = max(eJ); R["burgers_Q"] = max(eQ)
R["burgers_eigenvalues"] = max(eL); R["burgers_retardation"] = max(eR)

# v1 Burgers (H = eta I in the (alpha1, alpha2) coordinates): its equivalent physical Burgers
v1 = []
for k1, k2, eta in ((1.0, 1.0, 1.0), (1.0, 0.1, 1.0), (1.0, 10.0, 1.0), (70e9, 20e9, 1e18)):
    K = np.array([[k1 + k2, -k2], [-k2, k2]]); H = eta * np.eye(2); B = np.array([-k1, 0.0])
    mv1 = GSMModel(K, H, B, C_u=k1)
    tr, dJ, eta_ss = mv1.retardation_spectrum()
    v1.append(dict(k1=k1, k2=k2, eta=eta, eta_M_over_eta=eta_ss / eta, k_K_over_k2=(1 / dJ[0]) / k2,
                   eta_K_over_eta=(tr[0] / dJ[0]) / eta))
R["burgers_v1_equivalent"] = v1

# ---------------------------------------------------------------- S-B.6 canonical diagonal (Andrade) GEP
N = 20
tau = np.logspace(-2, 3, N); Dl = tau ** 0.26; Dl *= 15e9 / Dl.sum()
dense = GSMModel(np.eye(N), np.diag(tau), np.sqrt(Dl), C_u=80e9)   # full eigh route
R["canonical_diag_gep"] = max(rel(np.sort(dense.tau_n), tau), rel(dense.Delta_n[np.argsort(dense.tau_n)], Dl))

# ---------------------------------------------------------------- S-A energy balance W = dPsi + int D dt
Nn = 4
A_ = rng.standard_normal((Nn, Nn)); Kr = A_ @ A_.T + Nn * np.eye(Nn)
A_ = rng.standard_normal((Nn, Nn)); Hr = A_ @ A_.T + Nn * np.eye(Nn)
Br = rng.standard_normal(Nn); Cur = float(Br @ np.linalg.solve(Kr, Br)) * 1.5
mr = GSMModel(Kr, Hr, Br, C_u=Cur)
tt = np.linspace(0, 20, 40001)
eps_t = lambda t: 0.01 * np.sin(1.3 * t) + 0.004 * t / 20  # noqa: E731
sig, al = mr.time_domain_response(tt, eps_t)
eps = eps_t(tt)
adot = np.linalg.solve(Hr, (-Kr @ al.T - np.outer(Br, eps))).T
Psi = 0.5 * Cur * eps ** 2 + eps * (al @ Br) + 0.5 * np.einsum("ti,ij,tj->t", al, Kr, al)
epsdot = np.gradient(eps, tt)
W = np.trapezoid(sig * epsdot, tt)
Dis = np.trapezoid(np.einsum("ti,ij,tj->t", adot, Hr, adot), tt)
A_force = -(Kr @ al.T + np.outer(Br, eps)).T                # A = -dPsi/dalpha
R["energy_balance"] = abs(W - (Psi[-1] - Psi[0]) - Dis) / abs(W)
R["dissipation_equals_A_dot_alphadot"] = rel(np.einsum("ti,ti->t", A_force, adot)[1:],
                                             np.einsum("ti,ij,tj->t", adot, Hr, adot)[1:])

# ---------------------------------------------------------------- S-C Drucker-Prager bipotential
K_, AF, AG = 10.0, 0.5, 0.2


def _dev(g):
    A = g.normal(size=(3, 3)); A = 0.5 * (A + A.T); return A - np.trace(A) / 3 * np.eye(3)


def _eeq(e):
    return np.sqrt(2 * np.tensordot(e, e))


def force(g):
    p = g.uniform(-30, K_ / AF); s0 = _dev(g); t0 = np.sqrt(0.5 * np.tensordot(s0, s0))
    tau_ = (K_ - AF * p) * (1.0 if g.random() < 0.3 else g.uniform(0, 1))
    return s0 * tau_ / t0 + p * np.eye(3)


def flux(g):
    e = _dev(g) * g.uniform(0.1, 3)
    extra = 0.0 if g.random() < 0.3 else g.exponential(1.0)
    return e + (AG * _eeq(e) + extra) / 3 * np.eye(3)


def graph(g):
    p = g.uniform(-20, K_ / AF - 1); s0 = _dev(g); t0 = np.sqrt(0.5 * np.tensordot(s0, s0))
    sig_ = s0 * (K_ - AF * p) / t0 + p * np.eye(3)
    e = g.uniform(0.1, 2.0) * s0 / t0 / 2.0
    return e + AG * _eeq(e) / 3 * np.eye(3), sig_


bfun = lambda x, s: dp_bipotential(x, s, K_, AF, AG)  # noqa: E731
R["dp_check_bipotential"] = check_bipotential(bfun, flux, force, graph_sampler=graph)
# the SI lower bound  b - sig:ep >= (k - af p - tau) eps_eq  (>= 0 on K), on random admissible pairs
lb_fail, n_lb = 0, 0
g = np.random.default_rng(7)
for _ in range(4000):
    s_, x_ = force(g), flux(g)
    bv = bfun(x_, s_)
    if not np.isfinite(bv):
        continue
    n_lb += 1
    p = np.trace(s_) / 3; tau_ = np.sqrt(0.5 * np.tensordot(s_ - p * np.eye(3), s_ - p * np.eye(3)))
    th = np.trace(x_); ee = _eeq(x_ - th / 3 * np.eye(3))
    if bv - np.tensordot(s_, x_) < (K_ - AF * p - tau_) * ee - 1e-9 * (1 + abs(bv)):
        lb_fail += 1
R["dp_lower_bound"] = dict(tested=n_lb, fails=lb_fail)
# associated limit ag = af: b = D(ep) + D*(sig) with D = support function of K = (k/af) theta
x_, s_ = flux(g), force(g)
R["dp_associated_separable"] = abs(dp_bipotential(x_, s_, K_, AF, AF) - (K_ / AF) * np.trace(x_)) \
    if np.trace(x_) >= AF * _eeq(x_ - np.trace(x_) / 3 * np.eye(3)) else 0.0

# ---------------------------------------------------------------- S-C Armstrong-Frederick return map
af = ArmstrongFrederick()
cons, elast, xsat = 0.0, 0.0, 0.0
for nstep in (20, 200):
    af.reset()
    eps_hist = np.concatenate([np.linspace(0, 0.02, nstep), np.linspace(0.02, -0.02, 2 * nstep),
                               np.linspace(-0.02, 0.03, 2 * nstep)])
    for e in eps_hist:
        n_tr = np.sign(af.E * (e - af.ep) - af.a * af.chi)
        s, X = af.step_strain(e)
        cons_e = abs(s - af.E * (e - af.ep)) / af.sigma_y          # sigma = E (eps - ep)
        elast = max(elast, cons_e)
        if abs(s - X) > af.sigma_y * (1 - 1e-9):                    # on the yield surface
            cons = max(cons, abs(abs(s - X) - af.sigma_y) / af.sigma_y)
        xsat = max(xsat, abs(X) / af.X_saturation)
R["af_stress_consistency"] = elast; R["af_yield_consistency"] = cons
R["af_min_dissipation_increment"] = float(af.min_D_inc); R["af_max_X_over_saturation"] = xsat

(ROOT / "build").mkdir(exist_ok=True)
(ROOT / "build" / "p1_si_checks.json").write_text(json.dumps(R, indent=1, default=float))
print(json.dumps(R, indent=1, default=float))


def e10(v):
    """Upper bound 10^k on a small error, as LaTeX."""
    v = max(float(v), 1e-16)
    return rf"10^{{{math.ceil(math.log10(v))}}}"


mac = {
    "nChkWiechert": e10(R["wiechert_Q"]), "nChkMaxwellQ": e10(R["maxwell_Q"]),
    "nChkMaxwellParts": e10(R["maxwell_parts"]), "nChkSlsLoc": e10(R["sls_peak_location"]),
    "nChkSlsHeight": e10(R["sls_peak_height"]), "nChkSlsRet": e10(R["sls_tau_ret"]),
    "nChkBurgersJ": e10(R["burgers_compliance"]), "nChkBurgersLam": e10(R["burgers_eigenvalues"]),
    "nChkBurgersRet": e10(R["burgers_retardation"]), "nChkCanonical": e10(R["canonical_diag_gep"]),
    "nChkEnergy": e10(R["energy_balance"]), "nChkAFstress": e10(max(R["af_stress_consistency"],
                                                                    R["af_yield_consistency"])),
    "nChkKVworst": e10(R["kelvin_voigt_limit"][0]), "nChkKVbest": e10(R["kelvin_voigt_limit"][-1]),
    "nChkDPtested": f"{R['dp_check_bipotential']['tested']}",
    "nChkDPfails": f"{R['dp_check_bipotential']['fails_convex_flux'] + R['dp_check_bipotential']['fails_convex_force'] + R['dp_check_bipotential']['fails_FY'] + R['dp_check_bipotential']['fails_graph']}",
    "nChkVoneEtaM": f"{np.mean([r['eta_M_over_eta'] for r in v1]):.3g}",
}
kk = [r["k_K_over_k2"] for r in v1]; ek = [r["eta_K_over_eta"] for r in v1]
mac["nChkVoneKk"] = f"{np.mean(kk):.3g}"; mac["nChkVoneEtaK"] = f"{np.mean(ek):.3g}"
dev = max(max(abs(r["eta_M_over_eta"] - 2) / 2, abs(r["k_K_over_k2"] - 4) / 4, abs(r["eta_K_over_eta"] - 2) / 2)
          for r in v1)
mac["nChkVoneDev"] = e10(dev)
L = ["% AUTO-GENERATED by repro/paper1/si_check_formulas.py -- do not edit."]
L += [rf"\newcommand{{\{k}}}{{\ensuremath{{{v}}}}}" for k, v in mac.items()]
(ROOT / "build" / "p1_si_checks.tex").write_text("\n".join(L) + "\n")
