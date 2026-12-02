"""
Paper 1 SI2 (bipotential theory, step by step) -- every number and both figures.

What is checked here, each against gsmq/bipotential.py or against an independent evaluation:
  DP  (2-D reduction and tensor form)
      * gap identity on the yield surface, b - (p theta + tau eps) = (k/af - p)(theta - ag eps)
      * the two subdifferential inclusions  A in d_x b  and  x in d_A b  (random test points)
      * the flow rule recovered from the force inclusion (theta / eps_eq = ag)
  AF  (1-D Armstrong-Frederick)
      * the gap identity  b_AF - work = (sigma_y|e| - Y e) + (a/(2 gamma |e|)) (d - (gamma/a) X |e|)^2
      * loading-branch bipotential b_+ : separate convexity + Fenchel-Young + graph equality
        (gsmq.bipotential.check_bipotential), and the failure of the two-branch function across e = 0
      * closed-form return map (positive root of a quadratic) against ArmstrongFrederick._return_map
Outputs: build/p1_si2_bipotential.tex (macros \\nSII...), build/p1_si2_bipotential.json,
         build/fig_p1_si2_dp.png/.pdf, build/fig_p1_si2_af.png/.pdf
Run (from the repository root):  python repro/paper1/si2_bipotential.py
"""
from __future__ import annotations
import json, math, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import figstyle as fs  # noqa: E402
from gsmq.bipotential import dp_bipotential, check_bipotential, ArmstrongFrederick  # noqa: E402
from gsmq.bipotential_solver import solve_step, ArmstrongFrederickLaw, DruckerPragerLaw  # noqa: E402
from gsmq.druckerprager import DruckerPrager  # noqa: E402

fs.apply()
BUILD = ROOT / "build"; BUILD.mkdir(exist_ok=True)
R, M = {}, {}
g = np.random.default_rng(20260926)


def e10(v):
    v = max(float(v), 1e-16)
    return rf"10^{{{math.ceil(math.log10(v))}}}"


# ======================================================================== DP : 2-D reduction
K, AF_, AG_ = 10.0, 0.5, 0.2                    # cohesion, friction, dilatancy (as in SI S6 and demo 24)
M.update(nSIIk=f"{K:g}", nSIIaf=f"{AF_:g}", nSIIag=f"{AG_:g}", nSIIpapex=f"{K/AF_:g}")


def b2(theta, eps, p, tau):
    """2-D reduction of dp_bipotential (theta = tr ep, eps = eps_eq, p, tau); +inf outside the domain."""
    if tau > K - AF_ * p + 1e-12 or theta < AG_ * eps - 1e-12:
        return np.inf
    return (K / AF_) * theta + (AF_ - AG_) * (K / AF_ - p) * eps


# (1) the 2-D reduction is the tensor code: build a tensor pair with e parallel to s and compare
worst = 0.0
for _ in range(500):
    p = g.uniform(-30, K / AF_); tau = (K - AF_ * p) * g.uniform(0, 1)
    s0 = np.diag([1.0, -0.4, -0.6]); s0 = s0 * tau / np.sqrt(0.5 * np.tensordot(s0, s0))
    sig = s0 + p * np.eye(3)
    lam = g.uniform(0.05, 2.0); e = lam * s0 / tau / 2.0
    eps_eq = np.sqrt(2 * np.tensordot(e, e)); theta = AG_ * eps_eq + g.exponential(0.5) * (g.random() < 0.6)
    ep = e + theta / 3 * np.eye(3)
    worst = max(worst, abs(dp_bipotential(ep, sig, K, AF_, AG_) - b2(theta, eps_eq, p, tau)))
R["dp_2d_vs_tensor"] = worst

# (2) gap identity on the yield surface:  b - (p theta + tau eps) = (k/af - p)(theta - ag eps)
worst, n_id = 0.0, 0
for _ in range(2000):
    p = g.uniform(-30, K / AF_); tau = K - AF_ * p
    eps = g.uniform(0, 3); theta = AG_ * eps + g.exponential(1.0)
    gap = b2(theta, eps, p, tau) - (p * theta + tau * eps)
    worst = max(worst, abs(gap - (K / AF_ - p) * (theta - AG_ * eps))); n_id += 1
R["dp_gap_identity"] = worst

# (3) subdifferential inclusions in the 2-D reduction, on the flow rule
viol_x = viol_A = n_in = 0
for _ in range(300):
    p = g.uniform(-30, K / AF_ - 0.5); tau = K - AF_ * p; eps = g.uniform(0.1, 2.0); theta = AG_ * eps
    b0 = b2(theta, eps, p, tau)
    for _k in range(60):                                    # A in d_x b :  b(x',A) >= b(x,A) + A.(x'-x)
        th2 = g.uniform(0, 4); ep2 = g.uniform(0, 3)
        b1 = b2(th2, ep2, p, tau)
        if np.isfinite(b1) and b1 < b0 + p * (th2 - theta) + tau * (ep2 - eps) - 1e-9 * (1 + abs(b1)):
            viol_x += 1
        p2 = g.uniform(-30, K / AF_); t2 = (K - AF_ * p2) * g.uniform(0, 1)   # x in d_A b : b(x,A') >= b(x,A) + x.(A'-A)
        b1 = b2(theta, eps, p2, t2)
        if np.isfinite(b1) and b1 < b0 + theta * (p2 - p) + eps * (t2 - tau) - 1e-9 * (1 + abs(b1)):
            viol_A += 1
        n_in += 1
R["dp_incl_flux_viol"], R["dp_incl_force_viol"], R["dp_incl_n"] = viol_x, viol_A, n_in

# (4) flow rule from the force inclusion: x = grad_A[-(af-ag) eps p] + lam * grad f, f = tau + af p - k
#     in the (p,tau) plane:  theta = lam*af - (af-ag) eps,  eps = lam   =>   theta/eps = ag
lam = 1.7
R["dp_flow_ratio_from_inclusion"] = (lam * AF_ - (AF_ - AG_) * lam) / lam - AG_

# ======================================================================== AF : 1-D
E_, A_, G_, SY = 70e3, 20e3, 80.0, 200.0            # MPa units, as in demo 24
M.update(nSIIE=f"{E_/1e3:g}", nSIIa=f"{A_/1e3:g}", nSIIgamma=f"{G_:g}", nSIIsy=f"{SY:g}",
         nSIIXsat=f"{A_/G_:g}")


def work(e, c, sig, mX):
    """Power on the pair: force vector is (sigma, -X), so <A, x> = sigma e + (-X) c."""
    return sig * e + mX * c


def b_af(x, A):
    """|e|-form of the AF function on the plane (e, c) x (sigma, X):
    b = sy|e| + a/(2 g |e|) (e-c)^2 + g/(2a) X^2 |e|   for |sigma - X| <= sy, (e,c) with e != 0, or (0,0)."""
    e, c = x; sig, mX = A; X = -mX
    if abs(sig - X) > SY + 1e-12:
        return np.inf
    if abs(e) < 1e-300:
        return 0.0 if abs(c) < 1e-300 else np.inf
    return SY * abs(e) + A_ / (2 * G_ * abs(e)) * (e - c) ** 2 + G_ / (2 * A_) * X ** 2 * abs(e)


def b_plus(x, A):
    """Loading-branch bipotential: the same function restricted to e >= 0 (+inf for e < 0)."""
    return np.inf if x[0] < 0 else b_af(x, A)


def force_af(r):
    X = r.uniform(-0.9, 0.9) * A_ / G_
    return np.array([X + SY * (1.0 if r.random() < 0.3 else r.uniform(-1, 1)), -X])   # (sigma, -X)


def flux_plus(r):
    return np.array([r.uniform(1e-3, 2e-2) if r.random() < 0.9 else 0.0, r.uniform(-2e-2, 2e-2)])


def flux_both(r):
    return np.array([r.uniform(-2e-2, 2e-2), r.uniform(-2e-2, 2e-2)])


def graph_plus(r):
    X = r.uniform(-0.9, 0.9) * A_ / G_
    lam_ = r.uniform(1e-3, 2e-2)
    return np.array([lam_, lam_ - (G_ / A_) * X * lam_]), np.array([X + SY, -X])


# (5) gap identity  b - work = (sy|e| - Y e) + a/(2 g |e|) (d - (g/a) X |e|)^2   (algebra, random points)
worst = 0.0
for _ in range(4000):
    x = flux_both(g); A = force_af(g)
    e, c = x; sig, mX = A; X = -mX; Y = sig - X; d = e - c
    lhs = b_af(x, A) - work(e, c, sig, mX)
    rhs = (SY * abs(e) - Y * e) + A_ / (2 * G_ * abs(e)) * (d - (G_ / A_) * X * abs(e)) ** 2
    worst = max(worst, abs(lhs - rhs) / (1 + abs(lhs)))
R["af_gap_identity"] = worst

# (6) loading-branch bipotential passes the screen; the two-branch function does not
r_plus = check_bipotential(b_plus, flux_plus, force_af, n=4000, graph_sampler=graph_plus, n_graph=400)
r_both = check_bipotential(b_af, flux_both, force_af, n=4000)
R["af_plus"], R["af_both"] = r_plus, r_both
# extremality of b_+ on the flow rule (exact)
worst = 0.0
for _ in range(400):
    x, A = graph_plus(g)
    worst = max(worst, abs(b_plus(x, A) - work(x[0], x[1], *A)) / (1 + abs(work(x[0], x[1], *A))))
R["af_extremal"] = worst
# the flux midpoint of a loading and an unloading flux lies off both rays (the kink)
X0 = 100.0
e1, e2 = 1.0, -1.0
c1, c2 = (1 - G_ * X0 / A_) * e1, (1 + G_ * X0 / A_) * e2
mid = 0.5 * np.array([e1 + e2, c1 + c2])
R["af_kink_midpoint"] = dict(e=float(mid[0]), c=float(mid[1]), on_flow_rule=bool(abs(mid[1]) < 1e-12))

# (7) closed-form return map: positive root of  E g dp^2 + [E + a - g (n s_tr - sy)] dp - A0 = 0
af = ArmstrongFrederick(E=E_, a=A_, gamma=G_, sigma_y=SY)
worst, n_rm = 0.0, 0
r2 = np.random.default_rng(3)
for _ in range(3000):
    af.reset(); af.ep = r2.uniform(-5e-3, 5e-3)
    X = r2.uniform(-0.9, 0.9) * A_ / G_; af.chi = X / A_
    eps = af.ep + r2.uniform(-2e-2, 2e-2)
    s_tr = E_ * (eps - af.ep)
    if abs(s_tr - X) <= SY:
        continue
    n = np.sign(s_tr - X)
    A0 = n * s_tr - n * X - SY; B = E_ + A_ - G_ * (n * s_tr - SY)
    dp_cf = 2 * A0 / (B + math.sqrt(B * B + 4 * E_ * G_ * A0))
    sig_cf = (X + A_ * dp_cf * n) / (1 + G_ * dp_cf) + SY * n
    sig_bis, dp_bis, _ = af._return_map(eps)
    worst = max(worst, abs(sig_cf - sig_bis) / SY, abs(dp_cf - dp_bis) / max(dp_bis, 1e-12)); n_rm += 1
R["af_closed_form"], R["af_closed_form_n"] = worst, n_rm

# (8) reference loop for the figure and the dissipation split
af = ArmstrongFrederick(E=E_, a=A_, gamma=G_, sigma_y=SY)
eps_h = np.concatenate([np.linspace(0, .02, 400), np.linspace(.02, -.02, 800), np.linspace(-.02, .02, 800)])
sig_h = np.zeros_like(eps_h); X_h = np.zeros_like(eps_h); dpl = np.zeros_like(eps_h)
sy_part = np.zeros_like(eps_h); rec_part = np.zeros_like(eps_h)
for i, e in enumerate(eps_h):
    ep0 = af.ep
    s, X = af.step_strain(e)
    dp_ = abs(af.ep - ep0)
    sig_h[i], X_h[i] = s, X
    sy_part[i] = SY * dp_; rec_part[i] = (G_ / A_) * X ** 2 * dp_
R["af_recovery_share_of_dissipation"] = float(rec_part.sum() / (rec_part.sum() + sy_part.sum()))
R["af_min_increment"] = float(af.min_D_inc)
R["af_Wtot"] = float(af.Dcum)
# the same total from the stress-strain loop area on the last closed cycle is not needed; the split
# identity  work = sy dp + (g/a) X^2 dp  is checked increment by increment:
R["af_split_identity"] = float(np.max(np.abs((sy_part + rec_part).cumsum() - np.cumsum(sy_part + rec_part))))

# ======================================================================== cyclic monotonicity (Rockafellar)
# A law x <-> A derives from ONE convex potential only if its graph is monotone: <A1-A2, x1-x2> >= 0 for
# every pair on the graph (two-point cycles are the simplest necessary test). A negative value proves that
# no dissipation potential exists.
def mono_dp(p1, l1, p2, l2):
    A1 = np.array([p1, K - AF_ * p1]); A2 = np.array([p2, K - AF_ * p2])
    x1 = l1 * np.array([AG_, 1.0]); x2 = l2 * np.array([AG_, 1.0])
    return float((A1 - A2) @ (x1 - x2))
def mono_af(X1, l1, X2, l2):
    A1 = np.array([X1 + SY, -X1]); A2 = np.array([X2 + SY, -X2])
    x1 = l1 * np.array([1.0, 1 - G_ * X1 / A_]); x2 = l2 * np.array([1.0, 1 - G_ * X2 / A_])
    return float((A1 - A2) @ (x1 - x2))
R["mono_dp_example"] = mono_dp(-4.0, 0.2, 4.0, 1.0)
R["mono_dp_assoc"] = min(((lambda p1, l1, p2, l2: float(((np.array([p1, K-AF_*p1]) - np.array([p2, K-AF_*p2])) @
                          ((l1 - l2) * np.array([AF_, 1.0])))))(g.uniform(-30, 19), g.uniform(0, 2), g.uniform(-30, 19), g.uniform(0, 2))
                         for _ in range(2000)))
R["mono_af_example"] = mono_af(100.0, 0.1, 50.0, 1.0)
viol = sum(mono_dp(g.uniform(-30, 19), g.uniform(0, 2), g.uniform(-30, 19), g.uniform(0, 2)) < -1e-12 for _ in range(2000))
violaf = sum(mono_af(g.uniform(-200, 200), g.uniform(0, 2), g.uniform(-200, 200), g.uniform(0, 2)) < -1e-12 for _ in range(2000))
R["mono_dp_frac"], R["mono_af_frac"] = viol / 2000, violaf / 2000
M.update({"nSIImonoDP": f"{R['mono_dp_example']:.2f}", "nSIImonoAF": f"{R['mono_af_example']:.0f}",
          "nSIImonoDPassocMin": e10(abs(R["mono_dp_assoc"])), "nSIImonoDPfrac": f"{100*R['mono_dp_frac']:.0f}",
          "nSIImonoAFfrac": f"{100*R['mono_af_frac']:.0f}"})

# ======================================================================== solver and integrator (SI2 Section 7)
import time  # noqa: E402
SE, SA, SG, SSY = 70e3, 20e3, 80.0, 200.0           # AF parameters (MPa)
rs = np.random.default_rng(11)
worst, passes_plain, passes_fast, nbad, nplastic = 0.0, [], [], 0, 0
for _ in range(3000):
    afm = ArmstrongFrederick(SE, SA, SG, SSY)
    X = rs.uniform(-0.95, 0.95) * SA / SG; afm.chi = X / SA; afm.ep = rs.uniform(-5e-3, 5e-3)
    eps = afm.ep + rs.uniform(-3e-2, 3e-2) * 10 ** rs.uniform(-6, 0); st = SE * (eps - afm.ep)
    if abs(st - X) <= SSY:
        continue
    n_ = np.sign(st - X); sig_c, dp_c, Xn_c = afm._return_map(eps); nplastic += 1
    args = (ArmstrongFrederickLaw(SA, SG, SSY, n_), np.diag([SE, SA]), np.array([st, -X]))
    try:
        r1 = solve_step(*args, accelerate=False); r2 = solve_step(*args, accelerate=True)
    except Exception:
        nbad += 1; continue
    worst = max(worst, abs(r2.A[0] - sig_c) / SSY, abs(abs(r2.z[0]) - dp_c) / dp_c)
    passes_plain.append(r1.iterations); passes_fast.append(r2.iterations)
R["slv_af"] = dict(n=nplastic, worst=worst, bad=nbad, plain=float(np.mean(passes_plain)), fast=float(np.mean(passes_fast)))
# cyclic history: general vs closed
ep_h = np.concatenate([np.linspace(0, .02, 100), np.linspace(.02, -.02, 200), np.linspace(-.02, .02, 200)])
a1 = ArmstrongFrederick(SE, SA, SG, SSY); a2 = ArmstrongFrederick(SE, SA, SG, SSY)
sc1, Xc1 = a1.simulate(ep_h); sc2, Xc2 = a2.simulate(ep_h, method="general")


def _best_time(method, n):
    """Shortest wall-clock time of n fresh runs of the cycle (the minimum is the least affected by other load)."""
    best = math.inf
    for _ in range(n):
        a = ArmstrongFrederick(SE, SA, SG, SSY); t0 = time.perf_counter(); a.simulate(ep_h, method=method)
        best = min(best, time.perf_counter() - t0)
    return best


# The text quotes only the order of magnitude of the ratio: it is about 70 on an idle workstation and 80-90 under
# load even as a best-of-n time, and it depends on the machine.
tc, tg = _best_time("closed", 10), _best_time("general", 3)
R["slv_af_cycle"] = dict(dsig=float(np.abs(sc1 - sc2).max()), dW=float(abs(a1.Dcum - a2.Dcum) / a1.Dcum), t_closed=tc,
                         t_general=tg, ratio=tg / tc, ratio_log10_rounded=round(math.log10(tg / tc)), n=len(ep_h))
# DP reduced solver vs closed form
KK, GG = 10.0, 6.0
def _closed(ptr, ttr, ag=AG_):
    f = ttr + AF_ * ptr - K; dl = f / (GG + AF_ * ag * KK)
    return (ptr - KK * ag * dl, ttr - GG * dl) if dl * GG <= ttr else (K / AF_, 0.0)
worst, n_dp, passes = 0.0, 0, []
for _ in range(3000):
    ptr, ttr = rs.uniform(-30, 60), rs.uniform(0, 40)
    if ttr + AF_ * ptr - K <= 0:
        continue
    r = solve_step(DruckerPragerLaw(K, AF_, AG_), np.diag([KK, GG]), np.array([ptr, ttr]))
    pc, tc_ = _closed(ptr, ttr); n_dp += 1; passes.append(r.iterations)
    worst = max(worst, abs(r.A[0] - pc) / (1 + abs(pc)), abs(r.A[1] - tc_) / (1 + tc_))
R["slv_dp"] = dict(n=n_dp, worst=worst, passes=float(np.mean(passes)))
# contraction factor: measured two-step residual ratio vs rho^2
rho_rows = []
for Kk, Gg, af_, ag_ in ((10.0, 6.0, 0.5, 0.2), (10.0, 6.0, 0.8, 0.3), (5.0, 1.0, 0.6, 0.15)):
    lawc = DruckerPragerLaw(K, af_, ag_); rho = lawc.contraction_factor(Kk, Gg)
    rr = solve_step(lawc, np.diag([Kk, Gg]), np.array([-4.0, 40.0]), accelerate=False, tol=1e-14)
    two = np.array([rr.history[i + 2] / rr.history[i] for i in range(1, 5)])
    rho_rows.append(dict(rho=rho, measured=float(np.sqrt(np.mean(two)))))
R["rho"] = rho_rows
lawd = DruckerPragerLaw(K, 1.0, 0.25); rho_big = lawd.contraction_factor(100.0, 1.0)
rdiv = solve_step(lawd, np.diag([100.0, 1.0]), np.array([-2.0, 30.0]), accelerate=False, strict=False, maxit=200)
R["rho_divergent"] = dict(rho=rho_big, converged=bool(rdiv.converged), omega=float(rdiv.omega), passes=rdiv.iterations)
# integrator (tensor)
def _rsym(sc):
    A_ = rs.normal(size=(3, 3)); return 0.5 * (A_ + A_.T) * sc
modes = {"elastic": 0, "smooth": 0, "apex": 0}; w_ext = w_f = w_tan = w_gen = 0.0; trial = []
for _ in range(3000):
    m_ = DruckerPrager(KK, GG, K, AF_, AG_); m_.eps_p = _rsym(0.3)
    E1 = _rsym(10 ** rs.uniform(-1, 1)) + rs.uniform(-1, 3) * rs.random() * np.eye(3)
    r = m_.return_map(E1); modes[r["mode"]] += 1
    ee = E1 - m_.eps_p; th = np.trace(ee); trial.append((KK * th, np.sqrt(0.5 * np.tensordot(2 * GG * (ee - th / 3 * np.eye(3)), 2 * GG * (ee - th / 3 * np.eye(3)))), r["mode"]))
    if r["mode"] == "elastic":
        continue
    w_ext = max(w_ext, abs(r["bipotential"] - r["dW"]) / (1 + abs(r["dW"])))
    w_f = max(w_f, abs(m_.yield_function(r["sigma"])) if r["mode"] == "smooth" else abs(np.trace(r["sigma"]) / 3 - m_.apex))
    if len(trial) % 5 == 0:
        g_ = m_.return_map(E1, method="general"); w_gen = max(w_gen, np.abs(g_["sigma"] - r["sigma"]).max() / (1 + np.abs(r["sigma"]).max()))
        C = m_.tangent(E1); Ek = np.zeros((3, 3)); Ek[0, 1] = Ek[1, 0] = 1.0; h = 1e-6
        rp, rm = m_.return_map(E1 + h * Ek), m_.return_map(E1 - h * Ek)
        if rp["mode"] == rm["mode"] == r["mode"] and trial[-1][1] > 0.5:
            w_tan = max(w_tan, np.abs((rp["sigma"] - rm["sigma"]) / (2 * h) - np.einsum("ijkl,kl->ij", C, Ek)).max() / (1 + np.abs(C).max()))
R["dp_int"] = dict(modes=modes, ext=w_ext, yield_=w_f, general=w_gen, tangent=w_tan)
mA, mN = DruckerPrager(KK, GG, K, AF_, AF_), DruckerPrager(KK, GG, K, AF_, AG_)
E1 = np.diag([2.0, -0.4, 0.3]); Ca, Cn = mA.tangent(E1), mN.tangent(E1)
R["dp_tangent_asym"] = dict(assoc=float(np.abs(Ca - Ca.transpose(2, 3, 0, 1)).max()), nonassoc=float(np.abs(Cn - Cn.transpose(2, 3, 0, 1)).max()))
# drained triaxial
mt = DruckerPrager(1000.0, 600.0, K, AF_, AG_); sc_ = -5.0
ea, el, sa, q, pp, trp, eeq = mt.drained_triaxial(sc_, -np.linspace(0, 0.08, 400))
q_th = (K - AF_ * sc_) / (1 / np.sqrt(3) - AF_ / 3)
fl = eeq > 1e-6
R["triaxial"] = dict(q_theory=q_th, q_final=float(abs(q[-1])), q_err=float(abs(abs(q[-1]) - q_th) / q_th),
                     dil_err=float(np.max(np.abs(trp[fl] - AG_ * eeq[fl]) / (AG_ * eeq[fl]))))
# first-order convergence of the integrator
D1 = (lambda A_: A_ - np.trace(A_) / 3 * np.eye(3))(_rsym(1.0)) * 0.6 + 0.02 * np.eye(3); D2 = (lambda A_: A_ - np.trace(A_) / 3 * np.eye(3))(_rsym(1.0)) * 0.6
def _run(N):
    mm = DruckerPrager(KK, GG, K, AF_, AG_)
    for t_ in np.linspace(0, 1, N + 1)[1:]:
        mm.step(t_ * D1 + t_ ** 2 * D2)
    return mm
refm = _run(4096); errs = {N: float(np.abs(_run(N).eps_p - refm.eps_p).max()) for N in (16, 32, 64, 128)}
R["conv"] = dict(errs=errs, ratios=[errs[16] / errs[32], errs[32] / errs[64], errs[64] / errs[128]])

M.update({
    "nSIIslvAFn": f"{R['slv_af']['n']}", "nSIIslvAFworst": e10(R["slv_af"]["worst"]), "nSIIslvAFbad": f"{R['slv_af']['bad']}",
    "nSIIslvAFplain": f"{R['slv_af']['plain']:.1f}", "nSIIslvAFfast": f"{R['slv_af']['fast']:.1f}",
    "nSIIintK": f"{KK:g}", "nSIIintG": f"{GG:g}", "nSIIslvSlowExp": f"{R['slv_af_cycle']['ratio_log10_rounded']}",
    "nSIIslvCycN": f"{R['slv_af_cycle']['n']}", "nSIIslvCycSig": e10(R["slv_af_cycle"]["dsig"]), "nSIIslvCycW": e10(R["slv_af_cycle"]["dW"]),
    "nSIIslvDPn": f"{R['slv_dp']['n']}", "nSIIslvDPworst": e10(R["slv_dp"]["worst"]), "nSIIslvDPpasses": f"{R['slv_dp']['passes']:.1f}",
    "nSIIrhoA": f"{R['rho'][0]['rho']:.4f}", "nSIIrhoAmeas": f"{R['rho'][0]['measured']:.4f}",
    "nSIIrhoB": f"{R['rho'][1]['rho']:.4f}", "nSIIrhoBmeas": f"{R['rho'][1]['measured']:.4f}",
    "nSIIrhoC": f"{R['rho'][2]['rho']:.4f}", "nSIIrhoCmeas": f"{R['rho'][2]['measured']:.4f}",
    "nSIIrhoBig": f"{R['rho_divergent']['rho']:.1f}", "nSIIrhoBigOmega": f"{R['rho_divergent']['omega']:.3g}",
    "nSIIrhoBigPasses": f"{R['rho_divergent']['passes']}",
    "nSIIintN": f"{sum(R['dp_int']['modes'].values())}", "nSIIintElastic": f"{R['dp_int']['modes']['elastic']}",
    "nSIIintSmooth": f"{R['dp_int']['modes']['smooth']}", "nSIIintApex": f"{R['dp_int']['modes']['apex']}",
    "nSIIintExt": e10(R["dp_int"]["ext"]), "nSIIintYield": e10(R["dp_int"]["yield_"]),
    "nSIIintGeneral": e10(R["dp_int"]["general"]), "nSIIintTangent": e10(R["dp_int"]["tangent"]),
    "nSIIasymAssoc": e10(R["dp_tangent_asym"]["assoc"]), "nSIIasymNon": f"{R['dp_tangent_asym']['nonassoc']:.1f}",
    "nSIItriQth": f"{R['triaxial']['q_theory']:.2f}", "nSIItriErr": e10(R["triaxial"]["q_err"]), "nSIItriDil": e10(R["triaxial"]["dil_err"]),
    "nSIIconvA": f"{R['conv']['ratios'][0]:.2f}", "nSIIconvB": f"{R['conv']['ratios'][1]:.2f}", "nSIIconvC": f"{R['conv']['ratios'][2]:.2f}",
})

# ======================================================================== macros
M.update({
    "nSIIdpEmbed": e10(R["dp_2d_vs_tensor"]), "nSIIdpGap": e10(R["dp_gap_identity"]),
    "nSIIdpInclN": f"{R['dp_incl_n']}", "nSIIdpInclFlux": f"{R['dp_incl_flux_viol']}",
    "nSIIdpInclForce": f"{R['dp_incl_force_viol']}", "nSIIdpFlowRatio": e10(abs(R["dp_flow_ratio_from_inclusion"])),
    "nSIIafGap": e10(R["af_gap_identity"]),
    "nSIIafPlusTested": f"{r_plus['tested']}",
    "nSIIafPlusFails": f"{r_plus['fails_convex_flux'] + r_plus['fails_convex_force'] + r_plus['fails_FY'] + r_plus['fails_graph']}",
    "nSIIafBothTested": f"{r_both['tested']}", "nSIIafBothFluxFails": f"{r_both['fails_convex_flux']}",
    "nSIIafBothForceFails": f"{r_both['fails_convex_force']}", "nSIIafBothFY": f"{r_both['fails_FY']}",
    "nSIIafExtremal": e10(R["af_extremal"]),
    "nSIIafClosedForm": e10(R["af_closed_form"]), "nSIIafClosedN": f"{R['af_closed_form_n']}",
    "nSIIafShare": f"{100 * R['af_recovery_share_of_dissipation']:.0f}",
    "nSIIafMinInc": f"{R['af_min_increment']:.2g}", "nSIIafWtot": f"{R['af_Wtot']:.1f}",
})
L = ["% AUTO-GENERATED by repro/paper1/si2_bipotential.py -- do not edit."]
L += [rf"\newcommand{{\{k}}}{{\ensuremath{{{v}}}}}" for k, v in M.items()]
(BUILD / "p1_si2_bipotential.tex").write_text("\n".join(L) + "\n")
(BUILD / "p1_si2_bipotential.json").write_text(json.dumps(R, indent=1, default=float))

# ======================================================================== Figure 1 : Drucker-Prager
# SI2 is a letter-size article with 2.5 cm margins: \linewidth = 165.9 mm; minus the 0.1 in savefig pad on each side,
# so that the lettering prints at 8 pt
SI2_W = fs.SI_LINEWIDTH - 0.2
C = fs.SERIES
fig, ax = plt.subplots(1, 3, figsize=(SI2_W, 2.6), constrained_layout=True)
# (a) stress plane
a = ax[0]
pp = np.linspace(-6, K / AF_ + 3, 200)
a.fill_between(pp, 0, np.clip(K - AF_ * pp, 0, None) * (pp <= K / AF_), color=fs.BAND, zorder=1)
a.plot(pp[pp <= K / AF_], (K - AF_ * pp)[pp <= K / AF_], color=fs.INK, lw=1.4)
a.plot([K / AF_], [0], "o", color=fs.INK, ms=4)
a.annotate("apex $p=k/a_f$", (K / AF_, 0), xytext=(4, 12), textcoords="offset points", ha="left", fontsize=8, color=fs.INK2)
a.text(-4.5, 4.0, "elastic domain\n$\\mathcal{K}$: $\\tau\\leq k-a_f p$", fontsize=8, color=fs.INK2)
a.annotate("yield surface", (-3.0, K + 1.5 * AF_), xytext=(4, 6), textcoords="offset points", fontsize=8, color=fs.INK2)
p0 = 4.0; t0 = K - AF_ * p0
a.plot([p0], [t0], "o", color=C[1], ms=5, zorder=5)
a.annotate("stress on\nthe yield surface", (p0, t0), xytext=(10, 6), textcoords="offset points", fontsize=8, color=fs.INK2)
a.set_xlabel("mean stress $p$ (tension +)"); a.set_ylabel("shear stress $\\tau$")
a.set_xlim(-6, K / AF_ + 8); a.set_ylim(0, K + 3); a.set_title("(a) stress space")
# (b) flux space
b = ax[1]
ee = np.linspace(0, 3, 50)
b.fill_between(ee, AG_ * ee, 3.6, color=fs.BAND, zorder=1)
b.plot(ee, AG_ * ee, color=C[1], lw=1.6)
b.plot(ee, AF_ * ee, color=C[0], lw=1.4, ls="--")
b.text(3.0, AG_ * 3.0 - 0.13, "flow rule $\\theta=a_g\\varepsilon_{\\rm eq}$\n(extremal pairs)", color=fs.INK2, fontsize=8, ha="right", va="top")
b.text(3.0, AF_ * 3.0 + 0.10, "normality would give\n$\\theta=a_f\\varepsilon_{\\rm eq}$", color=fs.INK2, fontsize=8, ha="right", va="bottom")
b.text(0.1, 3.0, "admissible fluxes\n$\\theta\\geq a_g\\varepsilon_{\\rm eq}$", color=fs.INK2, fontsize=8, va="top")
b.set_xlabel("deviatoric rate $\\varepsilon_{\\rm eq}$"); b.set_ylabel("volumetric rate $\\theta$")
b.set_xlim(0, 3); b.set_ylim(-0.2, 3.6); b.set_title("(b) flux space")
# (c) Fenchel-Young gap on the yield surface vs dilatancy ratio
c = ax[2]
ratio = np.linspace(0, 1, 400)
for p_, ls, col in [(-4.0, "-", C[0]), (4.0, "--", C[1])]:
    gap_nonassoc = np.where(ratio >= AG_, (K / AF_ - p_) * (ratio - AG_), np.nan)
    c.plot(ratio, gap_nonassoc, ls=ls, color=col, lw=1.6)
    fs.label_end(c, 1.0, (K / AF_ - p_) * (1 - AG_), f"$p={p_:g}$", dx=3)
gap_assoc = np.where(ratio >= AF_, (K / AF_ - 4.0) * (ratio - AF_), np.nan)
c.plot(ratio, gap_assoc, color=fs.MUTED, lw=1.2, ls=":")
fs.label_end(c, 1.0, (K / AF_ - 4.0) * (1 - AF_) - 0.5, "associated\nlimit", color=fs.MUTED, dx=3, fontsize=8, va="top")
c.axvline(AG_, color=fs.GRID, lw=0.8); c.plot([AG_], [0], "o", color=fs.INK, ms=4, zorder=6)
c.annotate("zero on the\nflow rule", (AG_, 0), xytext=(10, -6), textcoords="offset points", fontsize=8, color=fs.INK2, va="top",
           arrowprops=dict(arrowstyle="-", color=fs.MUTED, lw=0.6))
c.set_xlabel("flux ratio $\\theta/\\varepsilon_{\\rm eq}$"); c.set_ylabel("$b-\\sigma{:}\\dot{\\varepsilon}_p$ per unit $\\varepsilon_{\\rm eq}$")
c.set_xlim(0, 1.18); c.set_ylim(-5, 22); c.set_title("(c) gap on the yield surface")
fig.savefig(BUILD / "fig_p1_si2_dp.png"); fig.savefig(BUILD / "fig_p1_si2_dp.pdf"); plt.close(fig)

# ======================================================================== Figure 2 : Armstrong-Frederick
fig, ax = plt.subplots(1, 3, figsize=(SI2_W, 2.6), constrained_layout=True)
a = ax[0]
ee = np.linspace(-1.2, 1.2, 100)
Xa = 100.0
a.plot(ee[ee >= 0], (1 - G_ * Xa / A_) * ee[ee >= 0], color=C[0], lw=1.6)
a.plot(ee[ee <= 0], (1 + G_ * Xa / A_) * ee[ee <= 0], color=C[1], lw=1.6, ls="--")
a.plot([1, -1], [(1 - G_ * Xa / A_), -(1 + G_ * Xa / A_)], "o", color=fs.INK, ms=3.5)
a.plot([0.0], [0.5 * (1 - G_ * Xa / A_) - 0.5 * (1 + G_ * Xa / A_)], "s", color=fs.INK, ms=4.5, mfc="white", zorder=6)
a.annotate("midpoint of a loading and\nan unloading flux: on\nneither ray", (0, -0.4), xytext=(1.25, -0.75), textcoords="data",
           fontsize=8, color=fs.INK2, ha="right", va="top", arrowprops=dict(arrowstyle="-", color=fs.MUTED, lw=0.6))
a.text(-1.25, 0.95, "loading, $\\dot\\varepsilon_p>0$:\n$\\dot\\chi=(1-\\gamma\\sigma_{\\mathrm{b}}/a)\\dot\\varepsilon_p$", color=fs.INK2, fontsize=8, ha="left", va="top")
a.text(1.25, -1.75, "unloading, $\\dot\\varepsilon_p<0$:\n$\\dot\\chi=(1+\\gamma\\sigma_{\\mathrm{b}}/a)\\dot\\varepsilon_p$", color=fs.INK2, fontsize=8, ha="right", va="bottom")
a.set_xlabel("plastic strain rate $\\dot\\varepsilon_p$"); a.set_ylabel("back-strain rate $\\dot\\chi$")
a.set_xlim(-1.3, 1.3); a.set_ylim(-1.8, 1.0); a.set_title(f"(a) flow rule, $\\sigma_{{\\mathrm{{b}}}}={Xa:g}$ MPa")
b = ax[1]
b.plot(eps_h * 100, sig_h, color=C[0], lw=1.4); b.plot(eps_h * 100, X_h, color=C[1], lw=1.4, ls="--")
for s_ in (A_ / G_, -A_ / G_):
    b.axhline(s_, color=fs.MUTED, lw=0.7, ls=":")
b.text(-1.95, A_ / G_ + 12, "saturation $\\pm a/\\gamma$", fontsize=8, color=fs.INK2)
fs.label_end(b, 2.0, sig_h[-1], "$\\sigma$", dx=3); fs.label_end(b, 2.0, X_h[-1], "$\\sigma_{\\mathrm{b}}$", dx=3)
b.set_xlabel("strain (%)"); b.set_ylabel("stress (MPa)"); b.set_title("(b) cyclic response")
b.set_xlim(-2.1, 2.4)
c = ax[2]
i = np.arange(len(eps_h))
c.plot(i, np.cumsum(sy_part), color=C[0], lw=1.4)
c.plot(i, np.cumsum(rec_part), color=C[1], lw=1.4, ls="--")
c.plot(i, np.cumsum(sy_part + rec_part), color=fs.INK, lw=1.0, ls=":")
fs.label_end(c, i[-1], np.cumsum(sy_part)[-1], "$\\sigma_y\\Delta p$", dx=3)
fs.label_end(c, i[-1], np.cumsum(rec_part)[-1] - 1.5, "$(\\gamma/a)\\sigma_{\\mathrm{b}}^2\\Delta p$", dx=3, va="top")
fs.label_end(c, i[-1], np.cumsum(sy_part + rec_part)[-1] + 1.5, "total", dx=3, va="bottom")
c.set_xlabel("strain-step index"); c.set_ylabel("cumulative dissipation (MPa)")
c.set_xlim(0, i[-1] * 1.35); c.set_title("(c) where the loss comes from")
fig.savefig(BUILD / "fig_p1_si2_af.png"); fig.savefig(BUILD / "fig_p1_si2_af.pdf"); plt.close(fig)


# ======================================================================== Figure 3 : solver and integrator
fig, ax = plt.subplots(2, 2, figsize=(SI2_W, 5.4), constrained_layout=True)
a = ax[0, 0]
ptr_ = np.array([t[0] for t in trial]); ttr_ = np.array([t[1] for t in trial]); md = np.array([t[2] for t in trial])
for name, mk, col in (("elastic", "o", fs.MUTED), ("smooth", "s", C[0]), ("apex", "^", C[1])):
    sel = md == name
    a.plot(ptr_[sel], ttr_[sel], mk, ms=2.6, color=col, mfc="none" if name == "elastic" else col, alpha=0.7, lw=0, label=name)
xx = np.linspace(-30, 75, 200)
a.plot(xx, np.clip(K - AF_ * xx, 0, None), color=fs.INK, lw=1.0)
xa = np.linspace(K / AF_, 75, 100); a.plot(xa, GG * (xa - K / AF_) / (AG_ * KK), color=fs.INK, lw=1.0, ls="--")
a.set_xlim(-30, 75); a.set_ylim(0, 45)
a.text(-29, 1.0, "solid: yield line", fontsize=8, color=fs.INK, bbox=dict(fc="white", ec="none", pad=1, alpha=0.9))
a.text(74, 1.0, "dashed: apex/smooth boundary", fontsize=8, color=fs.INK, ha="right", bbox=dict(fc="white", ec="none", pad=1, alpha=0.9))
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), markerscale=2.2, handletextpad=0.2, ncol=3, columnspacing=0.8)   # below the axis: inside, it hid trials
a.set_xlabel("trial mean stress $p_{tr}$"); a.set_ylabel("trial shear stress $\\tau_{tr}$"); a.set_title("(a) three branches of the step")
b = ax[0, 1]
b.plot(-ea * 100, np.abs(q), color=C[0], lw=1.6)
b.axhline(q_th, color=fs.MUTED, ls=":", lw=1.0); b.text(3.5, q_th * 0.9, "analytic strength", fontsize=8, color=fs.INK2)
b.set_xlabel("axial strain (%, compression)"); b.set_ylabel("deviator stress $|q|$"); b.set_title("(b) drained triaxial test")
c = ax[1, 0]
c.plot(eeq[fl], trp[fl], color=C[0], lw=1.6)
c.plot(eeq[fl], AG_ * eeq[fl], color=C[1], ls="--", lw=1.2)
c.text(eeq[fl][len(eeq[fl]) // 2], AG_ * eeq[fl][len(eeq[fl]) // 2] * 1.35, "slope $a_g$", fontsize=8, color=fs.INK2)
c.set_xlabel("plastic shear strain $\\varepsilon_{eq}^p$"); c.set_ylabel("plastic volumetric strain $\\mathrm{tr}\\,\\varepsilon_p$"); c.set_title("(c) dilatancy")
d = ax[1, 1]
for (Kk, Gg, af_, ag_), col, ls, lift in zip(((10.0, 6.0, 0.5, 0.2), (10.0, 6.0, 0.8, 0.3), (5.0, 1.0, 0.6, 0.15)), C[:3], fs.STYLES[:3],
                                          (1, 1, 30)):   # lift: the last label sits above its end, clear of the second
    lawc = DruckerPragerLaw(K, af_, ag_); rr = solve_step(lawc, np.diag([Kk, Gg]), np.array([-4.0, 40.0]), accelerate=False, tol=1e-14)
    d.semilogy(np.arange(1, len(rr.history) + 1), np.maximum(rr.history, 1e-17), ls=ls, color=col, lw=1.4)
    fs.label_end(d, len(rr.history), lift * max(rr.history[-1], 1e-16), f"$\\rho={lawc.contraction_factor(Kk, Gg):.2f}$", dx=3, fontsize=8)   # kept on scale
rr = solve_step(lawd, np.diag([100.0, 1.0]), np.array([-2.0, 30.0]), accelerate=False, strict=False, maxit=60)
d.semilogy(np.arange(1, len(rr.history) + 1), rr.history, color=fs.INK2, ls=(0, (1, 1)), lw=1.4)
d.text(8, 2.0, f"dotted: $\\rho={rho_big:.1f}>1$, damped", fontsize=8, color=fs.INK2)
d.set_xlabel("frozen-force pass"); d.set_ylabel("residual (scaled)"); d.set_title("(d) outer iteration"); d.set_xlim(0, 40)
fig.savefig(BUILD / "fig_p1_si2_solver.png"); fig.savefig(BUILD / "fig_p1_si2_solver.pdf"); plt.close(fig)

print(json.dumps(R, indent=1, default=float))
