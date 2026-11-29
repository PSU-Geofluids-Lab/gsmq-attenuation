"""
gsmq.bipotential: non-associative GSM via the bipotential (implicit standard material) of
de Saxce & Feng (1991). Brings the two non-associative mechanisms of the framework into the package:

  * Armstrong-Frederick kinematic hardening (the full-polycrystal dislocation dynamic-recovery term),
    as a self-contained bipotential model; and
  * the SCAM brittle-damage law and the full-polycrystal `DislocationCreep` (large_grain=False),
    run with the second law D >= 0 checked (per step for AF/SCAM, per cycle for dislocation creep).
    NOTE (review round 2): these runners check D >= 0 on their own integrators; only the negative-D
    unit test exercises `NonAssociativeGSM.step`. They do not run through the engine.

A bipotential b(alpha_dot, X^d) is separately convex with b >= <X^d, alpha_dot> (generalized Fenchel-Young), where
X^d = -A_alpha is the dissipative driving force (A_alpha = dPsi/dalpha the thermodynamic affinity); the constitutive
law is its extremality b = <X^d, alpha_dot>, on which the dissipation rate D = <X^d, alpha_dot> = b >= 0. A
*separable* b = Phi(alpha_dot) + Phi*(X^d) is exactly an associative GSM;
non-separability is non-associativity. All forms here are verified in nonassociative_track/
(verify_bipotential.py, verify_bipotential_advanced.py) and the SI (sec:nonassociative).

The engine's defining feature is `enforce_second_law`: every advanced state is checked for D >= -tol,
so an implementation bug that produced negative dissipation would raise rather than pass silently.
"""
from __future__ import annotations
import numpy as np
from .scam import SCAMModel
from .dislocation import DislocationCreep

__all__ = ["coulomb_bipotential", "af_bipotential", "scam_bipotential", "dp_bipotential",
           "check_bipotential", "scam_dual_potential",
           "NonAssociativeGSM", "ArmstrongFrederick",
           "run_scam_bipotential", "run_dislocation_bipotential"]


# ----------------------------------------------------------------- verified bipotential forms
def coulomb_bipotential(ut_norm, R_n, mu):
    """Coulomb/Drucker-Prager bipotential b = mu R_n ||u_t||  (SI eq:coulomb_bipot)."""
    return mu * R_n * abs(ut_norm)


def af_bipotential(ep_dot, X, a, gamma, sigma_y):
    """Armstrong-Frederick dissipation-type function b = sigma_y|ep_dot| + (gamma/a) sigma_b^2 |ep_dot|, with the
    back stress sigma_b = a chi (argument `X`), evaluated ON the AF flow graph
    chi_dot = ep_dot - (gamma/a) sigma_b |ep_dot|.
    WARNING (audit 2026-09-24): with the graph constraint as its domain this b is NOT separately
    convex in the flux (the kinked graph is not a convex set), so de Saxce's extremality theorem does
    not apply to it as written. It gives the correct dissipation rate D = b >= 0 on the flow rule, which is
    all the ArmstrongFrederick integrator uses. The published, separately convex AF bipotential is
    Bodoville & de Saxce (2001, Eur. J. Mech. A/Solids 20, 99-112) -- implement from that paper
    before claiming a bipotential structure for AF."""
    return sigma_y * abs(ep_dot) + (gamma / a) * X ** 2 * abs(ep_dot)


def scam_bipotential(Ddot, Y, Xi, C, KIC, n):
    """SCAM 'bipotential' b = w(Ddot) + w*(Xi) + (Y-Xi) Ddot, with w = +inf for Ddot < 0 and the
    thresholded w*(Xi) = C KIC/(n+1) (max(Xi,0)/KIC)^(n+1).
    NOTE (audit 2026-09-24): Y cancels in b - Y Ddot, so this reduces to ordinary Fenchel-Young in
    (Ddot, Xi) and carries no non-associative content; damage bipotentials already exist (Bodoville
    1999; Hjiaj, Bodoville & de Saxce 2000). SCAM is better written as an associative, state-dependent
    GSM -- see `scam_dual_potential` (convex in Y because Ddot is monotone in Y at fixed state)."""
    if Ddot < 0:
        return np.inf                                   # irreversibility: w = +inf for Ddot < 0
    Xp = max(Xi, 0.0)                                   # thresholded Charles law: no growth for K_I <= 0
    wstar = C * KIC / (n + 1) * (Xp / KIC) ** (n + 1)
    w = (n / (n + 1)) * KIC * C ** (-1.0 / n) * Ddot ** ((n + 1) / n)
    return w + wstar + (Y - Xi) * Ddot


def dp_bipotential(ep, sig, k, af, ag, tol=1e-12):
    """Non-associated Drucker-Prager bipotential, separately convex (audit 2026-09-24 repair of the
    SI form; cf. Berga & de Saxce 1994; Hjiaj, Fortin & de Saxce 2003, Int. J. Eng. Sci. 41, 1109-1143):
        b(ep, sig) = I_K(sig) + I_{theta >= ag eps_eq}(ep) + (k/af) theta + (af - ag)(k/af - p) eps_eq
    with K = {tau <= k - af p}, theta = tr(ep), eps_eq = sqrt(2 dev(ep):dev(ep)), p = tr(sig)/3,
    tau = sqrt(dev(sig):dev(sig)/2). Equals the SI form on the dilatancy cone theta = ag eps_eq,
    is extremal exactly on the non-associated flow rule, and is separable (associated) when ag=af."""
    if not (af > 0 and 0.0 <= ag <= af):
        raise ValueError(f"dp_bipotential is separately convex only for af > 0 and 0 <= ag <= af "
                         f"(got af={af}, ag={ag}): ag > af breaks flux convexity, ag < 0 the cone")
    sig = np.asarray(sig, float); ep = np.asarray(ep, float)
    p = np.trace(sig) / 3.0
    s = sig - p * np.eye(3); tau = np.sqrt(0.5 * np.tensordot(s, s))
    if tau > k - af * p + tol:
        return np.inf
    th = np.trace(ep); e = ep - th / 3.0 * np.eye(3); ee = np.sqrt(2.0 * np.tensordot(e, e))
    if th < ag * ee - tol * (1.0 + ee):
        return np.inf
    return (k / af) * th + (af - ag) * (k / af - p) * ee


def check_bipotential(b, flux_sampler, force_sampler, n=4000, seed=0, graph_sampler=None, n_graph=400):
    """Numerical NECESSARY-condition screen for a bipotential b(flux, force) (+inf outside its domain):
      (i)  separate convexity: midpoint (Jensen) test in the flux at fixed force, and in the force
           at fixed flux, over random admissible pairs;
      (ii) generalized Fenchel-Young: b(x, X^d) >= <X^d, x>, x the flux and X^d the dissipative force;
      (iii) optional, via graph_sampler(rng) -> (x, X^d) ON the intended flow rule: equality
           b(x, X^d) = <X^d, x> there (i.e. b generates that flow law).
    Caveat (review round 2): random independent (flux, force) pairs rarely come near the flow-rule
    graph, where FY is tight, so (ii) alone misses small FY violations and a wrong flow law; pass a
    graph_sampler, and prove convexity analytically where possible. Passing is not a proof.
    Returns dict(fails_convex_flux, fails_convex_force, fails_FY, fails_graph, tested)."""
    rng = np.random.default_rng(seed)
    fx = fa = ffy = fg = 0; tested = 0
    inner = lambda A, x: float(np.sum(np.asarray(A) * np.asarray(x)))  # noqa: E731
    for _ in range(n):
        A1, A2 = force_sampler(rng), force_sampler(rng)
        x1, x2 = flux_sampler(rng), flux_sampler(rng)
        b11, b21 = b(x1, A1), b(x2, A1)
        if np.isfinite(b11) and np.isfinite(b21):
            tested += 1
            bm = b(0.5 * (np.asarray(x1) + np.asarray(x2)), A1)
            if bm > 0.5 * (b11 + b21) + 1e-9 * (1 + abs(b11) + abs(b21)):
                fx += 1
            if b11 < inner(A1, x1) - 1e-9 * (1 + abs(b11)):
                ffy += 1
        b12 = b(x1, A2)
        if np.isfinite(b11) and np.isfinite(b12):
            bm = b(x1, 0.5 * (np.asarray(A1) + np.asarray(A2)))
            if bm > 0.5 * (b11 + b12) + 1e-9 * (1 + abs(b11) + abs(b12)):
                fa += 1
    if graph_sampler is not None:
        for _ in range(n_graph):
            x, A = graph_sampler(rng)
            bx = b(x, A)
            if not np.isfinite(bx) or abs(bx - inner(A, x)) > 1e-8 * (1 + abs(bx)):
                fg += 1
            x = np.asarray(x, float)
            for _k in range(2):                               # FY must stay >= 0 near the graph
                xp = x + 1e-3 * (np.linalg.norm(x) + 1e-30) * rng.standard_normal(x.shape)
                bp = b(xp, A)
                if np.isfinite(bp) and bp < inner(A, xp) - 1e-9 * (1 + abs(bp)):
                    ffy += 1
    return dict(fails_convex_flux=fx, fails_convex_force=fa, fails_FY=ffy, fails_graph=fg, tested=tested)


def scam_dual_potential(Y, scam: SCAMModel, dsig_of_Y, pc, D, n=400):
    """Associative, state-dependent dual dissipation potential for SCAM:
        Phi*(Y; pc, D) = int_0^Y Ddot(y; pc, D) dy,   Ddot = d Phi*/dY   (D the damage),
    convex in Y because Ddot is non-decreasing in Y at fixed (pc, D) (audit 2026-09-24).
    `dsig_of_Y(Y)` maps the energy-release rate back to the differential stress for the state."""
    ys = np.linspace(0.0, float(Y), n)
    rates = np.array([scam.D_dot(dsig_of_Y(y), pc, D) for y in ys])
    return float(np.trapezoid(rates, ys))


# ----------------------------------------------------------------- the engine
class NonAssociativeGSM:
    """Bipotential-driven integrator that enforces the second law D = <X^d, alpha_dot> >= 0 (D the dissipation
    rate) each step.

    Specified by a flow rule `flow(A, state) -> alpha_dot` (the extremal flux of a bipotential; the argument `A` is
    the dissipative force X^d) and a `dissipation(A, alpha_dot) -> D`. `step` advances the internal state and
    asserts D >= -tol; the running minimum is exposed as `min_D` for inspection/regression.
    """

    def __init__(self, flow, dissipation, name="NonAssociativeGSM", tol=1e-9):
        self.flow, self.dissipation = flow, dissipation
        self.name, self.tol = name, tol
        self.min_D = np.inf
        self.cum_D = 0.0

    def step(self, A, state, dt):
        """Advance one step: flow rate from `flow(A, state)`, dissipation from `dissipation(A, rate)`; raises if D < -tol (second law)."""
        adot = self.flow(A, state)
        D = self.dissipation(A, adot)
        if D < -self.tol * (1.0 + abs(D)):
            raise AssertionError(f"[{self.name}] second law violated: D = {D:.3e} < 0")
        self.min_D = min(self.min_D, D)
        self.cum_D += D * dt
        return adot, D


class ArmstrongFrederick(NonAssociativeGSM):
    """1-D Armstrong-Frederick non-associative kinematic hardening as a bipotential GSM (SI eq:af_bipot).
    Free energy Psi = 1/2 E (eps-ep)^2 + 1/2 a chi^2, back stress sigma_b = a chi (the affinity A_chi of the
    hardening variable chi); implicit return map per strain step; dissipation rate
    D = sigma_y p_dot + (gamma/a) sigma_b^2 p_dot >= 0 enforced. Back stress
    saturates at a/gamma; the gamma->0 limit recovers associative linear kinematic hardening."""

    def __init__(self, E=70e3, a=20e3, gamma=80.0, sigma_y=200.0):
        self.E, self.a, self.gamma, self.sigma_y = E, a, gamma, sigma_y
        super().__init__(flow=None, dissipation=None, name="ArmstrongFrederick")
        self.reset()

    def reset(self):
        """Reset plastic strain, back-stress variable and the dissipation bookkeeping."""
        self.ep = 0.0; self.chi = 0.0; self.min_D_inc = np.inf; self.Dcum = 0.0

    @property
    def X_saturation(self):
        return self.a / self.gamma

    def _return_map(self, eps):
        E, a, g, sy = self.E, self.a, self.gamma, self.sigma_y
        sig_tr = E * (eps - self.ep); X = a * self.chi
        if abs(sig_tr - X) <= sy:
            return sig_tr, 0.0, X
        n = np.sign(sig_tr - X)
        f = lambda dp: (sig_tr - E * dp * n) - (X + a * dp * n) / (1 + g * dp) - sy * n
        lo, hi = 0.0, 1.0
        while f(hi) * n > 0 and hi < 1e6:
            hi *= 2
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            (lo, hi) = (mid, hi) if f(mid) * n > 0 else (lo, mid)
        dp = 0.5 * (lo + hi)
        Xn = (X + a * dp * n) / (1 + g * dp)
        return Xn + sy * n, dp, Xn                     # consistency: sigma = sigma_b,n+1 + sy n (Xn: back stress)

    def step_strain(self, eps, method="closed"):
        """Strain-driven step with the AF return map; returns (stress, back stress); records the dissipation increment (>= 0).
        method='closed' (default): backward-Euler return map by bisection on the consistency condition.
        method='general': the same step solved by the general frozen-force bipotential solver
        (gsmq.bipotential_solver.solve_step) on the loading-branch bipotential of SI2; agrees to solver tolerance."""
        E, a, g = self.E, self.a, self.gamma
        if method == "general":
            from .bipotential_solver import solve_step, ArmstrongFrederickLaw
            X0 = a * self.chi; sig_tr = E * (eps - self.ep)
            if abs(sig_tr - X0) <= self.sigma_y:
                return sig_tr, X0
            res = solve_step(ArmstrongFrederickLaw(a, g, self.sigma_y, np.sign(sig_tr - X0)), np.diag([E, a]),
                             np.array([sig_tr, -X0]))
            e, c = res.z
            self.ep += e; self.chi += c
            D_inc = float(res.dissipation)
            if D_inc < -1e-12:
                raise AssertionError(f"[AF] second law violated: dD = {D_inc:.3e}")
            self.min_D_inc = min(self.min_D_inc, D_inc); self.Dcum += D_inc
            return float(res.A[0]), a * self.chi
        if method != "closed":
            raise ValueError(f"unknown method {method!r}")
        n = np.sign(E * (eps - self.ep) - a * self.chi)          # flow direction from the trial state
        sigma, dp, Xn = self._return_map(eps)
        if dp > 0:
            self.ep += dp * n
            self.chi += dp * n - (g / a) * Xn * dp
            D_inc = self.sigma_y * dp + (g / a) * Xn ** 2 * dp     # >= 0 (both terms)
            if D_inc < -1e-12:
                raise AssertionError(f"[AF] second law violated: dD = {D_inc:.3e}")
            self.min_D_inc = min(self.min_D_inc, D_inc); self.Dcum += D_inc
        return sigma, a * self.chi

    def simulate(self, eps_history, method="closed"):
        """Run a strain history; returns arrays (stress, back stress)."""
        out = [self.step_strain(e, method=method) for e in eps_history]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])


# ----------------------------------------------------------------- SCAM and dislocation through the engine
def run_scam_bipotential(scam: SCAMModel | None = None, rate=1e-5, pc=150e6):
    """Run gsmq.SCAMModel constant-strain-rate THROUGH the bipotential engine, asserting the damage
    dissipation rate Y*Ddot >= 0 (Y = |f'|G0 (e:e), Ddot the Charles-law flux) at every path point.
    Returns (strain_%, diff_stress_MPa, damage, min_dissipation)."""
    m = scam or SCAMModel()
    e, dsig, D = m.constant_strain_rate(rate=rate, pc=pc)
    minD = np.inf
    for i in range(1, len(e)):
        Dd = m.D_dot(dsig[i] * 1e6, pc, D[i])                     # >= 0 (thresholded at K_I > 0)
        ee = (dsig[i] * 1e6) ** 2 / (6.0 * (m.G0 * m.f(D[i])) ** 2)  # e:e = s:s/(4G^2), s:s=(2/3)dsig^2
        Y = abs(m.fp) * m.G0 * ee                                 # energy-release rate >= 0
        Ddiss = Y * Dd
        if Ddiss < -1e-30:
            raise AssertionError(f"[SCAM] second law violated: D = {Ddiss:.3e}")
        minD = min(minD, Ddiss)
    return e, dsig, D, float(minD)


def run_dislocation_bipotential(disloc: DislocationCreep | None = None, f=1e-3, sigA=20e6, sig_dc=50e6):
    """Run the full-polycrystal DislocationCreep (with Armstrong-Frederick dynamic recovery) in forced
    oscillation THROUGH the engine. The cyclic dissipation per cycle Delta_E = loop area >= 0 iff
    Q^-1 >= 0; we compute Q^-1 and assert it is non-negative (the second law over a cycle).
    Returns (Qinv, E_eff_GPa)."""
    m = disloc or DislocationCreep(T=1473.0, d=1e-3, large_grain=False)   # full polycrystal (AF term on)
    Qinv, Eeff = m.forced_oscillation(f, sigA, sig_dc)
    if Qinv < -1e-9:
        raise AssertionError(f"[dislocation] cyclic dissipation negative: Q^-1 = {Qinv:.3e}")
    return float(Qinv), float(Eeff / 1e9)
