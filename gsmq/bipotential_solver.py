"""
gsmq.bipotential_solver: a general solver for one time step of a bipotential (implicit standard) material.

The incremental problem
-----------------------
Over one step a rate-independent law has unknowns (z, X^d): the flux increment z (for example a plastic strain
increment) and the dissipative force X^d at the end of the step (the argument `A` in the code below). Free-energy
elasticity ties them together linearly,

        X^d = X^d_tr - M z                  (M symmetric positive definite, X^d_tr the "trial" force, `A_tr`),

and the law is the extremality of a bipotential b (de Saxce & Feng 1991), whose consequence used here is the
implicit normality  X^d in d_z b(z, X^d)  (docs: paper1/si2, Lemma 1). Substituting X^d = X^d_tr - M z gives

        0 in d_z b(z, X^d) + M z - X^d_tr .

The frozen-force iteration
--------------------------
Freeze the force in the second slot of b at X^d_k. Because b(., X^d_k) is convex the problem

        z_{k+1} = argmin_z  [ b(z, X^d_k) + 1/2 z.M z - X^d_tr.z ]

is a strictly convex minimisation with a unique solution (an ordinary associative problem). Set
X^d_{k+1} = X^d_tr - M z_{k+1} and repeat. A fixed point satisfies X^d in d_z b(z, X^d) with X^d = X^d_tr - M z,
that is the step. For separable b (associative law) X^d_k does not enter the minimisation and the iteration ends
after one pass. In general the map X^d_k -> X^d_{k+1} need not be a contraction; the iteration is damped
adaptively (the relaxation factor is halved whenever the residual stops decreasing). For the Drucker-Prager law
the contraction factor is known in closed form (see DruckerPragerLaw.contraction_factor).

What the solver does and does not promise
-----------------------------------------
* It never returns an unverified answer. On exit it evaluates the Fenchel-Young gap b(z, X^d) - <X^d, z> (which
  is zero on the law), checks that X^d is inside the elastic domain and that the dissipation <X^d, z> is
  non-negative, and reports `converged`. With strict=True (default) a failure raises BipotentialSolverError.
* The inner convex problem is solved EXACTLY by active-set enumeration ("kkt": Newton on each candidate active
  set, keep the one with feasible inactive constraints and non-negative multipliers) when the law supplies its
  linear flux constraints, by Nelder-Mead otherwise, or by a user-supplied callable; SLSQP is kept as an
  independent cross-check. Both built-in solvers are for LOW-dimensional flux
  (a handful of components). For larger problems supply `inner=`.
* It solves the incremental problem for a given trial force. It is not a time-stepping driver; the two drivers
  in the package are ArmstrongFrederick.step_strain(method="general") and DruckerPrager.step(method="general").
* A passing certificate (`certify=True`) tests optimality of the inner solution against random feasible
  perturbations. It is a screen, not a proof.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import minimize

__all__ = ["BipotentialLaw", "ArmstrongFrederickLaw", "DruckerPragerLaw", "SeparableLaw",
           "StepResult", "BipotentialSolverError", "solve_step", "optimality_gap"]

_TINY = 1e-300


class BipotentialSolverError(RuntimeError):
    """Raised by solve_step(strict=True) when the step is not solved and verified."""


# ------------------------------------------------------------------------------------------------ laws
class BipotentialLaw:
    """Interface of a law for the solver. Flux z and force A (the dissipative force X^d) are 1-D arrays; the power is
    A.z.

    A law is a bipotential split as  b(z, A) = I_elastic(A) + flux_part(z, A),  where I_elastic is the indicator of
    the elastic (admissible-force) domain and flux_part is the rest. Subclasses implement:

    flux_part(z, A)         value of b without the force-domain indicator; +inf outside the flux domain.
    force_ok(A, tol)        True if A is in the elastic domain (up to an absolute tolerance).
    project_force(A)        a nearby admissible force (used only to start and stabilise the iteration).
    flux_constraints(A)     optional (G, h): the linear flux domain {z : G z >= h}, enabling the SLSQP inner solver.
    flux_smooth(z, A)       optional finite extension of flux_part used inside the optimiser (default: flux_part).
    flux_grad(z, A)         optional gradient of flux_smooth.
    make_feasible(z, A)     optional map of a starting guess into the flux domain.
    """
    name = "law"

    def flux_part(self, z, A):
        raise NotImplementedError

    def force_ok(self, A, tol=0.0):
        raise NotImplementedError

    def project_force(self, A):
        return np.asarray(A, float)

    def flux_constraints(self, A):
        return None

    def strict_constraints(self):
        """Indices of flux constraints that are BARRIERS (the flux part is singular there, e.g. d^2/|e| at e = 0),
        so they are never treated as active. Default: none."""
        return ()

    def flux_smooth(self, z, A):
        return self.flux_part(z, A)

    def flux_grad(self, z, A):
        return None

    def make_feasible(self, z, A):
        return np.asarray(z, float)

    def b(self, z, A, tol=1e-9):
        """Full bipotential value (+inf if A is not in the elastic domain)."""
        return np.inf if not self.force_ok(A, tol) else float(self.flux_part(np.asarray(z, float), np.asarray(A, float)))


class SeparableLaw(BipotentialLaw):
    """Associative 1-D law with dissipation potential Phi(z) = sigma_y |z| on one branch (n z >= 0): perfect
    plasticity. b = I_{|A|<=sigma_y}(A) + sigma_y n z + I_{n z >= 0}(z). Used as the associative reference."""
    name = "separable perfect plasticity (1-D)"

    def __init__(self, sigma_y, n=1):
        self.sy, self.n = float(sigma_y), int(np.sign(n)) or 1

    def flux_part(self, z, A):
        zn = self.n * z[0]
        return np.inf if zn < 0 else self.sy * zn

    def force_ok(self, A, tol=0.0):
        return abs(A[0]) <= self.sy + tol

    def project_force(self, A):
        return np.clip(np.asarray(A, float), -self.sy, self.sy)

    def flux_constraints(self, A):
        return np.array([[float(self.n)]]), np.array([0.0])

    def flux_smooth(self, z, A):
        return self.sy * self.n * z[0]

    def flux_grad(self, z, A):
        return np.array([self.sy * self.n])


class ArmstrongFrederickLaw(BipotentialLaw):
    """One branch (sign n of the plastic rate) of the 1-D Armstrong-Frederick law as a bipotential
    (paper1/si2, eq. e:afb). Flux z = (e, c) = (Delta eps_p, Delta chi); force A = (sigma, -sigma_b), with the back
    stress sigma_b = a chi (local variable X);
        b = I_{|sigma - sigma_b| <= sigma_y} + sigma_y |e| + a/(2 gamma |e|) (e - c)^2 + gamma/(2 a) sigma_b^2 |e|,
        n e >= 0.
    Separately convex on the branch n e >= 0 (perspective function d^2/|e|); NOT across e = 0."""
    name = "Armstrong-Frederick branch"

    def __init__(self, a, gamma, sigma_y, n=1):
        if not (a > 0 and gamma > 0 and sigma_y > 0):
            raise ValueError("a, gamma and sigma_y must be positive")
        self.a, self.g, self.sy, self.n = float(a), float(gamma), float(sigma_y), int(np.sign(n)) or 1

    def _terms(self, z, A):
        e, c = z; X = -A[1]
        return e, c, X, self.n * e, e - c

    def flux_part(self, z, A):
        e, c, X, en, d = self._terms(z, A)
        if en < 0:
            return np.inf
        if en == 0:
            return 0.0 if c == 0 else np.inf
        return self.sy * en + self.a / (2 * self.g * en) * d * d + self.g / (2 * self.a) * X * X * en

    def flux_smooth(self, z, A):
        e, c, X, en, d = self._terms(z, A)
        en = max(en, 1e-14 * (abs(d) + abs(e) + 1e-30))                    # keeps the optimiser finite
        return self.sy * en + self.a / (2 * self.g * en) * d * d + self.g / (2 * self.a) * X * X * en

    def flux_grad(self, z, A):
        e, c, X, en, d = self._terms(z, A)
        en = max(en, 1e-14 * (abs(d) + abs(e) + 1e-30))
        de = self.n * (self.sy - self.a / (2 * self.g) * d * d / en ** 2 + self.g / (2 * self.a) * X * X) \
            + self.a / (self.g * en) * d
        dc = -self.a / (self.g * en) * d
        return np.array([de, dc])

    def force_ok(self, A, tol=0.0):
        return abs(A[0] + A[1]) <= self.sy + tol                            # Y = sigma - sigma_b = A0 + A1

    def project_force(self, A):
        A = np.asarray(A, float).copy()
        Y = A[0] + A[1]
        A[0] += np.clip(Y, -self.sy, self.sy) - Y
        return A

    def flux_constraints(self, A):
        return np.array([[float(self.n), 0.0]]), np.array([0.0])

    def strict_constraints(self):
        return (0,)                                     # n e > 0: the perspective term d^2/|e| is singular at e = 0

    def make_feasible(self, z, A):
        z = np.asarray(z, float).copy()
        z[0] = self.n * max(self.n * z[0], 1e-12 * (abs(z[0]) + abs(z[1]) + 1e-30))
        return z


class DruckerPragerLaw(BipotentialLaw):
    """The two-variable reduction of the non-associated Drucker-Prager bipotential (paper1/si2, eq. e:dp):
    flux z = (theta, eps_eq), force A = (p, tau),
        b = I_{tau <= k - a_f p}(A) + I_{theta >= a_g eps_eq}(z) + (k/a_f) theta + (a_f - a_g)(k/a_f - p) eps_eq.
    It is the tensor law of gsmq.bipotential.dp_bipotential restricted to flux along the stress deviator, which
    is where the Fenchel-Young gap vanishes (Cauchy-Schwarz)."""
    name = "Drucker-Prager (p, tau)"

    def __init__(self, k, a_f, a_g):
        if not (a_f > 0 and 0.0 <= a_g <= a_f and k >= 0):
            raise ValueError(f"need a_f > 0, 0 <= a_g <= a_f, k >= 0 (got k={k}, a_f={a_f}, a_g={a_g})")
        self.k, self.af, self.ag = float(k), float(a_f), float(a_g)

    @property
    def apex(self):
        return self.k / self.af

    def flux_part(self, z, A):
        th, ee = z; p = A[0]
        if ee < 0 or th < self.ag * ee:
            return np.inf
        return self.apex * th + (self.af - self.ag) * (self.apex - p) * ee

    def flux_smooth(self, z, A):
        th, ee = z; p = A[0]
        return self.apex * th + (self.af - self.ag) * (self.apex - p) * ee

    def flux_grad(self, z, A):
        return np.array([self.apex, (self.af - self.ag) * (self.apex - A[0])])

    def force_ok(self, A, tol=0.0):
        p, tau = A
        return tau >= -tol and tau <= self.k - self.af * p + tol

    def project_force(self, A):
        p = min(float(A[0]), self.apex)
        tau = float(np.clip(A[1], 0.0, max(self.k - self.af * p, 0.0)))
        return np.array([p, tau])

    def flux_constraints(self, A):
        return np.array([[1.0, -self.ag], [0.0, 1.0]]), np.zeros(2)

    def make_feasible(self, z, A):
        ee = max(float(z[1]), 0.0)
        return np.array([max(float(z[0]), self.ag * ee), ee])

    def contraction_factor(self, K, G):
        """Slope |d A_{k+1} / d A_k| of the undamped frozen-force map on the smooth (yield-surface) branch,
        rho = K a_g (a_f - a_g) / (G + K a_g^2)  (derived in paper1/si2, Section 7). The undamped iteration
        converges iff rho < 1, and for a_g = 0 or a_g = a_f it converges in one pass."""
        return K * self.ag * (self.af - self.ag) / (G + K * self.ag ** 2)


# ------------------------------------------------------------------------------------------------ result
@dataclass
class StepResult:
    """Outcome of solve_step. z: flux increment; A: force X^d at the end of the step; converged: verified solution;
    mode: 'elastic' (z = 0) or 'plastic'; iterations: outer frozen-force passes; residual: last ||A_{k+1}-A_k||
    (scaled); gap: Fenchel-Young gap b(z, A) - A.z (zero on the law); dissipation: A.z; omega: final relaxation;
    certificate: smallest decrease of the inner objective over random feasible perturbations (>= -tol if optimal);
    history: residual after each pass."""
    z: np.ndarray
    A: np.ndarray
    converged: bool
    mode: str
    iterations: int
    residual: float
    gap: float
    dissipation: float
    omega: float
    force_ok: bool
    inner: str
    certificate: float | None = None
    history: list = field(default_factory=list)


# ------------------------------------------------------------------------------------------------ inner solves
def _phi(law, M, A_tr, A_k):
    return lambda z: float(law.flux_smooth(z, A_k) + 0.5 * z @ M @ z - A_tr @ z)


def _grad_of(law, M, A_tr, A_k):
    """Gradient of the frozen objective phi (analytic if the law supplies it, central differences otherwise)."""
    def grad(z):
        g = law.flux_grad(z, A_k)
        if g is None:
            g = np.zeros(len(z)); h = 1e-7 * (np.linalg.norm(z) + 1e-30)
            for i in range(len(z)):
                d = np.zeros(len(z)); d[i] = h
                g[i] = (law.flux_smooth(z + d, A_k) - law.flux_smooth(z - d, A_k)) / (2 * h)
        return g + M @ z - A_tr
    return grad


def _reduced_newton(phi, grad, G, h, active, z, zs, gscale, strict=()):
    """Minimise the convex phi on the affine set {G_a z = h_a} (the active constraints) by damped Newton in the null
    space of G_a (Hessian by central differences of the exact gradient). Barrier constraints (`strict`) obey a
    fraction-to-boundary rule: a step may shrink their slack by at most a factor 10 (the flux part is singular at the
    boundary, and an unrestricted Newton step can land arbitrarily close to it). Returns (z, converged)."""
    n = len(z)
    Ga, ha = G[active], h[active]
    if active:
        za = z - np.linalg.pinv(Ga) @ (Ga @ z - ha)
        _, sv, vt = np.linalg.svd(Ga)
        N = vt[int(np.sum(sv > 1e-12 * sv.max())):].T
    else:
        za, N = z.copy(), np.eye(n)
    zz = za
    for _ in range(80):
        if N.shape[1] == 0:
            return zz, True
        gr = N.T @ grad(zz)
        if np.max(np.abs(gr)) <= 1e-14 * gscale:
            return zz, True
        hh = 1e-6 * zs
        Hr = np.empty((N.shape[1],) * 2)
        for j in range(N.shape[1]):
            dz = hh * N[:, j]
            Hr[:, j] = N.T @ (grad(zz + dz) - grad(zz - dz)) / (2 * hh)
        try:
            step = -np.linalg.solve(0.5 * (Hr + Hr.T), gr)
        except np.linalg.LinAlgError:
            return zz, False
        if np.linalg.norm(step) <= 1e-13 * zs and np.max(np.abs(gr)) <= 1e-9 * gscale:   # noise floor at the minimiser
            return zz + N @ step, True
        t, f0 = 1.0, phi(zz)
        tolf = 1e-13 * (abs(f0) + gscale * zs)                              # rounding floor of phi
        while t > 1e-8:
            zn = zz + N @ (t * step)
            ok_bar = True
            for i in strict:
                s_old, s_new = float(G[i] @ zz - h[i]), float(G[i] @ zn - h[i])
                ok_bar = ok_bar and s_new > 0 and (s_old <= 0 or s_new >= 0.1 * s_old)
            if ok_bar and np.all(np.isfinite(zn)) and phi(zn) <= f0 + tolf:
                break
            t *= 0.5
        else:
            return zz, False
        zz = zn
    return zz, False


def _inner_kkt(law, M, A_tr, A_k, z0, zs, fscale):
    """Exact solve of the frozen problem by ACTIVE-SET ENUMERATION: for a convex objective with m linear
    constraints G z >= h the minimiser is the unique candidate for which (i) Newton on the affine set of an active
    subset converges, (ii) the inactive constraints hold, (iii) the multipliers of the active ones are >= 0.
    Subsets are tried in order of size, so the unconstrained (interior) minimiser is tried first; at most 2^m subsets
    (m <= 3 in the laws of the package), each to machine precision: no penalty, no tolerance-limited NLP solver.
    Barrier constraints (law.strict_constraints) are never active. The caller verifies the result (solve_step)."""
    from itertools import combinations
    G, h = law.flux_constraints(A_k)
    m = len(h)
    phi = _phi(law, M, A_tr, A_k); grad = _grad_of(law, M, A_tr, A_k)
    gscale = float(np.max(np.abs(A_tr))) + _TINY
    strict = set(law.strict_constraints())
    for size in range(m + 1):
        for S in combinations([i for i in range(m) if i not in strict], size):
            act = list(S)
            zz, ok = _reduced_newton(phi, grad, G, h, act, z0, zs, gscale, strict=tuple(strict))
            if not ok:
                continue
            if strict and np.any(G[list(strict)] @ zz - h[list(strict)] <= 0.0):
                continue
            inact = [i for i in range(m) if i not in act]
            if inact and np.any(G[inact] @ zz - h[inact] < -1e-12 * zs):
                continue
            if act:
                lam, *_ = np.linalg.lstsq(G[act].T, grad(zz), rcond=None)
                if np.any(lam < -1e-11 * gscale):
                    continue
            return zz, True
    return z0, False


def _polish(law, M, A_tr, A_k, z, zs):
    """Polish an approximate minimiser (e.g. from SLSQP): treat constraints within 1e-6 zs as active and re-solve."""
    G, h = law.flux_constraints(A_k)
    phi = _phi(law, M, A_tr, A_k); grad = _grad_of(law, M, A_tr, A_k)
    gscale = float(np.max(np.abs(A_tr))) + _TINY
    strict = set(law.strict_constraints())
    act = [i for i in range(len(h)) if (G @ z - h)[i] <= 1e-6 * zs and i not in strict]
    return _reduced_newton(phi, grad, G, h, act, z, zs, gscale, strict=tuple(strict))


def _inner_slsqp(law, M, A_tr, A_k, z0, zs, fscale):
    cons = law.flux_constraints(A_k)
    G, h = cons
    phi = _phi(law, M, A_tr, A_k)

    def f(u):
        return fscale * phi(zs * u)

    def jac(u):
        g = law.flux_grad(zs * u, A_k)
        g = (M @ (zs * u) - A_tr) if g is None else g + M @ (zs * u) - A_tr
        return fscale * zs * g

    kw = dict(method="SLSQP", constraints=[{"type": "ineq", "fun": lambda u: (G @ (zs * u) - h) / zs,
                                            "jac": lambda u: G}], options=dict(ftol=1e-16, maxiter=800))
    if law.flux_grad(z0, A_k) is not None:
        kw["jac"] = jac
    res = minimize(f, z0 / zs, **kw)
    z = zs * res.x
    viol = float(np.max(np.maximum(h - G @ z, 0.0))) if len(h) else 0.0
    zp, okp = _polish(law, M, A_tr, A_k, z, zs)
    if okp and np.all(np.isfinite(zp)) and phi(zp) <= phi(z) + 1e-12 * abs(phi(z)):
        z, viol = zp, float(np.max(np.maximum(h - G @ zp, 0.0))) if len(h) else 0.0
        return z, bool(viol <= 1e-9 * zs)
    return z, bool(res.success and viol <= 1e-9 * zs)


def _inner_nelder_mead(law, M, A_tr, A_k, z0, zs, fscale):
    def f(u):
        z = zs * u
        v = law.flux_part(z, A_k)
        if not np.isfinite(v):
            return 1e6 + 1e6 * float(np.linalg.norm(u - z0 / zs))
        return fscale * (v + 0.5 * z @ M @ z - A_tr @ z)

    x = z0 / zs
    for _ in range(4):                                                     # restarts
        res = minimize(f, x, method="Nelder-Mead",
                       options=dict(xatol=1e-13, fatol=1e-18, maxiter=20000, maxfev=40000, adaptive=True))
        if np.allclose(res.x, x, rtol=0, atol=1e-13):
            break
        x = res.x
    return zs * res.x, bool(np.isfinite(res.fun) and res.fun < 1e5)


def optimality_gap(law, M, A_tr, A_k, z, n=300, seed=0, rel=1e-3):
    """Smallest value of  phi(z') - phi(z)  over n random admissible perturbations z' = z + h u, where
    phi(z) = flux_part(z, A_k) + 1/2 z.M z - A_tr.z. Convexity of phi makes a negative value (beyond rounding)
    proof that z is not the minimiser; a non-negative minimum is evidence, not proof, of optimality."""
    rng = np.random.default_rng(seed)
    quad = lambda w: 0.5 * w @ M @ w - A_tr @ w  # noqa: E731
    phi = lambda w: (law.flux_part(w, A_k) + quad(w)) if np.isfinite(law.flux_part(w, A_k)) else np.inf  # noqa: E731
    p0 = law.flux_smooth(z, A_k) + quad(z)                                  # reference on the boundary is fine
    zs = np.linalg.norm(z) + 1e-30
    worst = np.inf
    for _ in range(n):
        u = rng.standard_normal(len(z)); u /= np.linalg.norm(u)
        for h in (rel, 10 * rel, 0.1 * rel):
            p1 = phi(z + h * zs * u)
            if np.isfinite(p1):
                worst = min(worst, (p1 - p0) / (abs(p0) + zs * np.linalg.norm(A_tr) + _TINY))
    return float(worst)


# ------------------------------------------------------------------------------------------------ the solver
def solve_step(law: BipotentialLaw, M, A_tr, *, A0=None, inner="auto", relax=1.0, omega_min=1e-3, tol=1e-13, accelerate=True,
               maxit=400, strict=True, gap_tol=1e-8, force_tol=1e-8, second_law_tol=1e-10, certify=False):
    """Solve one incremental step of a bipotential law by the frozen-force iteration (module docstring).

    law      a BipotentialLaw;  M  SPD matrix (elastic stiffness in the flux variables);  A_tr  trial force.
    inner    'auto' (= 'kkt', exact active-set enumeration; with no constraints it is plain Newton), 'kkt',
             'slsqp' (SLSQP + Newton polish, an independent cross-check), 'nelder-mead' (slow derivative-free
             fallback for a NON-smooth flux part; not recommended), or a callable
             inner(law, M, A_tr, A_k, z0) -> z returning the minimiser of the frozen problem.
    relax    initial relaxation omega in (0, 1]; halved (down to omega_min) whenever the residual stops decreasing.
    accelerate  safeguarded Anderson(1) extrapolation of the outer iteration (never affects the stopping test,
             which is the residual of the actual map);
    tol      convergence tolerance on the scaled force change; gap_tol / force_tol / second_law_tol the verification
             tolerances (relative to the trial force scale).
    strict   raise BipotentialSolverError instead of returning an unverified result.
    Returns a StepResult."""
    M = np.atleast_2d(np.asarray(M, float)); A_tr = np.atleast_1d(np.asarray(A_tr, float))
    n = len(A_tr)
    if M.shape != (n, n):
        raise ValueError(f"M must be {n}x{n} to match A_tr (got {M.shape})")
    if not np.allclose(M, M.T, rtol=1e-12, atol=1e-14 * np.abs(M).max()) or np.linalg.eigvalsh(0.5 * (M + M.T)).min() <= 0:
        raise ValueError("M must be symmetric positive definite")
    if not (0 < relax <= 1):
        raise ValueError("relax must be in (0, 1]")
    Ascale = float(np.max(np.abs(A_tr))) + _TINY

    if law.force_ok(A_tr, 0.0):                                             # elastic step: z = 0 is extremal
        return StepResult(np.zeros(n), A_tr.copy(), True, "elastic", 0, 0.0, 0.0, 0.0, relax, True, "none", None, [])

    Minv = np.linalg.inv(M)
    A_k = law.project_force(A0 if A0 is not None else A_tr)
    zs = float(np.max(np.abs(Minv @ (A_tr - A_k)))) or float(np.max(np.abs(Minv @ A_tr))) or 1.0
    fscale = 1.0 / (Ascale * zs)
    z_prev = law.make_feasible(Minv @ (A_tr - A_k), A_k)
    method = inner
    if inner == "auto":
        method = "kkt"                                                       # exact for smooth flux part (constraints optional)

    omega, r_prev, hist, z, ok_inner = relax, np.inf, [], z_prev, True
    F_prev = f_prev = None; hold = 0
    for it in range(1, maxit + 1):
        z0 = law.make_feasible(z_prev, A_k)
        if callable(inner):
            z, ok_inner = np.asarray(inner(law, M, A_tr, A_k, z0), float), True
        elif method == "kkt":
            z, ok_inner = _inner_kkt(law, M, A_tr, A_k, z0, zs, fscale)
        elif method == "slsqp":
            z, ok_inner = _inner_slsqp(law, M, A_tr, A_k, z0, zs, fscale)
        elif method == "nelder-mead":
            z, ok_inner = _inner_nelder_mead(law, M, A_tr, A_k, z0, zs, fscale)
        else:
            raise ValueError(f"unknown inner solver {inner!r}")
        z_prev = z
        A_raw = A_tr - M @ z
        A_new = law.project_force(A_raw)
        r = float(np.max(np.abs(A_raw - A_k))) / Ascale                    # UNPROJECTED map residual: a fixed point of
        hist.append(r)                                                     # the projected map need not solve the step
        if r <= tol and ok_inner:
            A_k = A_new
            break
        if not ok_inner and method == "kkt":                                # exact solve failed: try the NLP solver
            z, ok_inner = _inner_slsqp(law, M, A_tr, A_k, z0, zs, fscale)
            z_prev = z
            A_raw = A_tr - M @ z
            A_new = law.project_force(A_raw)
            r = float(np.max(np.abs(A_raw - A_k))) / Ascale
            hist[-1] = r
            if r <= tol and ok_inner:
                A_k = A_new
                break
        if it >= 3 and r >= r_prev * (1 - 1e-3) and r > 50 * tol:            # not contracting: damp
            omega = max(0.5 * omega, omega_min)
            hold = 2                                                        # and pause the extrapolation
        r_prev = r
        f = A_new - A_k
        x_next = A_k + omega * f
        if accelerate and F_prev is not None and hold == 0:                # Anderson(1): x+ = F_k - g (F_k - F_{k-1})
            df = f - f_prev; den = float(df @ df)
            if den > 0:
                gam = float(f @ df) / den
                if abs(gam) < 10:
                    x_next = A_new - gam * (A_new - F_prev)
        hold = max(hold - 1, 0)
        F_prev, f_prev = A_new.copy(), f.copy()
        A_k = law.project_force(x_next)
    else:
        it = maxit

    A = A_tr - M @ z                                                        # unprojected end-of-step force
    fok = bool(law.force_ok(A, force_tol * Ascale))
    power = float(A @ z)
    cons = law.flux_constraints(A)
    in_domain = bool(np.all(cons[0] @ z - cons[1] >= -1e-9 * zs)) if cons is not None else np.isfinite(law.flux_part(z, A))
    fp = law.flux_smooth(z, A) if in_domain else np.inf                     # tolerant of rounding on the boundary
    gap = float(fp - power) if np.isfinite(fp) else np.inf
    conv = bool(hist and hist[-1] <= tol and ok_inner and fok and abs(gap) <= gap_tol * (Ascale * zs)
                and power >= -second_law_tol * Ascale * zs)
    cert = None
    if certify:
        cert = optimality_gap(law, M, A_tr, A_k, z)
    res = StepResult(z, A, conv, "plastic", it, hist[-1] if hist else np.inf, gap, power, omega, fok,
                     method if not callable(inner) else "callable", cert, hist)
    if strict and not conv:
        raise BipotentialSolverError(
            f"frozen-force iteration not verified after {it} passes: residual={res.residual:.2e}, gap={gap:.2e}, "
            f"force_ok={fok}, dissipation={power:.2e}, omega={omega:.3g}, inner_ok={ok_inner}")
    return res
