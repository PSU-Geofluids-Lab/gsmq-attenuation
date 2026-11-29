"""
gsmq.druckerprager: a complete strain-driven integrator for the NON-ASSOCIATED Drucker-Prager law written as a
bipotential (de Saxce & Feng 1991; Hjiaj, Fortin & de Saxce 2003), with the apex treated exactly.

Law (small strain, isotropic elasticity K, G, perfect plasticity; tension positive)
    sigma = s + p I,  p = tr(sigma)/3,  tau = sqrt(s:s/2)
    elastic domain   f = tau + a_f p - k <= 0            (cohesion k, friction coefficient a_f)
    plastic strain rate  eps_p_dot = e + (theta/3) I,  theta = tr(eps_p_dot),  eps_eq = sqrt(2 e:e)
    flow rule        e parallel to s,  theta = a_g eps_eq  (dilatancy a_g),  0 <= a_g <= a_f
                     (at the apex tau = 0 the flow is the fan  theta >= a_g eps_eq)
    bipotential      b = I_K(sigma) + I_{theta >= a_g eps_eq}(eps_p_dot) + (k/a_f) theta
                         + (a_f - a_g)(k/a_f - p) eps_eq            (gsmq.bipotential.dp_bipotential)
The law is associated iff a_g = a_f (then the tangent is symmetric).

Implicit (backward-Euler) step: exact, closed form
    With the trial stress from the elastic predictor (p_tr, tau_tr, f_tr = tau_tr + a_f p_tr - k), the extremality
    condition of b reduces, because e is parallel to s_tr (Cauchy-Schwarz equality) and elasticity acts on
    (theta, eps_eq) through diag(K, G), to
        smooth branch:   dlam = f_tr / H,  H = G + a_f a_g K,   eps_eq = dlam,  theta = a_g dlam,
                         p = p_tr - K a_g dlam,  tau = tau_tr - G dlam;             valid while  G dlam <= tau_tr
        apex branch:     tau = 0,  p = k/a_f,  e = dev(eps_e),  theta = (p_tr - k/a_f)/K;   otherwise
    and the two branches are equivalent to (p_tr - k/a_f)/K  vs  a_g tau_tr/G  (flux at the apex inside / outside
    the dilatancy cone). No iteration, no yield-function root finding, no special treatment of tau_tr = 0.
    The consistent (algorithmic) tangent is given in closed form (`tangent`), non-symmetric for a_g < a_f.

The same step can also be solved by the general frozen-force solver (`step(..., method="general")`,
gsmq.bipotential_solver); the two agree to solver tolerance and are cross-checked in the test-suite.
"""
from __future__ import annotations
import numpy as np
from .bipotential import dp_bipotential

__all__ = ["DruckerPrager"]

_I = np.eye(3)


def _sym(A):
    A = np.asarray(A, float)
    if A.shape != (3, 3):
        raise ValueError("strain must be a 3x3 tensor")
    if not np.allclose(A, A.T, rtol=1e-12, atol=1e-14 * (np.abs(A).max() + 1e-300)):
        raise ValueError("strain tensor must be symmetric")
    return 0.5 * (A + A.T)


def _tau(s):
    return float(np.sqrt(0.5 * np.tensordot(s, s)))


class DruckerPrager:
    """Non-associated Drucker-Prager plasticity (perfectly plastic, isotropic elasticity) as a bipotential material.

    K, G     bulk and shear modulus (> 0), same units as the stress
    k        cohesion (>= 0):  yield  tau + a_f p - k = 0;  apex at p = k/a_f
    a_f      friction coefficient (> 0)
    a_g      dilatancy coefficient, 0 <= a_g <= a_f  (a_g = a_f: associated flow)

    State: total strain `eps`, plastic strain `eps_p`, stress `sigma`, cumulative dissipated energy `W_d`, the
    smallest dissipation increment `min_dW`, and `mode` ('elastic', 'smooth' or 'apex') of the last step."""

    def __init__(self, K, G, k, a_f, a_g):
        if not (K > 0 and G > 0):
            raise ValueError(f"K and G must be positive (got K={K}, G={G})")
        if not (a_f > 0 and 0.0 <= a_g <= a_f):
            raise ValueError(f"need a_f > 0 and 0 <= a_g <= a_f (got a_f={a_f}, a_g={a_g}); "
                             "a_g > a_f breaks the flux convexity of the bipotential")
        if not k >= 0:
            raise ValueError(f"cohesion must be non-negative (got {k})")
        self.K, self.G, self.k, self.af, self.ag = float(K), float(G), float(k), float(a_f), float(a_g)
        self.H = self.G + self.af * self.ag * self.K
        self.reset()

    # ------------------------------------------------------------------ elasticity
    @property
    def apex(self):
        """Mean stress at the apex of the cone, k / a_f."""
        return self.k / self.af

    def stiffness(self):
        """Elastic stiffness C_ijkl = K d_ij d_kl + 2 G (I_sym - d_ij d_kl / 3) as a 3x3x3x3 array."""
        d = _I
        Isym = 0.5 * (np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,jk->ijkl", d, d))
        return self.K * np.einsum("ij,kl->ijkl", d, d) + 2 * self.G * (Isym - np.einsum("ij,kl->ijkl", d, d) / 3.0)

    def stress_from_elastic_strain(self, ee):
        """sigma = K tr(e_e) I + 2 G dev(e_e)."""
        th = np.trace(ee)
        return self.K * th * _I + 2 * self.G * (ee - th / 3.0 * _I)

    def yield_function(self, sigma):
        """f = tau + a_f p - k (<= 0 inside the elastic domain)."""
        sigma = np.asarray(sigma, float); p = np.trace(sigma) / 3.0
        return _tau(sigma - p * _I) + self.af * p - self.k

    # ------------------------------------------------------------------ state
    def reset(self):
        """Zero strain, plastic strain and stress; reset the dissipation bookkeeping."""
        self.eps = np.zeros((3, 3)); self.eps_p = np.zeros((3, 3)); self.sigma = np.zeros((3, 3))
        self.W_d = 0.0; self.min_dW = np.inf; self.mode = "elastic"
        self.n_apex = 0; self.n_smooth = 0

    # ------------------------------------------------------------------ the closed-form return map
    def return_map(self, eps_new, eps_p=None, method="closed"):
        """Backward-Euler update for total strain `eps_new` from plastic strain `eps_p` (default: current).
        Returns a dict: sigma, deps_p, mode, dW (= sigma:deps_p), bipotential (= b(deps_p, sigma)), and for
        method='general' the solver StepResult. Does not change the state."""
        if method not in ("closed", "general"):
            raise ValueError(f"unknown method {method!r}")
        eps_new = _sym(eps_new)
        ep0 = self.eps_p if eps_p is None else _sym(eps_p)
        ee = eps_new - ep0
        th = float(np.trace(ee)); ed = ee - th / 3.0 * _I
        p_tr = self.K * th; s_tr = 2 * self.G * ed; tau_tr = _tau(s_tr)
        f_tr = tau_tr + self.af * p_tr - self.k
        info = None
        if f_tr <= 0.0:
            mode, deps = "elastic", np.zeros((3, 3))
        elif method == "closed":
            dlam = f_tr / self.H
            if self.G * dlam <= tau_tr:                                     # smooth branch
                n_s = s_tr / (2 * tau_tr)
                deps = dlam * (n_s + self.ag / 3.0 * _I); mode = "smooth"
            else:                                                            # apex branch
                deps = ed + (p_tr - self.apex) / self.K / 3.0 * _I; mode = "apex"
        elif method == "general":
            from .bipotential_solver import solve_step, DruckerPragerLaw
            info = solve_step(DruckerPragerLaw(self.k, self.af, self.ag), np.diag([self.K, self.G]),
                              np.array([p_tr, tau_tr]))
            theta, eeq = info.z
            n_s = s_tr / (2 * tau_tr) if tau_tr > 0 else np.zeros((3, 3))
            deps = eeq * n_s + theta / 3.0 * _I
            mode = info.mode if info.mode == "elastic" else ("apex" if info.A[1] <= 1e-9 * (abs(tau_tr) + 1e-300) else "smooth")
        else:
            raise ValueError(f"unknown method {method!r}")
        sigma = self.stress_from_elastic_strain(ee - deps)
        dW = float(np.tensordot(sigma, deps))
        bip = float(dp_bipotential(deps, sigma, self.k, self.af, self.ag, tol=1e-9 * (1.0 + self.k + np.abs(sigma).max()))) if mode != "elastic" else 0.0
        return dict(sigma=sigma, deps_p=deps, mode=mode, dW=dW, bipotential=bip, solver=info)

    def _guard(self, dW, scale):
        if dW < -1e-10 * (scale + 1e-300):
            raise AssertionError(f"[DruckerPrager] second law violated: dW = {dW:.3e} < 0")

    def step(self, eps_new, method="closed"):
        """Advance the state to total strain `eps_new` (3x3 symmetric); returns the stress. Raises if the dissipation
        increment is negative (second law)."""
        r = self.return_map(eps_new, method=method)
        self._guard(r["dW"], np.abs(r["sigma"]).max() * np.abs(r["deps_p"]).max())
        self.eps = _sym(eps_new); self.eps_p = self.eps_p + r["deps_p"]; self.sigma = r["sigma"]
        self.mode = r["mode"]
        if r["mode"] != "elastic":
            self.W_d += r["dW"]; self.min_dW = min(self.min_dW, r["dW"])
            self.n_apex += r["mode"] == "apex"; self.n_smooth += r["mode"] == "smooth"
        return self.sigma

    def simulate(self, eps_path, method="closed"):
        """Run a list/array of strain tensors (n,3,3); returns stresses (n,3,3)."""
        return np.array([self.step(e, method=method) for e in np.asarray(eps_path, float)])

    # ------------------------------------------------------------------ consistent tangent
    def tangent(self, eps_new, eps_p=None):
        """Consistent (algorithmic) tangent d sigma_{n+1} / d eps_{n+1} of the closed-form step at fixed plastic
        strain at the start of the step: C (elastic), 0 (apex: the stress is the apex and does not depend on the
        strain) or, on the smooth branch,
            C - (2 G^2 dlam / tau_tr)(I_dev - 2 n (x) n) - (2 G n + K a_g I) (x) (2 G n + K a_f I) / H,
        n = s_tr/(2 tau_tr). Non-symmetric (major symmetry lost) exactly when a_g < a_f. Returns (3,3,3,3)."""
        eps_new = _sym(eps_new); ep0 = self.eps_p if eps_p is None else _sym(eps_p)
        ee = eps_new - ep0
        th = float(np.trace(ee)); ed = ee - th / 3.0 * _I
        p_tr = self.K * th; s_tr = 2 * self.G * ed; tau_tr = _tau(s_tr)
        f_tr = tau_tr + self.af * p_tr - self.k
        C = self.stiffness()
        if f_tr <= 0.0:
            return C
        dlam = f_tr / self.H
        if self.G * dlam > tau_tr:
            return np.zeros((3, 3, 3, 3))
        n = s_tr / (2 * tau_tr)
        Isym = 0.5 * (np.einsum("ik,jl->ijkl", _I, _I) + np.einsum("il,jk->ijkl", _I, _I))
        Idev = Isym - np.einsum("ij,kl->ijkl", _I, _I) / 3.0
        a = 2 * self.G * n + self.K * self.ag * _I
        b = 2 * self.G * n + self.K * self.af * _I
        return (C - (2 * self.G ** 2 * dlam / tau_tr) * (Idev - 2 * np.einsum("ij,kl->ijkl", n, n))
                - np.einsum("ij,kl->ijkl", a, b) / self.H)

    # ------------------------------------------------------------------ drivers
    def drained_triaxial(self, confining, axial_strain_path, tol=1e-13, maxit=40):
        """Drained triaxial compression: axial stress sigma_a varies, lateral stress fixed at `confining`
        (tension positive, so compression is negative). `axial_strain_path` is the axial strain ADDED to the initial
        hydrostatic state (0 = hydrostatic, negative = compression). At each value the lateral strain is found by Newton
        iteration using the consistent tangent. Returns (axial_strain, lateral_strain, axial_stress, q = sigma_a -
        sigma_l, p, tr_eps_p, eps_eq_p) arrays, the strains being total strains."""
        self.reset()
        e0 = confining / (3 * self.K)
        self.eps = e0 * _I; self.sigma = confining * _I
        out = []; el = e0
        for ea in e0 + np.asarray(axial_strain_path, float):
            for _ in range(maxit):
                E = np.diag([ea, el, el])
                r = self.return_map(E)
                res = r["sigma"][1, 1] - confining
                if abs(res) <= tol * (abs(confining) + self.k + 1.0):
                    break
                C = self.tangent(E)
                J = C[1, 1, 1, 1] + C[1, 1, 2, 2]                            # d sigma_22 / d el (el enters eps_22 and eps_33)
                el -= res / J
            else:
                raise RuntimeError("drained triaxial: lateral-strain Newton did not converge")
            self.step(np.diag([ea, el, el]))
            s = self.sigma; p = np.trace(s) / 3.0
            ed = self.eps_p - np.trace(self.eps_p) / 3.0 * _I
            out.append((ea, el, s[0, 0], s[0, 0] - s[1, 1], p, np.trace(self.eps_p), float(np.sqrt(2 * np.tensordot(ed, ed)))))
        return tuple(np.array(c) for c in zip(*out))
