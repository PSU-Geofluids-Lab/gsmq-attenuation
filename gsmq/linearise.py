"""
gsmq.linearise: exact small-amplitude tangent of a nonlinear internal-variable GSM, derived
AUTOMATICALLY from its potentials (no hand-derived tangent formulas).

A nonlinear model under stress control is specified by symbolic (sympy) expressions for
    eps_p_dot = f(sigma, x),        x_dot = g(sigma, x)          (x: internal state vector),
which the model itself obtains by differentiating its potentials (e.g. f = d Phi*_glide / d sigma,
recovery = d Phi*_rec / d x, with Phi* the dual dissipation potentials). About a steady state g(sigma0, x0) = 0
the linearised response to a stress increment s is
    J(w) = 1/E_U + [f_s + f_x (i w I - g_x)^-1 g_s] / (i w).
Diagonalising g_x = V diag(-lam_n) V^-1 (lam_n > 0 for a stable steady state) and writing
f_x (i w I - g_x)^-1 g_s = sum_n r_n / (i w + lam_n) gives, by partial fractions,
    J(w) = 1/E_U + sum_n dJ_n / (1 + i w tau_n) + 1/(i w eta),
    tau_n = 1/lam_n,   dJ_n = -r_n / lam_n^2,   1/eta = f_s + sum_n r_n / lam_n = f_s - f_x g_x^-1 g_s,
a generalized Burgers chain, returned as an exact GSM (GSMModel.from_retardation). The Jacobian
is computed by sympy differentiation and evaluated in `dps`-digit arithmetic (mpmath), because
1/eta is a small difference of large terms at low bias (for the dislocation model f_rho ~ -f_sigma
to ~5 digits); in 40-digit arithmetic that cancellation costs nothing.
"""
from __future__ import annotations

import mpmath as mp
import numpy as np
import sympy as sp


class SymbolicRateModel:
    """Nonlinear stress-controlled rate model built from sympy expressions.

    Parameters
    ----------
    sigma : sympy.Symbol           applied stress
    x     : list[sympy.Symbol]     internal state variables
    f     : sympy.Expr             plastic strain rate f(sigma, x)
    g     : list[sympy.Expr]       state rates g(sigma, x)
    E_U   : float                  unrelaxed (elastic) modulus
    dps   : int                    working precision (decimal digits) for steady state and Jacobian
    """

    def __init__(self, sigma, x, f, g, E_U: float, dps: int = 40, name: str = "nonlinear GSM"):
        self.sigma, self.x = sigma, list(x)
        self.f, self.g = sp.sympify(f), [sp.sympify(gi) for gi in g]
        self.E_U, self.dps, self.name = float(E_U), int(dps), name
        v = [sigma] + self.x
        grads = [self.f.diff(sigma)] + [self.f.diff(xi) for xi in self.x]
        jac = [[gi.diff(sigma)] + [gi.diff(xj) for xj in self.x] for gi in self.g]
        self._f = sp.lambdify(v, self.f, "mpmath")
        self._g = [sp.lambdify(v, gi, "mpmath") for gi in self.g]
        self._df = [sp.lambdify(v, e, "mpmath") for e in grads]
        self._dg = [[sp.lambdify(v, e, "mpmath") for e in row] for row in jac]

    def tangent_viscosity(self, sigma0: float):
        """Stateless case (no internal x): the tangent is a Maxwell dashpot with 1/eta = f_sigma(sigma0)."""
        with mp.workdps(self.dps):
            return float(1 / self._df[0](mp.mpf(sigma0)))

    def steady_state(self, sigma0: float, x_guess):
        """Solve g(sigma0, x) = 0 by Newton iteration at `dps` digits from `x_guess`."""
        with mp.workdps(self.dps):
            s0 = mp.mpf(sigma0)
            fun = [lambda *xs, gi=gi: gi(s0, *xs) for gi in self._g]
            xg = [mp.mpf(float(v)) for v in np.atleast_1d(x_guess)]
            sol = mp.findroot(fun if len(fun) > 1 else fun[0], xg if len(xg) > 1 else xg[0])
            return [sol] if len(self.x) == 1 else list(sol)

    def linearise(self, sigma0: float, x_guess):
        """Partial-fraction data of the exact tangent about the steady state at sigma0, WITHOUT requiring it to be a
        GSM: returns info = dict(x_ss, f_ss, jacobian parts, lam, dJ, tau, eta, inv_eta). A retardation strength dJ_n
        may be negative when the state coupling is non-associative (e.g. a weakening mode); `compliance` evaluates
        the exact J(w) from info in that case too. Raises only if the steady state is unstable or has complex rates."""
        with mp.workdps(self.dps):
            xs = self.steady_state(sigma0, x_guess)
            args = [mp.mpf(sigma0)] + xs
            fs = self._df[0](*args)
            fx = mp.matrix([[d(*args) for d in self._df[1:]]])                   # 1 x n
            gs = mp.matrix([[row[0](*args)] for row in self._dg])                # n x 1
            gx = mp.matrix([[d(*args) for d in row[1:]] for row in self._dg])    # n x n
            ev, V = mp.eig(gx)
            lam = [-e for e in ev]
            if any(mp.im(l) != 0 or mp.re(l) <= 0 for l in lam):
                raise ValueError(f"steady state not stable/real: rates {lam}")
            Vi = mp.inverse(V)
            left, right = fx * V, Vi * gs
            r = [left[0, n] * right[n, 0] for n in range(len(lam))]
            inv_eta = fs + sum(r[n] / lam[n] for n in range(len(lam)))
            dJ = [-r[n] / lam[n] ** 2 for n in range(len(lam))]
            tau = [1 / lam[n] for n in range(len(lam))]
            order = sorted(range(len(lam)), key=lambda n: float(mp.re(tau[n])))
            ie = float(mp.re(inv_eta))
            info = dict(x_ss=[float(v) for v in xs], f_ss=float(self._f(*args)), f_sigma=float(fs),
                        f_x=[float(fx[0, j]) for j in range(fx.cols)],
                        g_sigma=[float(gs[i, 0]) for i in range(gs.rows)],
                        g_x=[[float(gx[i, j]) for j in range(gx.cols)] for i in range(gx.rows)],
                        lam=[float(mp.re(lam[n])) for n in order], dJ=[float(mp.re(dJ[n])) for n in order],
                        tau=[float(mp.re(tau[n])) for n in order], inv_eta=ie,
                        eta=(1.0 / ie if ie > 0 else np.inf))
        return info

    def compliance(self, info, omega):
        """Exact tangent compliance J(w) = 1/E_U + sum_n dJ_n/(1 + i w tau_n) + inv_eta/(i w) from `linearise` info
        (valid for any sign of dJ_n)."""
        w = np.atleast_1d(np.asarray(omega, float))
        J = np.full(w.shape, 1.0 / self.E_U, complex) + info["inv_eta"] / (1j * w)
        for d, t in zip(info["dJ"], info["tau"]):
            J = J + d / (1 + 1j * w * t)
        return J

    def tangent(self, sigma0: float, x_guess, name: str | None = None):
        """Exact tangent GSM (generalized Burgers chain) about the steady state at sigma0.
        Returns (GSMModel, info) with info = dict(x_ss, f_ss, jacobian parts, lam, dJ, eta).
        Raises if a retardation strength is negative (not a linear GSM; use `linearise` + `compliance`)."""
        from .core import GSMModel
        info = self.linearise(sigma0, x_guess)
        dJ_f, tau_f, ie = info["dJ"], info["tau"], info["inv_eta"]
        if any(d <= 0 for d in dJ_f) or ie < 0:
            raise ValueError(f"tangent is not a linear GSM chain (dJ={dJ_f}, 1/eta={ie:.3e}); see linearise()")
        m = GSMModel.from_retardation(1.0 / self.E_U, dJ_f, tau_f, eta_ss=info["eta"],
                                      name=name or f"tangent of {self.name} (bias {sigma0/1e6:.3g} MPa)")
        return m, info
