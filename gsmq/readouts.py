"""
gsmq.readouts: response functions of ONE GSM object (K, H, B, C_u).

Every function here takes a `GSMModel` (or its complex modulus) and returns a quantity that some
community measures: a laboratory stress-strain record, a hysteresis loop and its energy budget, a
complex viscosity, a tidal Love number. Nothing is re-fitted; each response function is computed from the
same potentials

    Psi(eps, a) = 1/2 C_u eps^2 + eps B^T a + 1/2 a^T K a        (free energy)
    Phi(adot)   = 1/2 adot^T H adot                              (dissipation potential)
    sigma = C_u eps + B^T a,        H adot + K a = -B eps        (state law, evolution law)

Sign/phase convention (docs/notation.md): harmonic fields are Re[X e^{+i w t}], so
    M*(w) = M' + i M'',  M'' >= 0,   sigma(t) = eps0 (M' cos wt - M'' sin wt)  for eps = eps0 cos wt,
i.e. stress LEADS strain by the loss angle delta, tan(delta) = M''/M' = Q^-1.

Energy convention used for Q (stated precisely, because Q^-1 = dW/(2 pi W) is only exact for one
choice of W):
    dW   = oint sigma d eps = pi M'' eps0^2                     (work dissipated per cycle)
    W    = 2 <Psi>_cycle = 1/2 M' eps0^2                        (twice the cycle-mean free energy)
    =>  dW / (2 pi W) = M''/M' = Q^-1                           EXACTLY, for any GSM.
Proof: with a = -(iwH + K)^-1 B eps0, a^H K a + i w a^H H a = -eps0 a^H B, so
<Psi> = 1/4 (C_u eps0^2 + 2 eps0 Re(B^T a) + a^H K a) = 1/4 (C_u eps0^2 - a^H K a) = 1/4 M' eps0^2.
(The PEAK free energy over the cycle is NOT 1/2 M' eps0^2 in general; `hysteresis_loop` returns it
so the difference can be shown.) Also dW = oint adot^T H adot dt  (dissipation rate D = 2 Phi >= 0).
"""
from __future__ import annotations
from typing import Callable
import numpy as np
from scipy import integrate

__all__ = ["modulus_matrix_route", "stored_energy", "dissipation_rate", "hysteresis_loop",
           "complex_viscosity", "love_k2_homogeneous", "relaxation_modulus", "creep_compliance",
           "forward_strain_ode", "forward_stress_ode", "boltzmann_stress_spectral",
           "loss_integral_sum_rule", "G_NEWTON"]

G_NEWTON = 6.67430e-11                          # CODATA 2018 [m^3 kg^-1 s^-2]


# ----------------------------------------------------------------- frequency domain, matrix method
def _phasor_alpha(model, omega, eps0=1.0):
    """Internal-variable phasor a(w) = -(i w H + K)^-1 B eps0 (steady harmonic state)."""
    return -np.linalg.solve(1j * omega * model.H + model.K, model.B * eps0)


def modulus_matrix_route(model, omega):
    """M*(w) = C_u + B^T a(w)/eps0 from the matrices (K, H, B) directly (no spectrum). Independent of
    the spectral method `model.complex_modulus` (which uses tau_n, Delta_n); their agreement is a check."""
    omega = np.atleast_1d(np.asarray(omega, float))
    return np.array([model.C_u + model.B @ _phasor_alpha(model, w) for w in omega])


def complex_viscosity(model, omega):
    """eta*(w) = M*(w)/(i w). |eta*| -> eta_ss = sum Delta_n tau_n as w -> 0 for a fluid (C_r = 0) and
    -> C_u/w at high w. Returns complex array (e^{+i w t}: Re eta* = M''/w is the dynamic viscosity)."""
    omega = np.atleast_1d(np.asarray(omega, float))
    return model.complex_modulus(omega) / (1j * omega)


# ----------------------------------------------------------------- energies
def stored_energy(model, eps, alpha):
    """Psi = 1/2 C_u eps^2 + eps B^T a + 1/2 a^T K a, vectorised over time (eps: (nt,), alpha: (nt, N))."""
    eps = np.asarray(eps, float); alpha = np.atleast_2d(alpha)
    return (0.5 * model.C_u * eps ** 2 + eps * (alpha @ model.B)
            + 0.5 * np.einsum("ti,ij,tj->t", alpha, model.K, alpha))


def dissipation_rate(model, alpha_dot):
    """Dissipation rate D = adot^T H adot = 2 Phi(adot) >= 0 (second law), vectorised over time."""
    alpha_dot = np.atleast_2d(alpha_dot)
    return np.einsum("ti,ij,tj->t", alpha_dot, model.H, alpha_dot)


def hysteresis_loop(model, strain_amp, omega, n=720):
    """
    Steady harmonic cycle eps(t) = eps0 cos(w t), from the matrix phasor a(w) (no spectrum used).

    Returns dict with, over one period sampled at n uniform phases (endpoint excluded, so periodic
    rectangle sums are spectrally accurate):
      phase [0,1), t, eps, sigma, alpha (nt,N), psi (free energy), diss_rate (adot^T H adot),
      dW_loop    = oint sigma d eps (numerical loop area),
      dW_diss    = oint adot^T H adot dt (numerical dissipated energy),
      dW_theory  = pi M'' eps0^2,
      W          = 1/2 M' eps0^2  (= 2 <Psi>, see module docstring),
      W_mean2    = 2 <Psi> (numerical),  psi_max (peak free energy, NOT equal to W in general),
      Qinv_energy = dW_loop/(2 pi W),  Qinv_spectral = model.Qinv(w),  M (complex, matrix method).
    """
    omega = float(omega); eps0 = float(strain_amp)
    a = _phasor_alpha(model, omega, eps0)
    M = model.C_u + model.B @ a / eps0
    ph = np.arange(n) / n
    t = ph * 2 * np.pi / omega
    e = np.exp(1j * omega * t)
    eps = eps0 * np.cos(omega * t)
    epsdot = -eps0 * omega * np.sin(omega * t)
    alpha = np.real(a[None, :] * e[:, None])
    alphadot = np.real(1j * omega * a[None, :] * e[:, None])
    sigma = model.C_u * eps + alpha @ model.B
    psi = stored_energy(model, eps, alpha)
    dr = dissipation_rate(model, alphadot)
    T = 2 * np.pi / omega; dt = T / n
    dW_loop = float(np.sum(sigma * epsdot) * dt)
    dW_diss = float(np.sum(dr) * dt)
    W = 0.5 * M.real * eps0 ** 2
    return dict(phase=ph, t=t, eps=eps, sigma=sigma, alpha=alpha, psi=psi, diss_rate=dr,
                dW_loop=dW_loop, dW_diss=dW_diss, dW_theory=float(np.pi * M.imag * eps0 ** 2),
                W=float(W), W_mean2=float(2 * psi.mean()), psi_max=float(psi.max()),
                Qinv_energy=dW_loop / (2 * np.pi * W), Qinv_spectral=float(np.atleast_1d(model.Qinv(omega))[0]),
                M=M, omega=omega, eps0=eps0)


def loss_integral_sum_rule(model, lnw_min=None, lnw_max=None, n=20001):
    """Kramers-Kronig (loss-integral) sum rule  C_u - C_r = (2/pi) int M''(w) d ln w, evaluated
    numerically from the loss modulus alone. Returns (integral, sum Delta_n, relative residual)."""
    lt = np.log(model.tau_n)
    lo = -lt.max() - 25.0 if lnw_min is None else lnw_min
    hi = -lt.min() + 25.0 if lnw_max is None else lnw_max
    lnw = np.linspace(lo, hi, n)
    I = 2 / np.pi * integrate.simpson(model.M_double_prime(np.exp(lnw)), x=lnw)
    S = float(model.Delta_n.sum())
    return float(I), S, abs(I - S) / S


# ----------------------------------------------------------------- tidal Love number
def love_k2_homogeneous(model, omega, rho, radius, g=None):
    """
    Degree-2 potential Love number of a homogeneous, incompressible, self-gravitating sphere, with the
    correspondence principle (elastic mu -> M*(w)):
        k2(w) = (3/2) / (1 + 19 M*(w) / (2 rho g R)),    g = (4/3) pi G rho R if not given.
    `model` may be a GSMModel or a callable returning M*(w). Limits: M real -> elastic
    k2 = (3/2)/(1 + 19 mu/(2 rho g R)); M -> 0 (fluid) -> 3/2.
    Convention e^{+i w t}: M'' > 0 gives Im k2 < 0; the response lags the forcing by
        eps_lag = -arg k2 >= 0,   tidal Q_k = |k2| / (-Im k2) = 1/sin(eps_lag),
    and the tidal heating rate is proportional to -Im k2 (Tobie et al. 2025, eq. 10).
    Returns dict(k2, abs, lag_rad, minus_imag, Q_k, mu_eff = 19 |M|/(2 rho g R), g).
    """
    omega = np.atleast_1d(np.asarray(omega, float))
    M = model.complex_modulus(omega) if hasattr(model, "complex_modulus") else np.asarray(model(omega))
    if g is None:
        g = 4.0 / 3.0 * np.pi * G_NEWTON * rho * radius
    s = 19.0 / (2.0 * rho * g * radius)
    k2 = 1.5 / (1.0 + s * M)
    with np.errstate(divide="ignore"):
        Qk = np.abs(k2) / (-k2.imag)
    return dict(k2=k2, abs=np.abs(k2), lag_rad=-np.angle(k2), minus_imag=-k2.imag, Q_k=Qk,
                mu_eff=s * np.abs(M), g=float(g))


# ----------------------------------------------------------------- time domain, spectral method
def relaxation_modulus(model, t):
    """G(t) = C_r + sum Delta_n exp(-t/tau_n) (strain step, strain-controlled test)."""
    t = np.atleast_1d(np.asarray(t, float))
    return model.C_relax + np.exp(-t[:, None] / model.tau_n[None]) @ model.Delta_n


def creep_compliance(model, t):
    """J(t) = 1/C_u + sum dJ_n (1 - exp(-t/tau_ret_n)) + t/eta (stress step, stress-controlled test),
    from the retardation spectrum of the same object."""
    t = np.atleast_1d(np.asarray(t, float))
    tr, dJ, eta = model.retardation_spectrum()
    return 1 / model.C_u + (1 - np.exp(-t[:, None] / tr[None])) @ dJ + t / eta


def boltzmann_stress_spectral(model, t, eps):
    """Stress for an arbitrary strain history (eps(0)=0), sigma(t) = int_0^t G(t-s) deps(s), evaluated
    from the relaxation spectrum only, EXACTLY for piecewise-linear eps between samples:
        q_n(t_{k+1}) = e^{-h/tau_n} q_n(t_k) + tau_n (1 - e^{-h/tau_n}) (deps/dt)_k,
        sigma = C_r eps + sum Delta_n q_n."""
    t = np.asarray(t, float); eps = np.asarray(eps, float)
    tau, D = model.tau_n, model.Delta_n
    q = np.zeros_like(tau); out = np.empty_like(t); out[0] = model.C_relax * eps[0] + D @ q
    if eps[0] != 0:
        raise ValueError("history must start from eps(0) = 0")
    for k in range(len(t) - 1):
        h = t[k + 1] - t[k]; r = (eps[k + 1] - eps[k]) / h
        E = np.exp(-h / tau)
        q = E * q - tau * np.expm1(-h / tau) * r
        out[k + 1] = model.C_relax * eps[k + 1] + D @ q
    return out


# ----------------------------------------------------------------- time domain, ODE method ("forward model")
def _trbdf2(Hm, A, b, f, t):
    """Integrate Hm y' + A y = b f(t), y(0) = 0, on the given grid t with the L-stable, second-order
    TR-BDF2 scheme (gamma = 2 - sqrt 2; Bank et al. 1985). Deterministic, no adaptivity: accuracy is
    set by the grid and verified by grid refinement."""
    gam = 2.0 - np.sqrt(2.0)
    c1 = 1.0 / (gam * (2.0 - gam)); c2 = (1.0 - gam) ** 2 / (gam * (2.0 - gam)); c3 = (1.0 - gam) / (2.0 - gam)
    y = np.zeros(A.shape[0]); out = np.empty((len(t), y.size)); out[0] = y
    for k in range(len(t) - 1):
        h = t[k + 1] - t[k]; tn = t[k]
        fn, fg, f1 = f(tn), f(tn + gam * h), f(t[k + 1])
        yg = np.linalg.solve(Hm + 0.5 * gam * h * A, (Hm - 0.5 * gam * h * A) @ y + 0.5 * gam * h * b * (fn + fg))
        y = np.linalg.solve(Hm + c3 * h * A, Hm @ (c1 * yg - c2 * y) + c3 * h * b * f1)
        out[k + 1] = y
    return out


def forward_strain_ode(model, t, eps_fn: Callable):
    """Forward model under STRAIN control: time-step the evolution law H adot + K a = -B eps(t), a(0) = 0,
    directly from the matrices of the potentials (TR-BDF2 on the grid t, which must start at 0 and resolve
    the forcing); sigma = C_u eps + B^T a. Returns (sigma, alpha). Uses no spectrum, so agreement with the
    spectral response functions checks the chain potentials -> GEP -> (tau_n, Delta_n)."""
    t = np.asarray(t, float)
    if t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError("t must start at 0 and increase strictly")
    alpha = _trbdf2(model.H, model.K, -model.B, eps_fn, t)
    eps = np.array([eps_fn(s) for s in t])
    return model.C_u * eps + alpha @ model.B, alpha


def forward_stress_ode(model, t, sig_fn: Callable):
    """Forward model under STRESS control: H adot + (K - B B^T/C_u) a = -B sigma(t)/C_u, a(0) = 0;
    eps = (sigma - B^T a)/C_u. Returns (eps, alpha)."""
    t = np.asarray(t, float)
    if t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError("t must start at 0 and increase strictly")
    A = model.K - np.outer(model.B, model.B) / model.C_u
    alpha = _trbdf2(model.H, A, -model.B / model.C_u, sig_fn, t)
    sig = np.array([sig_fn(s) for s in t])
    return (sig - alpha @ model.B) / model.C_u, alpha
