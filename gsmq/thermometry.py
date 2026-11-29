"""
gsmq.thermometry: seismic thermometry from one relaxation spectrum.

Velocity and attenuation are two response functions of the same complex modulus M(w): the anelastic velocity
reduction is fixed by the spectrum through Kramers-Kronig, so a V_S -> T conversion always contains a
Q model (usually an assumed one). This module makes that explicit:

  * phase velocity  V(w) = 1 / Re sqrt(rho / M(w))   (exact; no low-loss expansion)
  * anharmonic reference V_U = sqrt(G_U(T,P)/rho)
  * decomposition  dlnV/dT = (dlnV/dT)_anharmonic + (dlnV/dT)_anelastic
  * the classic low-loss correction  ln(V_U/V) ~ (1/2) cot(alpha pi/2) Q^-1  (power-law band;
    Minster & Anderson 1981 / Karato 1993 form) vs the exact spectral value
  * temperature inversion from V only, Q only, or joint (V, Q), marginalising grain size on a grid.

`material(T, P, d)` is any factory returning a GSMModel (default: OlivineJF10).
"""
from __future__ import annotations
from typing import Callable, Sequence
import numpy as np

from .vbr_reference import Gu_anharmonic

__all__ = ["density", "phase_velocity", "anharmonic_velocity", "dlnV_dT_decomposition",
           "lowloss_velocity_correction", "invert_temperature"]


def _default_material(T, P, d):
    from .materials import OlivineJF10
    return OlivineJF10(T=T, P=P, d=d, ntau=120)


def density(T, P, rho0=3300.0, alpha_th=3.0e-5, K_T=130e9, T0=300.0):
    """Simple thermal-expansion + compression density [kg/m^3] (first order; replace with a
    thermodynamic model for absolute work). Only its T-derivative enters dlnV/dT here."""
    return rho0 * (1.0 - alpha_th * (T - T0) + P / K_T)


def phase_velocity(model, f, rho):
    """Exact phase velocity from the complex modulus: V = 1/Re(sqrt(rho/M))."""
    M = model.complex_modulus(2 * np.pi * np.atleast_1d(np.asarray(f, float)))
    return 1.0 / np.real(np.sqrt(rho / M))


def anharmonic_velocity(T, P, rho=None):
    """Anharmonic (unrelaxed) shear velocity sqrt(G_U(T, P)/rho) [m/s]; rho from `density` if not given."""
    rho = density(T, P) if rho is None else rho
    return np.sqrt(Gu_anharmonic(T, P) / rho)


def dlnV_dT_decomposition(T, P, d, f, material: Callable = _default_material, dT=2.0):
    """Returns dict(total, anharmonic, anelastic, anelastic_fraction, Qinv) of dlnV_S/dT [1/K]."""
    def lnv(TT):
        m = material(TT, P, d)
        return np.log(phase_velocity(m, [f], density(TT, P))[0])
    tot = (lnv(T + dT) - lnv(T - dT)) / (2 * dT)
    anh = (np.log(anharmonic_velocity(T + dT, P)) - np.log(anharmonic_velocity(T - dT, P))) / (2 * dT)
    q = float(material(T, P, d).Qinv(2 * np.pi * np.array([f]))[0])
    return dict(total=float(tot), anharmonic=float(anh), anelastic=float(tot - anh),
                anelastic_fraction=float(1 - anh / tot), Qinv=q)


def lowloss_velocity_correction(T, P, d, f, alpha, material: Callable = _default_material):
    """Compare the exact anelastic velocity reduction ln(V_U/V) with the power-law low-loss form
    (1/2) cot(alpha pi/2) Q^-1. Returns (exact, lowloss)."""
    m = material(T, P, d)
    rho = density(T, P)
    V = phase_velocity(m, [f], rho)[0]
    VU = np.sqrt(m.C_u / rho)
    q = float(m.Qinv(2 * np.pi * np.array([f]))[0])
    return float(np.log(VU / V)), float(0.5 / np.tan(alpha * np.pi / 2) * q)


def invert_temperature(f, P, *, Vs_obs=None, sig_lnV=None, Qinv_obs=None, sig_lnQ=None,
                       T_grid: Sequence[float] = np.arange(1300.0, 1801.0, 5.0),
                       d_grid: Sequence[float] = np.logspace(-3, -1.5, 16),
                       material: Callable = _default_material):
    """Grid posterior for T with grain size marginalised (log-uniform prior on d_grid).
    Data: Vs_obs [m/s] with log-sd sig_lnV and/or Qinv_obs with log-sd sig_lnQ, at frequency f.
    Returns dict(T_grid, pT, T_mean, T_sd, loglik[d, T]). The posterior is gsmq.inversion.grid_posterior
    (normalize="marginal"); use it directly for d priors narrower than d_grid or for the ln d marginal."""
    if Vs_obs is None and Qinv_obs is None:
        raise ValueError("need Vs_obs and/or Qinv_obs")
    T_grid = np.asarray(T_grid, float); d_grid = np.asarray(d_grid, float)
    ll = np.zeros((d_grid.size, T_grid.size))
    for i, d in enumerate(d_grid):
        for j, T in enumerate(T_grid):
            m = material(T, P, d)
            if Vs_obs is not None:
                v = phase_velocity(m, [f], density(T, P))[0]
                ll[i, j] += -0.5 * ((np.log(v) - np.log(Vs_obs)) / sig_lnV) ** 2
            if Qinv_obs is not None:
                q = m.Qinv(2 * np.pi * np.array([f]))[0]
                ll[i, j] += -0.5 * ((np.log(q) - np.log(Qinv_obs)) / sig_lnQ) ** 2
    from .inversion import grid_posterior
    g = grid_posterior(ll, T_grid, d_grid, None, normalize="marginal")
    return dict(T_grid=T_grid, pT=g["pT"], T_mean=g["T_mean"], T_sd=g["T_sd"], loglik=ll, d_grid=d_grid)
