"""
gsmq.bulk_mechanisms: bulk (volumetric) relaxations missing from the Paper-2 prototypes
(survey 2026-09-24, findings 3-4). Each is a single-internal-variable GSM for the bulk modulus.

1. Melting-freezing (phase-change) relaxation near the solidus.
   Internal variable: departure of the melt fraction from equilibrium. A pressure step changes the
   equilibrium melt fraction by (d phi/d P)_T = -(d phi/d T)_P * (dT_s/dP) (Clapeyron slope), and the
   melt reaction changes volume by dv = (V_melt - V_solid)/V per unit melt fraction. Relaxed extra
   compliance  dJ = dv * |d phi/d P|_T ; retardation time tau_pc (reaction/diffusion kinetics):
       1/K*(w) = 1/K_U + dJ / (1 + i w tau_pc)
   Thermal regime (review round 2): a seismic wave is ADIABATIC at the reaction scale, so the melt
   reaction draws its latent heat L = T dS from the rock itself. With rho c_p dT = alpha T dP - rho L dphi
   and dphi = phi_T (dT - Gamma dP) (phi_T = (d phi/dT)_P, Gamma = dT_s/dP), the melt produced per unit
   pressure is the isothermal value times
       f_ad = (1 - alpha T/(rho c_p Gamma)) / (1 + phi_T L / c_p)            [adiabatic_factor()]
   (~0.3-0.5 for peridotite). The COMPLIANCE needs one more factor (final review 2026-11-27): the latent heat
   released on freezing warms the rock, whose thermal expansion offsets part of the contraction, so
       dJ_ad = f_ad * dv * phi_T * Gamma * (1 - alpha T dS/(dv c_p))          [latent_expansion_factor()]
   Derivation: per unit pressure, entropy  (c_p/T) dT - (alpha/rho) dP + dS dphi = 0, equilibrium dphi = phi_T (dT -
   Gamma dP), volume  dv/v = -dP/K_T + alpha dT + dv dphi. Relaxed minus unrelaxed (dphi = 0, dT = alpha T dP/(rho c_p))
   adiabatic compliance = phi_T Gamma f_ad (dv - alpha T dS/c_p). Under Clausius-Clapeyron (Gamma = dv/(rho dS)) both
   corrections equal eps_a = alpha T/(rho c_p Gamma) and dJ_ad = dv phi_T Gamma (1 - eps_a)^2/(1 + phi_T T dS/c_p).
   alpha is the VOLUMETRIC thermal expansivity. Millimetre lab samples at mHz equilibrate thermally -> ISOTHERMAL
   (thermal="isothermal"), which is the regime of Weidner & Li (2021)'s large low-frequency bulk
   softening. Mavko (1980) names the mechanism.
2. Intergranular thermoelastic relaxation: heat flow between grains of contrasting thermal
   expansion/compressibility. Strength bounded by the isothermal/adiabatic difference
       K_S - K_T = K^2 alpha_v^2 T / (rho c_p),   times a heterogeneity factor h in [0, 1]
   (a loose upper bound: for olivine alpha_v ~ 3e-5 /K it is ~5% of K, and the grain-contrast factor h
   is small for a monomineralic rock),
   corner frequency  f ~ D_th / (pi d^2)  (d grain size).  Single Debye (retardation) mode.
3. Complex melt moduli for inclusion models: Maxwell shear G_m*(w) = i w eta G_inf/(G_inf + i w eta)
   and structural bulk relaxation K_m*(w) = K_inf - (K_inf - K_0)/(1 + i w tau_K) (Dingwell & Webb 1989).
"""
from __future__ import annotations
import numpy as np
from .core import GSMModel

__all__ = ["adiabatic_factor", "latent_expansion_factor", "phase_change_bulk", "thermoelastic_bulk", "melt_shear_modulus", "melt_bulk_modulus"]


def adiabatic_factor(dphi_dT, clapeyron, T, alpha=3.0e-5, rho=3300.0, c_p=1200.0, dS=300.0):
    """Ratio of adiabatic to isothermal melt production per unit pressure (see module docstring).
    dS: entropy of melting [J/(kg K)] (300 for peridotite, Katz et al. 2003, Table 2); L = T dS."""
    L = T * dS
    return (1.0 - alpha * T / (rho * c_p * abs(clapeyron))) / (1.0 + abs(dphi_dT) * L / c_p)


def latent_expansion_factor(dv, T, alpha=3.0e-5, c_p=1200.0, dS=300.0):
    """1 - alpha T dS/(dv c_p): fraction of the volume change of the reaction left after the thermal expansion of the
    rock heated by the latent heat it releases (adiabatic case only; see module docstring)."""
    return 1.0 - alpha * T * dS / (abs(dv) * c_p)


def phase_change_bulk(K_U, dv, dphi_dT, clapeyron, tau_pc, thermal="adiabatic", T=1600.0,
                      alpha=3.0e-5, rho=3300.0, c_p=1200.0, dS=300.0, latent_heat_factor=None, fraction=1.0):
    """GSM (bulk modulus) for melting-freezing relaxation. dv: fractional volume change per unit melt
    fraction (~0.1 for peridotite); dphi_dT [1/K] near the solidus; clapeyron = dT_s/dP [K/Pa];
    tau_pc [s]. thermal: "adiabatic" (seismic waves; default) or "isothermal" (thermally equilibrated
    lab samples); adiabatic = adiabatic_factor x latent_expansion_factor. `latent_heat_factor` overrides the
    computed factor. `fraction` (x in [0, 1]) is the volume
    fraction of the rock that sits at its solidus: the relaxed extra compliance is x dJ (Paper 2, Figs 5b, 9).
    Returns a single-mode GSMModel; attributes dJ_phase (= dJ at x = 1), thermal_factor, solidus_fraction."""
    if latent_heat_factor is None:
        if thermal == "adiabatic":
            latent_heat_factor = (adiabatic_factor(dphi_dT, clapeyron, T, alpha, rho, c_p, dS)
                                  * latent_expansion_factor(dv, T, alpha, c_p, dS))
        elif thermal == "isothermal":
            latent_heat_factor = 1.0
        else:
            raise ValueError("thermal must be 'adiabatic' or 'isothermal'")
    if not 0.0 < latent_heat_factor <= 1.0:
        raise ValueError(f"thermal factor {latent_heat_factor:.3f} outside (0, 1]")
    dJ = latent_heat_factor * dv * abs(dphi_dT) * abs(clapeyron)
    if fraction < 0.0:
        raise ValueError(f"solidus fraction {fraction} is negative")
    m = GSMModel.from_retardation(1.0 / K_U, [fraction * float(dJ)], [tau_pc], name=f"PhaseChangeBulk({thermal})")
    m.dJ_phase, m.thermal_factor, m.solidus_fraction = float(dJ), float(latent_heat_factor), float(fraction)
    return m


def thermoelastic_bulk(K, alpha_v, T, rho, c_p, D_th, grain, heterogeneity=1.0):
    """GSM for intergranular thermoelastic bulk relaxation: strength h K^2 alpha_v^2 T/(rho c_p)
    (upper bound at h = 1), retardation time 1/(2 pi f_c) with f_c = D_th/(pi d^2)."""
    dK = heterogeneity * K ** 2 * alpha_v ** 2 * T / (rho * c_p)
    K_R = K - dK
    dJ = 1.0 / K_R - 1.0 / K
    tau = 1.0 / (2.0 * np.pi * D_th / (np.pi * grain ** 2))
    m = GSMModel.from_retardation(1.0 / K, [dJ], [tau], name="ThermoelasticBulk")
    m.dK_te = float(dK)
    return m


def melt_shear_modulus(omega, eta, G_inf=10e9):
    """Maxwell melt shear modulus G*(w) = i w eta G_inf/(G_inf + i w eta) (liquid at low f, solid-like at high f)."""
    w = np.atleast_1d(np.asarray(omega, float))
    return 1j * w * eta * G_inf / (G_inf + 1j * w * eta)


def melt_bulk_modulus(omega, K_0, K_inf, tau_K):
    """Structural bulk relaxation of melt K*(w) = K_inf - (K_inf - K_0)/(1 + i w tau_K) (Dingwell & Webb 1989)."""
    w = np.atleast_1d(np.asarray(omega, float))
    return K_inf - (K_inf - K_0) / (1.0 + 1j * w * tau_K)
