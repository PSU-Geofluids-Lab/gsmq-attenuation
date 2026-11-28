"""
gsmq.materials — geologically calibrated GSM materials (olivine, magmatic mush).

These reproduce the PAPER's documented parameterizations (SI §6, §8, §15), unlike the
legacy code (see CODE_AUDIT C-1, C-3). Olivine uses the tau^{+alpha} Andrade convention and
a band calibrated so Q^{-1}(1 Hz, T_ref) matches the laboratory anchor. Mush applies the
Takei-style melt scaling from SI eq:mush_Cu / eq:mush_Crelax / eq:mush_tau.
"""
from __future__ import annotations
import numpy as np
from .models import AndradeModel, _andrade_spectrum
from .core import GSMModel
from .scaling import arrhenius_shift, grainsize_shift

__all__ = ["OlivineModel", "OlivineJF10", "MushJF10", "MushModel", "BackstressModel", "OLIVINE_DEFAULTS"]

# Jackson & Faul (2010) olivine extended-Burgers calibrations, verbatim from the VBR calculator
# source (vbr-calc/vbr, Params_Anelastic.m). The two fits are each internally consistent; mixing
# alpha from one with E from the other is a calibration error. Default is the background-only fit.
#   bg_only : high-temperature background only  -> alpha=0.257, E=303 kJ/mol, m_a=1.19, G_UR=62.5 GPa
#   bg_peak : background + dissipation peak       -> alpha=0.274, E=360 kJ/mol, m_a=1.31, G_UR=66.5 GPa
JF10_FITS = {
    "bg_only": dict(alpha=0.257, Ea_R=303e3 / 8.314, m=1.19, G_UR=62.5e9, tau_max=2.2645e3),
    "bg_peak": dict(alpha=0.274, Ea_R=360e3 / 8.314, m=1.31, G_UR=66.5e9, tau_max=1.6219e3),
}

# Calibrated reference parameters (consistent with SI eq:olivine_params and the mush phi=0 limit).
# C_relax = 65 GPa  => relaxation strength C_u - C_relax = 15 GPa (NOT the legacy 75 GPa; see C-3).
# tau band is calibrated (one-off calibration, script not shipped) so Q^-1(1 Hz, 1273 K) ~ 0.0073.
# alpha/Ea_R/m default to the JF10 bg_only fit (E_a=303 kJ/mol => E_a/R=36444.6 K).
OLIVINE_DEFAULTS = dict(
    C_u=80e9, C_relax=65e9, alpha=0.257,
    tau_min=5.0e-3, tau_max=2.2645e3,     # calibrated for alpha=0.257: Q^-1(1Hz,1273K)=0.0073, slope -0.255
    N=300, T_ref=1273.0, d_ref=3.1e-3, Ea_R=303e3 / 8.314, m=1.19,  # JF10 bg_only (E_a=303 kJ/mol)
)


class OlivineModel(AndradeModel):
    """
    Olivine high-temperature background (Andrade, tau^{+alpha}). At construction the spectrum is
    defined at (T_ref, d_ref); temperature and grain size enter through a uniform tau shift
    applied in the Q^{-1} / modulus calls (time-temperature superposition), so a single
    reference spectrum serves all (T, d). Use `Qinv(omega)` for the scaled response.
    """
    def __init__(self, T: float = 1273.0, d: float = 3.1e-3, fit: str = "bg_only", **overrides):
        p = dict(OLIVINE_DEFAULTS)
        if fit not in JF10_FITS:
            raise ValueError(f"fit must be one of {list(JF10_FITS)}, got {fit!r}")
        p.update(JF10_FITS[fit])          # alpha, Ea_R, m, tau_max for the chosen JF10 fit
        p.update(overrides)
        self.fit = fit
        self.T, self.d = float(T), float(d)
        self.T_ref, self.d_ref = p["T_ref"], p["d_ref"]
        self.Ea_R, self.m = p["Ea_R"], p["m"]
        super().__init__(p["C_u"], p["C_relax"], p["alpha"],
                         p["tau_min"], p["tau_max"], p["N"])
        self.name = "Olivine"

    def tau_scale(self) -> float:
        """Combined Arrhenius * grain-size time-shift relative to (T_ref, d_ref)."""
        return (arrhenius_shift(self.T, self.T_ref, self.Ea_R)
                * grainsize_shift(self.d, self.d_ref, self.m))

    # override Qinv / moduli to apply the (T,d) shift via the core's tau_scale hook
    def Qinv(self, omega, tau_scale: float | None = None):
        """v1 Q^-1 with the (T, d) time shift applied (v1 model; comparison only)."""
        return super().Qinv(omega, tau_scale=self.tau_scale() if tau_scale is None else tau_scale)

    def complex_modulus(self, omega):
        """v1 complex modulus with the (T, d) time shift (v1 model; comparison only)."""
        return self._modulus(omega, tau_scale=self.tau_scale())

    def M_prime(self, omega):                       # T,d-scaled (CR-6): not the reference-T value
        """v1 storage modulus with the (T, d) time shift."""
        return np.real(self._modulus(omega, tau_scale=self.tau_scale()))

    def M_double_prime(self, omega):
        """v1 loss modulus with the (T, d) time shift."""
        return np.imag(self._modulus(omega, tau_scale=self.tau_scale()))


class OlivineJF10(GSMModel):
    """
    Broadband olivine: the full Jackson & Faul (2010) extended-Burgers calibration (VBRc
    `eburgers_psp`) as an exact GSM -- absorption band on [tau_L, tau_H] (10^-3..10^7 s at the
    reference state), optional log-normal high-T peak (bg_peak), and the steady-state Maxwell
    dashpot. Built with GSMModel.from_retardation (generalized Burgers chain), so it carries the
    relaxation spectrum, sum rule and time-domain response, and stays physical at tidal/GIA
    frequencies and high T (no truncated-band roll-over).

    State (T [K], P [Pa], d [m]) sets G_U (anharmonic, Isaak 1992 / Cammarano 2003 as in VBRc) and
    all times through VBRc's scaling (d/d_R)^m exp[(E/R)(1/T - 1/T_R)] exp[(V*/R)(P/T - P_R/T_R)],
    with separate grain exponents for the band (m_a) and the Maxwell time (m_v).
    Band weights use VBRc's quadrature (trapezoid in tau on a log grid of `ntau` nodes), so with
    ntau=500 the result matches the VBRc transcription to rounding.

    NOTE: v1's `OlivineModel` (truncated Andrade band calibrated to Q^-1(1 Hz,1273 K)=0.0073 at
    d_ref=3.1 mm) is ~10x too attenuating at mantle grain size -- that anchor corresponds to JF10
    at laboratory grain size (~3-13 um) -- and rolls over at low f / high T. Keep it only for the
    Andrade-prefactor illustration.
    """
    def __init__(self, T: float = 1573.0, P: float = 3.0e9, d: float = 3.0e-3,
                 fit: str = "bg_only", ntau: int = 200):
        from .vbr_reference import JF10, Gu_anharmonic, _arrhenius
        from scipy.integrate import trapezoid  # noqa: F401  (documentation of the quadrature)
        p = JF10[fit]
        self.T, self.P, self.d, self.fit = float(T), float(P), float(d), fit
        d_um = d * 1e6
        Gu = Gu_anharmonic(T, P); J_U = 1.0 / Gu
        LHP = _arrhenius(T, P, d_um, p, "m_a")
        tau_L, tau_H = p["Tau_LR"] * LHP, p["Tau_HR"] * LHP
        tau_M = p["Tau_MR"] * _arrhenius(T, P, d_um, p, "m_v")
        a = p["alf"]
        tau = np.logspace(np.log10(tau_L), np.log10(tau_H), ntau)
        wts = np.empty(ntau); dt = np.diff(tau)
        wts[0], wts[-1] = dt[0] / 2, dt[-1] / 2
        wts[1:-1] = (dt[:-1] + dt[1:]) / 2                     # trapezoid weights in tau
        D = a * tau ** (a - 1) / (tau_H ** a - tau_L ** a)       # retardation density per d tau
        dJ = J_U * p["DeltaB"] * D * wts
        if p["DeltaP"] > 0:
            tau_P, sig = p["Tau_PR"] * LHP, p["sig"]
            tp = np.logspace(np.log10(tau_P) - 6 * sig / np.log(10), np.log10(tau_P) + 6 * sig / np.log(10), 120)
            dlnp = np.log(tp[1] / tp[0])
            g = np.exp(-(np.log(tp / tau_P) / sig) ** 2 / 2) / (sig * np.sqrt(2 * np.pi))
            tau = np.concatenate([tau, tp]); dJ = np.concatenate([dJ, J_U * p["DeltaP"] * g * dlnp])
        eta_ss = tau_M / J_U                                    # Maxwell viscosity  eta = tau_M G_U
        m = GSMModel.from_retardation(J_U, dJ, tau, eta_ss, name=f"OlivineJF10({fit})")
        self.__dict__.update(m.__dict__)
        self.tau_L, self.tau_H, self.tau_M, self.G_U = tau_L, tau_H, tau_M, Gu


class MushJF10(GSMModel):
    """
    Partially molten olivine on the broadband JF10 backbone (replaces v1 MushModel for Paper 1).
    Two phenomenological melt effects, both explicit and easy to swap:
      (1) unrelaxed (poroelastic/contiguity) softening: every compliance of the JF10 Gibbs series is
          scaled by 1/(1 - c_mu phi) (J_U and the anelastic dJ_n together, as in VBRc where J ~ J_U);
          c_mu = 4.0: Delta mu/mu_U = Lambda_N phi with Lambda_N ~ 3.7 (30 deg dihedral angle, nu=0.25) to 4
          (Yamauchi & Takei 2024, doi:10.1029/2023JB027738; VBRc el_ModUnrlx_MELT_f.m) [verified 2026-09-24];
      (2) melt weakening of every time scale (band and Maxwell): tau -> tau exp(-alpha_phi phi),
          the exponential melt dependence of diffusion-creep viscosity (Mei et al. 2002; Hirth &
          Kohlstedt 2003), alpha_phi = 25 (Mei et al. 2002 give 26 +/- 2 for diffusion creep) [verified];
      (3) OPTIONAL small-melt step, Holtzman (2016, doi:10.1002/2015GC006102) Eq. 1 as in VBRc
          sr_melt_enhancement.m: time scales divided by x_phi_c^erf(phi/phi_c) (VBRc diffusion-creep
          defaults x_phi_c = 5, phi_c = 1e-5; off unless enabled, as in VBRc). Default here x_phi_c = 1.
    Convention (review 2026-09-24): the melt factor multiplies TIMES, so the steady-state viscosity
    eta = tau_M / J_U scales as exp(-alpha_phi phi) (1 - c_mu phi) -- the softening adds a further
    (1 - c_mu phi) reduction (0.8 at 5% melt) on top of Mei et al.'s viscosity law, whose alpha_phi was
    fitted to viscosity. This follows the VBRc time-scaling convention; use alpha_phi ~ 21 instead of 25
    if eta itself must follow exp(-alpha phi) at phi ~ 0.05.
    v1's C_relax(phi) = 65 exp(-10 phi) GPa is dropped: with the Maxwell term C_relax = 0, and the
    'non-monotonic relaxation budget' of v1 was a property of that ansatz, not of the physics.
    """
    def __init__(self, phi: float = 0.0, T: float = 1573.0, P: float = 3.0e9, d: float = 3.0e-3,
                 fit: str = "bg_only", c_mu: float = 4.0, alpha_phi: float = 25.0,
                 x_phi_c: float = 1.0, phi_c: float = 1e-5, ntau: int = 150):
        if not 0.0 <= phi or c_mu * phi >= 0.8:
            raise ValueError(f"MushJF10: need 0 <= phi and c_mu*phi < 0.8 (got phi={phi}, c_mu={c_mu}); "
                             "the linear contiguity softening is not meaningful beyond that")
        base = OlivineJF10(T=T, P=P, d=d, fit=fit, ntau=ntau)
        soft = 1.0 / (1.0 - c_mu * phi)
        from scipy.special import erf
        weak = np.exp(-alpha_phi * phi) / x_phi_c ** erf(max(phi, 0.0) / phi_c)
        m = GSMModel.from_retardation(base.J_U * soft, base.dJ_ret * soft, base.tau_ret * weak,
                                      base.eta_ss * weak / soft, name=f"MushJF10(phi={phi:.3f})")
        self.__dict__.update(m.__dict__)
        self.phi, self.T, self.P, self.d = float(phi), float(T), float(P), float(d)
        self.c_mu, self.alpha_phi, self.x_phi_c, self.phi_c = float(c_mu), float(alpha_phi), float(x_phi_c), float(phi_c)


# back-stress (Hein et al. 2025) parameters, from VBRc Params_Anelastic.m 'backstress_linear'
BACKSTRESS_DEFAULTS = dict(sig_p_factor=0.8, b_nm=0.5, Beta=2.0, Q_J_per_mol=450e3,
                           A=10**6.94, Sigma_GPa=3.1, M_GPa=135.0, G_U=65e9, R=8.31446261815324)


class BackstressModel(GSMModel):
    """
    Linearised dislocation back-stress anelasticity (Hein et al. 2025; Breithaupt et al. 2023),
    the newest VBRc anelastic method, written as a *bona fide single-mode GSM*.

    VBRc forms the complex shear modulus 1/G*(w) = 3/(E_R + i w eta) + 1/G_U, a single standard
    linear solid. We build the equivalent GSM (K, H, B, C_u) from the back-stress physics so the
    object supports the *full* linear response -- complex modulus and Q (frequency domain) AND
    creep, stress relaxation, and arbitrary strain/stress histories via `time_domain_response`,
    not only the Q calculation. The relaxed-branch modulus E_R and glide viscosity eta are:
        sig_p = 0.8 sig ;  sig_d = Beta (G_U/1e6) b/d ;  E_R = M (sig_p + sig_d)/sig_p
        A'(T) = A 1e6 exp(-Q/RT) ;  sig_ref = Sigma R T / Q ;  eta = sig_ref/(A' sig_p^2).
    Linearised about a fixed background state (sig, T, d); the stress-dependence of E_R, eta (the
    nonlinear regime) would enter through a stress-dependent dissipation potential.
    """
    def __init__(self, T: float = 1400.0, sig_MPa: float = 0.3, d: float = 1.0e-3, **overrides):
        p = dict(BACKSTRESS_DEFAULTS); p.update(overrides)
        self.T, self.sig_MPa, self.d = float(T), float(sig_MPa), float(d)
        G_U = p["G_U"]; R = p["R"]; d_nm = d * 1e9
        sig_p = p["sig_p_factor"] * sig_MPa
        sig_d = p["Beta"] * (G_U / 1e6) * p["b_nm"] / d_nm                       # MPa
        E_R = p["M_GPa"] * (sig_p + sig_d) / sig_p * 1e9                         # Pa
        Aprime = p["A"] * 1e6 * np.exp(-p["Q_J_per_mol"] / (R * T))             # GPa^-2 s^-1
        sig_ref = p["Sigma_GPa"] * R * T / p["Q_J_per_mol"]                      # GPa
        sig_p_GPa = p["sig_p_factor"] * sig_MPa / 1000.0
        eta = sig_ref / (Aprime * sig_p_GPa ** 2) * 1e9                         # Pa s
        # single-mode Gibbs (J_U, dJ, tau_ret) -> modulus Debye mode (Delta_M, tau_M)
        J_U = 1.0 / G_U; dJ = 3.0 / E_R; tau_ret = eta / E_R
        G_relaxed = 1.0 / (J_U + dJ)
        Delta_M = G_U - G_relaxed
        tau_M = tau_ret * J_U / (J_U + dJ)
        model = GSMModel.from_spectrum([tau_M], [Delta_M], C_u=G_U, name="Backstress")
        self.__dict__.update(model.__dict__)
        self.name = "Backstress"
        self.E_R, self.eta_glide, self.G_U = E_R, eta, G_U
        self.tau_retardation = tau_ret


class MushModel(GSMModel):
    """
    Olivine + partial melt (SI §8, verified). Takei-style melt scaling:
        C_u(phi)    = C_u0 (1 - c_mu phi),         c_mu = 2.4
        C_relax(phi)= C_relax0 * exp(-c_r phi),    c_r  = 10,  C_relax0 = 65 GPa
        tau(phi)    = tau * exp(-c_r phi)
    Relaxation budget C_u(phi)-C_relax(phi) is non-monotonic, peaking near phi ~ 0.122.
    """
    C_MU = 2.4
    C_R = 10.0
    C_RELAX0 = 65e9
    C_U0 = 80e9

    def __init__(self, phi_melt: float = 0.0, T: float = 1300.0, d: float = 3.1e-3, **overrides):
        self.phi_melt, self.T, self.d = float(phi_melt), float(T), float(d)
        p = dict(OLIVINE_DEFAULTS); p.update(overrides)
        self.T_ref, self.d_ref, self.Ea_R, self.m = p["T_ref"], p["d_ref"], p["Ea_R"], p["m"]
        Cu = self.C_U0 * (1.0 - self.C_MU * phi_melt)
        Crelax = self.C_RELAX0 * np.exp(-self.C_R * phi_melt)
        melt_tau = np.exp(-self.C_R * phi_melt)
        tau, Delta = _andrade_spectrum(Cu, Crelax, p["alpha"],
                                       p["tau_min"] * melt_tau, p["tau_max"] * melt_tau, p["N"])
        model = GSMModel.from_spectrum(tau, Delta, C_u=Cu, name="Mush")
        self.__dict__.update(model.__dict__)
        self.name = f"Mush(phi={phi_melt:.3f})"
        self.alpha = p["alpha"]

    def relaxation_budget(self) -> float:
        """C_u(phi) - C_relax(phi) [Pa] — the quantity that peaks near phi~0.122."""
        return self.C_u - self.C_relax

    def tau_scale(self) -> float:
        """v1 combined Arrhenius x grain-size time shift (v1 model; comparison only)."""
        return (arrhenius_shift(self.T, self.T_ref, self.Ea_R)
                * grainsize_shift(self.d, self.d_ref, self.m))

    def Qinv(self, omega, tau_scale: float | None = None):
        """v1 mush Q^-1 with the time shift applied (v1 model; comparison only)."""
        return super().Qinv(omega, tau_scale=self.tau_scale() if tau_scale is None else tau_scale)

    def complex_modulus(self, omega):
        """v1 mush complex modulus with the time shift."""
        return self._modulus(omega, tau_scale=self.tau_scale())

    def M_prime(self, omega):                       # T,d-scaled (CR-6)
        """v1 mush storage modulus with the time shift."""
        return np.real(self._modulus(omega, tau_scale=self.tau_scale()))

    def M_double_prime(self, omega):
        """v1 mush loss modulus with the time shift."""
        return np.imag(self._modulus(omega, tau_scale=self.tau_scale()))
