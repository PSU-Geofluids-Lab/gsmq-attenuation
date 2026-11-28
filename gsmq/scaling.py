"""
gsmq.scaling — temperature and grain-size scaling of relaxation times (Paper I, olivine section; docs/models/olivine_jf10.md).

Time-temperature superposition: shifting every tau_n by a single factor a_T is exact for a
linear GSM (modal decoupling). With tau_n(T) = a_T tau_n(T_ref), M depends on w only through
w*tau_n, so M(w; T) = M(w * a_T; T_ref) and Q^{-1}(w; T) = Q^{-1}(w * a_T; T_ref).
(v1 docstring had a_T^{-1}: wrong direction.)
"""
from __future__ import annotations
import numpy as np

__all__ = ["arrhenius_shift", "grainsize_shift", "water_shift"]


def arrhenius_shift(T: float, T_ref: float = 1273.0, Ea_R: float = 36444.6) -> float:
    """a_T = exp[(E_a/R)(1/T - 1/T_ref)]  [eq:Arrhenius]. T>T_ref => a_T<1 (faster relaxation).
    Default E_a/R = 36444.6 K  (E_a = 303 kJ/mol, Jackson & Faul 2010 bg_only fit).
    CAUTION: the default is the ZERO-PRESSURE activation energy. Models built at pressure (e.g. OlivineJF10 at P)
    use E + P V*, so shifting such a model in T needs Ea_R = (E + P V*)/R, e.g. (303e3 + P*10e-6)/8.314 for
    V* = 10 cm^3/mol; with the default, Q^-1 differs from a directly built OlivineJF10(T, P) by up to ~45% at
    3 GPa, 1300 K (demos/36_arrhenius_and_scaling.py shows the correct usage)."""
    return float(np.exp(Ea_R * (1.0 / T - 1.0 / T_ref)))


def grainsize_shift(d: float, d_ref: float = 3.1e-3, m: float = 1.19,
                    alpha_quad: float = 0.0) -> float:
    """
    tau(d)/tau(d_ref) = (d/d_ref)^m * 10^{-alpha_quad (log10 d/d_ref)^2}.
    Default alpha_quad=0 (pure power law tau ~ d^m); set >0 for the optional curvature term.
    """
    lr = np.log10(d / d_ref)
    return float((d / d_ref) ** m * 10.0 ** (-alpha_quad * lr ** 2))


def water_shift(C_OH: float, C_OH_ref: float = 50.0, r: float = 1.0) -> float:
    """Relaxation-time shift from water (hydration), the VBRc-consistent water channel.

    Water enters anelasticity through the diffusion-creep viscosity, which depends on water content
    (water fugacity) as eta ~ C_OH^{-r} (Hirth & Kohlstedt 2003; r the water exponent, ~0.7-1.2,
    default 1). The Maxwell/relaxation time then scales as
        tau(C_OH)/tau(C_OH_ref) = (C_OH / C_OH_ref)^{-r},
    shifting the whole relaxation spectrum: more water -> lower viscosity -> shorter tau -> the
    absorption band moves to higher frequency, raising seismic-band Q^{-1}. C_OH in ppm H/Si; the
    `dry` reference (~50 ppm) follows VBRc's ch2o_o. Compose multiplicatively with arrhenius_shift and
    grainsize_shift. NOTE: the water sensitivity of olivine Q is genuinely debated (Cline et al. 2018
    report near-insensitivity; the Yoshino group reports hydration enhancement); this channel
    parameterises the flow-law route and is to be used with that caveat."""
    return float((C_OH / C_OH_ref) ** (-r))
