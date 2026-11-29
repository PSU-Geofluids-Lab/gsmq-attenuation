"""
gsmq.vbr_reference: faithful Python transcription of the VBRc (Very Broadband Rheology
calculator) anelastic methods, used to CROSS-VALIDATE that the GSM Gibbs (compliance) dual
reproduces VBRc exactly.

Source: vbr-calc/vbr (B. Holtzman & C. Havlin, MIT licence), transcribed verbatim from
    vbr/vbrCore/functions/Q_eBurgers_f.m       (eburgers_psp; J1, J2 trapezoidal integral)
    vbr/vbrCore/functions/Q_eBurgers_mxwll.m   (Arrhenius tau_M, tau_L, tau_H scaling)
    vbr/vbrCore/functions/Q_andrade_analytical.m
    vbr/vbrCore/functions/Qinv_from_J1_J2.m    (Qinv = J2/J1)
    vbr/vbrCore/functions/el_anharmonic.m      (Gu(T,P))
    vbr/vbrCore/params/Params_Anelastic.m      (JF10 fits), params/Params_Elastic.m (anharmonic)

Key structural fact this module documents: VBRc represents anelasticity by a COMPLEX COMPLIANCE
(J1 = Re, J2 = -Im, both with J2 > 0 dissipative) and defines attenuation as the loss tangent
Qinv = J2/J1. That is exactly the GSM Gibbs dual J*(omega) = J_U + sum dJ_n/(1+i omega tau_n)
+ 1/(i omega eta). VBRc's high-T background integral is a trapezoidal Debye sum over a discrete
log-tau grid (ntau=500) of the retardation density D(tau) = alpha tau^(alpha-1)/(tau_H^a - tau_L^a)
-- i.e. a Prony series. The GSM therefore reproduces every VBRc anelastic method exactly; with
matched quadrature the agreement is at machine precision (see tests/test_vbr_reference.py).

JF10 = Jackson & Faul (2010) PEPI 183, 151, doi:10.1016/j.pepi.2010.09.005.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import trapezoid
from scipy.special import gamma as _gamma

__all__ = ["JF10", "Gu_anharmonic", "eburgers_vbrc", "andrade_analytical_vbrc",
           "BACKSTRESS", "backstress_linear_vbrc"]

R = 8.314  # gas constant, J/mol/K

# Jackson & Faul (2010) extended-Burgers fits, verbatim from Params_Anelastic.m.
# Note the two internally-consistent calibrations differ in (alpha, E, G_UR, m_a):
#   bg_only : background only     -> alpha=0.257, E=303 kJ/mol, G_UR=62.5 GPa, m_a=1.19
#   bg_peak : background + peak    -> alpha=0.274, E=360 kJ/mol, G_UR=66.5 GPa, m_a=1.31
JF10 = {
    "bg_only": dict(dR=13.4, G_UR=62.5, E=303e3, m_a=1.19, alf=0.257, DeltaB=1.13,
                    DeltaP=0.0, sig=0.0, Tau_PR=0.0,
                    Tau_LR=1e-3, Tau_HR=1e7, Tau_MR=10**6.95, TR=1173.0, PR=0.2e9,
                    Vstar=10e-6, m_v=3.0),
    # NOTE: VBRc uses DeltaB = 1.13 for bg_peak; two published reproductions of JF10 Table 2
    # (Nimmo et al. 2012; Xiao et al. 2022) give 1.04. Kept at the VBRc value (this is a transcription).
    "bg_peak": dict(dR=13.4, G_UR=66.5, E=360e3, m_a=1.31, alf=0.274, DeltaB=1.13,
                    DeltaP=0.057, sig=4.0, Tau_PR=10**-3.4,
                    Tau_LR=1e-3, Tau_HR=1e7, Tau_MR=10**7.48, TR=1173.0, PR=0.2e9,
                    Vstar=10e-6, m_v=3.0),
}

# anharmonic Gu(T,P): Params_Elastic.m anharmonic (olivine) + isaak dG/dT + cammarano dG/dP
GU0_OL = 81e9       # Pa, reference shear modulus at STP
DGDT = -1.36e7      # Pa/K  (isaak 1992)
DGDP = 1.4          # Pa/Pa (cammarano 2003)
T_STP, P_STP = 300.0, 0.0


def Gu_anharmonic(T_K, P_Pa):
    """Unrelaxed shear modulus Gu(T,P) = Gu_0 + dG/dT (T-T0) + dG/dP (P-P0)  [Pa]."""
    return GU0_OL + DGDT * (T_K - T_STP) + DGDP * (P_Pa - P_STP)


def _arrhenius(T_K, P_Pa, d_um, p, key):
    """(d/dR)^m exp[(E/R)(1/T-1/TR)] exp[(Vstar/R)(P/T-PR/TR)], as in Q_eBurgers_mxwll.m."""
    return ((d_um / p["dR"]) ** p[key]
            * np.exp((p["E"] / R) * (1.0 / T_K - 1.0 / p["TR"]))
            * np.exp((p["Vstar"] / R) * (P_Pa / T_K - p["PR"] / p["TR"])))


def eburgers_vbrc(f_Hz, T_K, P_Pa=0.2e9, d_um=1000.0, fit="bg_only", ntau=500):
    """VBRc eburgers_psp (trapezoidal, integration_method=0). Returns dict with J1, J2,
    Qinv=J2/J1, |M|=(J1^2+J2^2)^-0.5, Gu, Ju and the Maxwell/integration times."""
    p = JF10[fit]
    Gu = Gu_anharmonic(T_K, P_Pa)
    Ju = 1.0 / Gu
    Tau_M = p["Tau_MR"] * _arrhenius(T_K, P_Pa, d_um, p, "m_v")
    LHP = _arrhenius(T_K, P_Pa, d_um, p, "m_a")
    Tau_L, Tau_H, Tau_P = p["Tau_LR"] * LHP, p["Tau_HR"] * LHP, p["Tau_PR"] * LHP
    alf, DeltaB, DeltaP, sig = p["alf"], p["DeltaB"], p["DeltaP"], p["sig"]
    w = 2 * np.pi * np.atleast_1d(f_Hz).astype(float)
    tau_x = np.logspace(np.log10(Tau_L), np.log10(Tau_H), ntau)
    D = (alf * tau_x ** (alf - 1)) / (Tau_H ** alf - Tau_L ** alf)
    J1 = np.empty_like(w); J2 = np.empty_like(w)
    for i, wi in enumerate(w):
        a1 = 1 + DeltaB * trapezoid(D / (1 + wi ** 2 * tau_x ** 2), tau_x)
        a2 = wi * DeltaB * trapezoid(tau_x * D / (1 + wi ** 2 * tau_x ** 2), tau_x) + 1.0 / (wi * Tau_M)
        if DeltaP > 0:
            xp = np.logspace(np.log10(Tau_P) - 6 * sig, np.log10(Tau_P) + 6 * sig, 4000)
            g = np.exp(-(np.log(xp / Tau_P) / sig) ** 2 / 2)
            a2 += DeltaP * wi * trapezoid(g / (1 + wi ** 2 * xp ** 2), xp) / (sig * np.sqrt(2 * np.pi))
            a1 += DeltaP * trapezoid((1 / xp) * g / (1 + wi ** 2 * xp ** 2), xp) / (sig * np.sqrt(2 * np.pi))
        J1[i] = Ju * a1; J2[i] = Ju * a2
    return dict(J1=J1, J2=J2, Qinv=J2 / J1, M=(J1 ** 2 + J2 ** 2) ** (-0.5),
                Gu=Gu, Ju=Ju, Tau_M=Tau_M, Tau_L=Tau_L, Tau_H=Tau_H, Tau_P=Tau_P)


def andrade_analytical_vbrc(f_Hz, Gu, eta_ss, alpha=1/3, Beta=1e-4):
    """VBRc Q_andrade_analytical.m closed form:
        J1 = Ju[1 + B Gamma(1+a) cos(a pi/2) / w^a]
        J2 = Ju[1/(w tauM) + B Gamma(1+a) sin(a pi/2) / w^a],  tauM = eta_ss/Gu."""
    Ju = 1.0 / Gu
    tau_m = eta_ss / Gu
    w = 2 * np.pi * np.atleast_1d(f_Hz).astype(float)
    J1 = Ju * (1 + Beta * _gamma(1 + alpha) * np.cos(alpha * np.pi / 2) / w ** alpha)
    J2 = Ju * (1.0 / (w * tau_m) + Beta * _gamma(1 + alpha) * np.sin(alpha * np.pi / 2) / w ** alpha)
    return dict(J1=J1, J2=J2, Qinv=J2 / J1, M=(J1 ** 2 + J2 ** 2) ** (-0.5))


# backstress_linear parameters, verbatim from Params_Anelastic.m (Hein et al. 2025; Breithaupt 2023)
BACKSTRESS = dict(sig_p_sig_dc_factor=0.8, burgers_vector_nm=0.5, Beta=2.0,
                  Q_J_per_mol=450e3, A=10**6.94, pierls_barrier_GPa=3.1,
                  G_UR=65e9, M_GPa=135.0)


def backstress_linear_vbrc(f_Hz, T_K, sig_MPa=0.3, d_um=1000.0, Gu=65e9, p=BACKSTRESS):
    """VBRc Q_backstress_linear.m, shear branch (the seismic observable), transcribed verbatim.

    The linearised dislocation back-stress model is a *single standard-linear-solid*: the complex
    shear modulus is  1/G*(w) = 3/(E_R + i w eta) + 1/G_U, i.e. a one-term GSM Gibbs series
        J*(w) = 1/G_U + (3/E_R)/(1 + i w eta/E_R)
    with the relaxed branch modulus E_R and glide viscosity eta set by the back-stress physics:
        sig_p = 0.8 sig ;  sig_d = Beta (G_U/1e6) b/d ;  E_R = M (sig_p+sig_d)/sig_p
        A'(T) = A*1e6 exp(-Q/RT) ;  sig_ref = Sigma R T / Q ;  eta = sig_ref/(A' sig_p^2).
    Returns dict with Qinv=J2/J1, |G*|, and the GSM map (J_U, dJ=3/E_R, tau=eta/E_R)."""
    R_bs = 8.31446261815324            # VBRc Q_backstress_linear.m hardcodes this R (not 8.314)
    d_nm = d_um * 1e3
    w = 2 * np.pi * np.atleast_1d(f_Hz).astype(float)
    sig_p = p["sig_p_sig_dc_factor"] * sig_MPa
    sig_d = p["Beta"] * (Gu / 1e6) * p["burgers_vector_nm"] / d_nm          # MPa
    E_R = p["M_GPa"] * (sig_p + sig_d) / sig_p * 1e9                        # Pa
    Aprime = p["A"] * 1e6 * np.exp(-p["Q_J_per_mol"] / (R_bs * T_K))        # GPa^-2 s^-1
    sig_ref = p["pierls_barrier_GPa"] * R_bs * T_K / p["Q_J_per_mol"]       # GPa
    sig_p_GPa = p["sig_p_sig_dc_factor"] * sig_MPa / 1000.0
    eta = sig_ref / (Aprime * sig_p_GPa ** 2) * 1e9                         # Pa s
    Gstar = 1.0 / (3.0 / (E_R + eta * w * 1j) + 1.0 / Gu)
    J1 = np.real(1.0 / Gstar); J2 = -np.imag(1.0 / Gstar)
    return dict(J1=J1, J2=J2, Qinv=J2 / J1, M=np.abs(Gstar),
                Gu=Gu, E_R=E_R, eta=eta, J_U=1.0 / Gu, dJ=3.0 / E_R, tau=eta / E_R)
