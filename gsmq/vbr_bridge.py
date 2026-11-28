"""
gsmq.vbr_bridge — implement the VBR-calculator and Lau & Faul anelasticity methods in the GSM
framework, EXACTLY, via the GSM's Gibbs (compliance) dual.

Key fact. The GSM has two Legendre-dual representations (main text Section 3-4; M*J=1):
  * Helmholtz / MODULUS form:    M(w) = C_u - sum_n Delta_n/(1+i w tau_n)   (relaxation/Prony)
  * Gibbs / COMPLIANCE form:     J(w) = J_U + sum_n dJ_n/(1+i w tau_n) + 1/(i w eta)  (retardation)
VBR's anelastic methods (andrade_psp, eburgers_psp) and the Lau & Faul (2019)/Lau et al. (2021)
complex-viscosity model are all CREEP (compliance) models, so they map onto the GSM Gibbs form
*exactly* (to log-grid discretisation error, sub-% in the band interior). The loss tangent is
frame-independent: Q^-1 = M''/M' = J''/J'.

References: Jackson & Faul 2010 (10.1016/j.pepi.2010.09.005); Lau & Faul 2019
(10.1016/j.epsl.2018.12.009); Lau et al. 2021 (10.1029/2021JB022622); Andrade 1910.
"""
from __future__ import annotations
import numpy as np
from scipy.special import gamma as _gamma, erf as _erf

__all__ = ["Qinv_from_Jstar", "compliance_prony_Jstar",
           "andrade_Jstar", "andrade_retardation",
           "extended_burgers_Jstar", "extended_burgers_retardation",
           "lau_faul_model", "complex_viscosity",
           "rudge_diffusion_Jstar", "rudge_tauH", "eagbs_distributed_modulus",
           "premelt_Jstar", "premelt_ApSigp", "premelt_X", "premelt_gsm",
           "mxw_X", "mxw_Jstar", "mxw_gsm",
           "YT24_DIRECT_MELT", "premelt_viscosity_factor", "premelt_viscosity", "premelt_yt24_gsm"]


def Qinv_from_Jstar(Jstar):
    """Q^-1 = J''/J' = -Im(J*)/Re(J*)  (compliance convention J* = J1 - i J2, J2>0 dissipative)."""
    return -np.imag(Jstar) / np.real(Jstar)


def complex_viscosity(Jstar, omega):
    """Lau-style complex viscosity eta*(w) = M(w)/(i w) = 1/(i w J*(w))."""
    omega = np.atleast_1d(np.asarray(omega, float))
    return 1.0 / (1j * omega * Jstar)


# ---------------------------------------------------------------- Gibbs (compliance) Prony
def compliance_prony_Jstar(omega, J_U, dJ, tau, eta=np.inf):
    """
    GSM Gibbs-form complex compliance from a discrete retardation spectrum:
        J*(w) = J_U + sum_n dJ_n/(1 + i w tau_n) + 1/(i w eta).
    This is the exact dual of the modulus Prony series (M*J=1).
    """
    omega = np.atleast_1d(np.asarray(omega, float))
    tau = np.atleast_1d(np.asarray(tau, float)); dJ = np.atleast_1d(np.asarray(dJ, float))
    J = J_U + np.sum(dJ[None, :] / (1 + 1j * omega[:, None] * tau[None, :]), axis=1)
    if np.isfinite(eta):
        J = J + 1.0 / (1j * omega * eta)
    return J


# ---------------------------------------------------------------- Andrade (VBR andrade_psp)
def andrade_Jstar(omega, J_U, beta, n, eta=np.inf):
    """Closed-form Andrade creep compliance J*(w)=J_U + beta Gamma(1+n)(i w)^{-n} + 1/(i w eta)."""
    omega = np.atleast_1d(np.asarray(omega, float))
    J = J_U + beta * _gamma(1 + n) * (1j * omega) ** (-n)
    if np.isfinite(eta):
        J = J + 1.0 / (1j * omega * eta)
    return J


def andrade_retardation(beta, n, tau_min=1e-8, tau_max=1e8, N=600):
    """
    Exact retardation spectrum of the Andrade fractional element beta Gamma(1+n)(i w)^{-n}:
        L(tau) = beta Gamma(1+n) sin(n pi)/pi  tau^{n-1}   (per d tau)
        => per-mode  dJ_n = beta Gamma(1+n) sin(n pi)/pi  tau_n^{n}  d ln tau.
    Returns (tau_n, dJ_n) for use in compliance_prony_Jstar. Reproduces the closed form to ~1e-6
    in the band interior.
    """
    tau = np.logspace(np.log10(tau_min), np.log10(tau_max), N)
    dlnt = np.log(tau_max / tau_min) / (N - 1)
    dJ = beta * _gamma(1 + n) * np.sin(n * np.pi) / np.pi * tau ** n * dlnt
    return tau, dJ


# ---------------------------------------------------------------- Extended Burgers (eburgers_psp)
def extended_burgers_retardation(J_U, DeltaB, DeltaP, tauL, tauH, alpha,
                                 tauP, sigmaP, N=600):
    """
    Retardation spectrum of the Jackson & Faul (2010) extended Burgers anelastic part: an
    absorption band X_B(tau) ~ alpha tau^{alpha-1}/(tauH^alpha - tauL^alpha) on [tauL,tauH] plus a
    log-normal high-T-background peak (centre tauP, width sigmaP). Returns (tau_n, dJ_n) with
    dJ in compliance units (J_U * Delta * X * dln tau). Use with compliance_prony_Jstar.
    """
    tb = np.logspace(np.log10(tauL), np.log10(tauH), N)
    dlnb = np.log(tauH / tauL) / (N - 1)
    XB = alpha * tb ** alpha / (tauH ** alpha - tauL ** alpha)        # tau*X_B (per d ln tau)
    dJb = J_U * DeltaB * XB * dlnb
    tp = np.logspace(np.log10(tauP) - 4 * sigmaP, np.log10(tauP) + 4 * sigmaP, N)
    dlnp = (np.log(tp[-1]) - np.log(tp[0])) / (N - 1)
    XP = np.exp(-(np.log(tp / tauP)) ** 2 / (2 * sigmaP ** 2)) / (sigmaP * np.sqrt(2 * np.pi))
    dJp = J_U * DeltaP * XP * dlnp
    return np.concatenate([tb, tp]), np.concatenate([dJb, dJp])


def extended_burgers_Jstar(omega, J_U, DeltaB, DeltaP, tauL, tauH, alpha,
                           tauP, sigmaP, tauM, N=600):
    """Closed-form extended-Burgers complex compliance (band + HTB peak + Maxwell)."""
    tau, dJ = extended_burgers_retardation(J_U, DeltaB, DeltaP, tauL, tauH, alpha, tauP, sigmaP, N)
    omega = np.atleast_1d(np.asarray(omega, float))
    J = J_U + np.sum(dJ[None, :] / (1 + 1j * omega[:, None] * tau[None, :]), axis=1)
    J = J + 1.0 / (1j * omega * (1.0 / J_U * tauM))      # Maxwell term 1/(i w eta_M), eta_M=tauM/J_U
    return J


# ---------------------------------------------------------------- Lau & Faul (2019) / Lau 2021
# ---------------------------------------------------------------- Rudge (2025) diffusion creep
def rudge_diffusion_Jstar(omega, G0, tauM, alpha, tauA):
    """
    Rudge (2025, arXiv:2507.08484) transient diffusion creep (diffusionally-accommodated grain-
    boundary sliding), Andrade form (his Eq. 47):
        J*(w) = (1/G0) [ 1 + Gamma(1+alpha) (i w tauA)^{-alpha} + 1/(i w tauM) ].
    The grain-scale finite-element rheology is therefore an exact GSM Gibbs Andrade compliance:
    a high-frequency Andrade branch (Q^-1 ~ (w tauM)^{-alpha}) on a low-frequency Maxwell branch.
    alpha is set by the triple-junction stress-singularity exponent (0.3672092 for 120-deg hexagonal
    junctions; 1/3 for the tetrakaidecahedron). Identical to `andrade_Jstar` with J_U=1/G0,
    beta = tauA^{-alpha}/G0, eta = tauM*G0.
    """
    omega = np.atleast_1d(np.asarray(omega, float))
    J0 = 1.0 / G0
    return J0 * (1.0 + _gamma(1 + alpha) * (1j * omega * tauA) ** (-alpha) + 1.0 / (1j * omega * tauM))


def rudge_tauH(tauA, alpha, Delta):
    """Extended-Burgers long-period cutoff relating Andrade time and relaxation strength
    (Rudge 2025): tauH = tauA (Gamma(1-alpha) Delta)^{1/alpha}."""
    return tauA * (_gamma(1 - alpha) * Delta) ** (1.0 / alpha)


def premelt_ApSigp(Tn, phi=0.0, Ap1=0.01, Ap2=0.4, Ap3=0.03, ApTn=(0.91, 0.96, 1.0),
                   sp1=4.0, sp2=37.5, sp3=7.0, spTn=(0.92, 1.0), Beta_p=0.0):
    """Yamauchi & Takei (2016) pre-melting peak amplitude A_p and width sigma_p as functions of
    the solidus-normalised (homologous) temperature Tn = T/T_solidus (VBRc Q_xfit_premelt.m)."""
    Tn = np.atleast_1d(np.asarray(Tn, float))
    Ap = np.where(Tn < ApTn[0], Ap1,
         np.where(Tn < ApTn[1], Ap1 + Ap2 * (Tn - ApTn[0]),
         np.where(Tn < ApTn[2], Ap3, Ap3 + Beta_p * phi)))
    sp = np.where(Tn < spTn[0], sp1,
         np.where(Tn < spTn[1], sp1 + sp2 * (Tn - spTn[0]), sp3))
    return Ap, sp


def premelt_Jstar(omega, Gu, tau_m, Tn, phi=0.0, alpha_B=0.38, A_B=0.664, tau_pp=6e-5,
                  beta_B=0.0, Delta_poro=0.0, **ap_kw):
    """
    Yamauchi & Takei (2016) near-solidus ("pre-melting") anelasticity, VBRc method `xfit_premelt`
    (Q_xfit_premelt.m, their Eqs. 13-15). Returns the complex compliance J*(omega) = J1 - i J2 in the
    GSM Gibbs form: an Andrade high-temperature-background band (exponent alpha_B), a log-normal
    pre-melting dissipation peak (centre tau_pp, amplitude A_p(Tn), width sigma_p(Tn) that grow toward
    the solidus Tn->1), and a Maxwell branch. With normalised period p = 1/(omega tau_m):
        J1 = Ju [ 1 + A_B p^aB/aB + (sqrt(2pi)/2) A_p sig_p (1 - erf(ln(tau_pp/p)/(sqrt2 sig_p))) ]
        J2 = Ju (pi/2)[ A_B p^aB + A_p exp(-ln(tau_pp/p)^2/(2 sig_p^2)) ] + Ju p
    Q^-1 = J2/J1 (>0, admissible). tau_m carries the temperature/grain-size/WATER dependence (water
    enters through the diffusion-creep viscosity eta_diff; see gsmq.scaling.water_shift).
    Yamauchi & Takei (2024, JGR 129, e2023JB027738) direct melt effect (their eqs. 3, 5, 7): A_B -> A_B + beta_B phi,
    A_p(Tn >= 1) -> A_p^H + Beta_p phi (pass Beta_p through ap_kw) and J1 -> J1 + J_U Delta_poro (Delta_poro =
    Lambda phi, the poroelastic/squirt compliance assumed relaxed). Defaults beta_B = Delta_poro = 0 reproduce
    YT16 (VBRc include_direct_melt_effect = 0); YT24 values are in YT24_DIRECT_MELT."""
    omega = np.atleast_1d(np.asarray(omega, float))
    Ju = 1.0 / Gu
    p = 1.0 / (omega * tau_m)                                  # normalised period
    Ap, sp = premelt_ApSigp(Tn, phi=phi, **ap_kw)
    Ap = float(np.ravel(Ap)[0]); sp = float(np.ravel(sp)[0])
    ln = np.log(tau_pp / p)
    pifac = np.sqrt(2 * np.pi) / 2
    AB = A_B + beta_B * phi
    J1 = Ju * (1 + Delta_poro + AB * p ** alpha_B / alpha_B
               + pifac * Ap * sp * (1 - _erf(ln / (np.sqrt(2) * sp))))
    J2 = Ju * (np.pi / 2) * (AB * p ** alpha_B + Ap * np.exp(-ln ** 2 / (2 * sp ** 2))) + Ju * p
    return J1 - 1j * J2


def premelt_X(tau_n, Tn, phi=0.0, alpha_B=0.38, A_B=0.664, tau_pp=6e-5, beta_B=0.0, **ap_kw):
    """Yamauchi & Takei (2016) normalised relaxation (retardation) spectrum per d ln tau',
    tau' = tau/tau_M:  X(tau') = (A_B + beta_B phi) tau'^alpha_B + A_p exp(-ln(tau'/tau_pp)^2 / (2 sigma_p^2)).
    beta_B phi is the Yamauchi & Takei (2024) melt term (their eq. 3; default 0 = YT16)."""
    Ap, sp = premelt_ApSigp(Tn, phi=phi, **ap_kw)
    Ap = float(np.ravel(Ap)[0]); sp = float(np.ravel(sp)[0])
    t = np.asarray(tau_n, float)
    return (A_B + beta_B * phi) * t ** alpha_B + Ap * np.exp(-np.log(t / tau_pp) ** 2 / (2 * sp ** 2))


def premelt_gsm(Gu, tau_m, Tn, phi=0.0, alpha_B=0.38, A_B=0.664, tau_pp=6e-5,
                taun_min=1e-24, taun_max=1e3, per_decade=12, mode="calibrated",
                p_fit=(1e-14, 1e2), beta_B=0.0, Delta_poro=0.0, **ap_kw):
    """
    KK-exact GSM of the Yamauchi-Takei (2016) pre-melting model.

    VBRc `xfit_premelt` (premelt_Jstar) evaluates the SAME spectrum X(tau') with the narrow-kernel
    approximations J1 ~ 1 + int_0^p X dln tau', J2 ~ (pi/2) X(p) + p. Those are not a Kramers-Kronig
    pair. Here X is used as a genuine retardation density with exact Debye kernels,
        J*(w) = J_U [1 + int X(tau')/(1 + i w tau_M tau') dln tau'] + 1/(i w eta),  eta = tau_M G_U,
    discretised on a log grid of tau' in [taun_min, taun_max] (trapezoid in ln tau') and built as
    a generalized Burgers chain (GSMModel.from_retardation). Result: causal, passive, sum rule and
    time-domain response, same physics. The grid extends to taun_max = 1e3 (beyond the Maxwell time) so
    the long-period end is represented; in the seismic band p = 1/(w tau_M) << 1.

    mode="exact"      : YT's X(tau') used directly as the retardation density. Because YT fitted
                        A_B, A_p through the approximate kernels, this over-predicts Q^-1 by ~20-40%
                        well below the solidus and ~9% near it. That gap is almost entirely in J2 (the
                        loss; J1 changes < 1%): it measures reading X as a true density (the missing
                        sec(alpha_B pi/2)-type factor), NOT the size of the KK violation.
                        The KK violation proper is small: the best admissible fit (below) misses
                        YT's Q^-1 by ~2% and V by ~0.3%.
    mode="calibrated" : (default) the closest ADMISSIBLE model: non-negative least squares for the
                        retardation weights dJ_n >= 0 on the same grid so that the exact J* matches
                        YT's approximate J1, J2 over normalised periods p in p_fit (relative weights),
                        Maxwell term and J_U fixed (no modes faster than p_fit[0]/100). The residual
                        (m.calib_misfit, max relative in Q^-1) is the size of the non-KK part of the
                        VBRc formula for this norm and window; it depends on p_fit (report it with them).
    beta_B, Delta_poro : Yamauchi & Takei (2024) direct melt terms (see premelt_Jstar). Delta_poro enters the
                        GSM as an increase of the unrelaxed compliance, J_U -> J_U (1 + Delta_poro), which is
                        exactly how YT24 eq. 7 / VBRc add it (to J1 only, all other terms still scale with 1/Gu).
    """
    from .core import GSMModel
    if np.ndim(Tn) != 0:
        raise ValueError("premelt_gsm takes a scalar Tn (build one model per state)")
    n = int(np.ceil(np.log10(taun_max / taun_min) * per_decade)) + 1
    tn = np.logspace(np.log10(taun_min), np.log10(taun_max), n)
    dln = np.log(tn[1] / tn[0])
    wts = np.full(n, dln); wts[0] = wts[-1] = dln / 2
    Ju = 1.0 / Gu
    dJ = Ju * premelt_X(tn, Tn, phi, alpha_B, A_B, tau_pp, beta_B=beta_B, **ap_kw) * wts
    Ju_eff = Ju * (1.0 + Delta_poro)                   # YT24 poroelastic term: extra unrelaxed compliance
    if mode == "calibrated":
        from scipy.optimize import nnls
        # Modes much faster than the shortest fitted period are unconstrained by the fit and act as an
        # extra UNRELAXED compliance: NNLS would park ~0.5-0.8% of J_U there and silently lower G_U.
        # Keep only tau' >= p_fit[0]/100 so J_U (hence V_U) stays exactly the prescribed value.
        sel = tn >= p_fit[0] * 1e-2
        tn, dJ = tn[sel], dJ[sel]
        pp = np.logspace(np.log10(p_fit[0]), np.log10(p_fit[1]), 240)
        w = 1.0 / (pp * tau_m)
        Jt = premelt_Jstar(w, Gu, tau_m, Tn, phi=phi, alpha_B=alpha_B, A_B=A_B, tau_pp=tau_pp,
                           beta_B=beta_B, Delta_poro=Delta_poro, **ap_kw)
        target = Jt - Ju_eff - 1.0 / (1j * w * tau_m * Gu)      # anelastic part only
        kern = 1.0 / (1.0 + 1j * w[:, None] * (tau_m * tn)[None, :])
        # relative weights on storage (J1) and loss (J2) separately, so the small loss term -- which
        # sets Q^-1 = J2/J1 -- is fitted to the same relative accuracy as the storage term
        s1, s2 = 1.0 / np.abs(Jt.real), 1.0 / np.abs(Jt.imag)
        A = np.vstack([(kern.real * s1[:, None]), (kern.imag * s2[:, None])])
        b = np.concatenate([target.real * s1, target.imag * s2])   # Maxwell part of Im J is fixed (in target)
        dJ, _ = nnls(A, b, maxiter=50 * tn.size)
        dJ = np.where(dJ > 0, dJ, 0.0)
        keep = dJ > 0
        tn, dJ = tn[keep], dJ[keep]
    elif mode != "exact":
        raise ValueError("mode must be 'exact' or 'calibrated'")
    m = GSMModel.from_retardation(Ju_eff, dJ, tau_m * tn, eta_ss=tau_m * Gu, name=f"PremeltYT16({mode})")
    m.Tn, m.tau_m, m.Gu, m.mode = float(Tn), float(tau_m), float(Gu), mode
    m.phi, m.beta_B, m.Delta_poro = float(phi), float(beta_B), float(Delta_poro)
    if mode == "calibrated":
        q_fit = m.Qinv(w); q_t = Qinv_from_Jstar(Jt)
        m.calib_misfit = float(np.max(np.abs(q_fit / q_t - 1)))
        m.calib_misfit_median = float(np.median(np.abs(q_fit / q_t - 1)))
    return m


# Yamauchi & Takei (2024, JGR 129, e2023JB027738) direct melt effect, final model (Table 5 line 10, Table 6):
#   beta_B = 6.94 (A_B -> A_B + beta_B phi, eq. 3), Beta_p = 1.38 (A_P^H -> A_P^H + beta_P phi at T' >= 1, eq. 5),
#   Lambda_poro = 4 (Delta_poro = Lambda_N phi, eq. 7 / Table 6 "Delta mu/mu_U = Lambda_N phi, Lambda_N ~ 4";
#   VBRc Params_Anelastic xfit_premelt: Beta_B = 6.94, Beta = 1.38, poro_Lambda = 4.0).
YT24_DIRECT_MELT = dict(beta_B=6.94, Beta_p=1.38, Lambda_poro=4.0)


def premelt_viscosity_factor(Tn, phi=0.0, gamma=5.0, T_eta=0.94, lam=30.0, B=1.0):
    """Near-solidus viscosity reduction A_eta(T', phi) of Yamauchi & Takei (2016, 2024):
        A_eta = 1                                                     T' < T_eta
              = exp[-((T' - T_eta)/(T' - T' T_eta)) ln gamma]          T_eta <= T' < 1      (YT16)
              = gamma^-1 B^-1 exp(-lam phi)                            T' >= 1              (YT24 eq. 10)
    with T' = T/T_solidus. gamma = 5 (grain-boundary disorder), B = 1 (melt-network factor; 1.4 per Rudge 2018),
    lam = 30 (Hirth & Kohlstedt 2003; YT24 Table 6). The subsolidus branch and T_eta = 0.94 follow YT16 as
    implemented in the VBRc viscous `xfit_premelt` method. The factor is continuous at T' = 1 when B = 1, phi = 0.
    It multiplies the reference viscosity (eq. 9), so it enters the GSM ONLY through H (tau_M = eta/G_U)."""
    Tn = np.atleast_1d(np.asarray(Tn, float))
    phi = np.broadcast_to(np.asarray(phi, float), Tn.shape)
    A = np.ones_like(Tn)
    mid = (Tn >= T_eta) & (Tn < 1.0)
    A[mid] = np.exp(-((Tn[mid] - T_eta) / (Tn[mid] - Tn[mid] * T_eta)) * np.log(gamma))
    hi = Tn >= 1.0
    A[hi] = np.exp(-lam * phi[hi]) / (gamma * B)
    return A


def premelt_viscosity(T, T_solidus, P, d, phi=0.0, eta_r=6.22e21, T_r=1473.0, P_r=1.5e9, d_r=4e-3,
                      m=3.0, H=462.5e3, V=7.913e-6, **factor_kw):
    """Yamauchi & Takei (2024) eq. 9 diffusion-creep viscosity with the near-solidus factor:
        eta = eta_r (d/d_r)^m exp[(H/R)(1/T - 1/T_r)] exp[(V/R)(P/T - P_r/T_r)] A_eta(T/T_solidus, phi).
    Reference values (eta_r, T_r, P_r, d_r, m, H, V) are the VBRc viscous `xfit_premelt` defaults (YT16 fit to
    the Priestley & McKenzie 2013 upper-mantle viscosity); SI units (Pa s, K, Pa, m, J/mol, m^3/mol)."""
    R = 8.314
    arr = np.exp(H / R * (1.0 / T - 1.0 / T_r)) * np.exp(V / R * (P / T - P_r / T_r))
    return eta_r * (d / d_r) ** m * arr * premelt_viscosity_factor(T / T_solidus, phi, **factor_kw)


def premelt_yt24_gsm(Gu, tau_m, Tn, phi, mode="calibrated", direct_melt=True, **kw):
    """Yamauchi & Takei (2024) pre-melting + melt anelasticity as a GSM: premelt_gsm with the YT24 direct melt
    terms (beta_B, Beta_p, Delta_poro = Lambda phi; YT24_DIRECT_MELT). direct_melt=False gives YT16.
    GSM status: X(tau'; T', phi) >= 0 for phi >= 0, so reading X as a retardation density (mode='exact') is an
    exact infinite chain; YT24 eq. 7 itself is the narrow-kernel (not KK) pair, whose closest admissible GSM is
    mode='calibrated'. Note: Delta_poro (melt squirt) is assumed relaxed at all frequencies considered, as in
    YT24's lab analysis; at seismic frequencies the squirt channel may be unrelaxed (Paper 2)."""
    if direct_melt:
        c = YT24_DIRECT_MELT
        kw = dict(dict(beta_B=c["beta_B"], Beta_p=c["Beta_p"], Delta_poro=c["Lambda_poro"] * phi), **kw)
    return premelt_gsm(Gu, tau_m, Tn, phi=phi, mode=mode, **kw)


def mxw_X(tau_n):
    """McCarthy, Takei & Hiraga (2011) master-curve relaxation spectrum per d ln tau' (tau' = tau/tau_M):
        X = 0.32 tau'^(0.39 - 0.28/(1 + 2.6 tau'^0.1))   for tau' >= 1e-11,
        X = 1853 tau'^0.5                                 for tau' <  1e-11.
    [VERIFY constants against McCarthy et al. 2011, JGR 116, B09207, Eq. 25 / VBRc Q_xfit_mxw.m.]"""
    t = np.atleast_1d(np.asarray(tau_n, float))
    hi = 0.32 * t ** (0.39 - 0.28 / (1.0 + 2.6 * t ** 0.1))
    lo = 1853.0 * t ** 0.5
    return np.where(t >= 1e-11, hi, lo)


def mxw_Jstar(omega, Gu, tau_m, n_int=4000):
    """VBRc-style `xfit_mxw` complex compliance with the master-curve approximations
        J1 = J_U [1 + int_0^p X(tau') dln tau'],   J2 = J_U [(pi/2) X(p) + p],   p = 1/(w tau_M)."""
    omega = np.atleast_1d(np.asarray(omega, float))
    Ju = 1.0 / Gu
    p = 1.0 / (omega * tau_m)
    J1 = np.empty_like(p)
    for i, pi_ in enumerate(p):
        x = np.linspace(np.log(1e-30), np.log(pi_), n_int)
        J1[i] = 1.0 + np.trapezoid(mxw_X(np.exp(x)), x)
    J2 = (np.pi / 2) * mxw_X(p) + p
    return Ju * J1 - 1j * Ju * J2


def _master_curve_gsm(Xfun, Jstar_approx, Gu, tau_m, taun_min, taun_max, per_decade, mode, p_fit, name):
    """Shared builder: exact (X as a true retardation density) or calibrated (closest admissible
    NNLS fit to the approximate J*), Maxwell term eta = tau_M G_U. See premelt_gsm."""
    from .core import GSMModel
    n = int(np.ceil(np.log10(taun_max / taun_min) * per_decade)) + 1
    tn = np.logspace(np.log10(taun_min), np.log10(taun_max), n)
    dln = np.log(tn[1] / tn[0])
    wts = np.full(n, dln); wts[0] = wts[-1] = dln / 2
    Ju = 1.0 / Gu
    dJ = Ju * Xfun(tn) * wts
    if mode == "calibrated":
        from scipy.optimize import nnls
        sel = tn >= p_fit[0] * 1e-2                      # no unconstrained fast modes (see premelt_gsm)
        tn, dJ = tn[sel], dJ[sel]
        pp = np.logspace(np.log10(p_fit[0]), np.log10(p_fit[1]), 240)
        w = 1.0 / (pp * tau_m)
        Jt = Jstar_approx(w)
        kern = 1.0 / (1.0 + 1j * w[:, None] * (tau_m * tn)[None, :])
        s1, s2 = 1.0 / np.abs(Jt.real), 1.0 / np.abs(Jt.imag)
        A = np.vstack([kern.real * s1[:, None], kern.imag * s2[:, None]])
        b = np.concatenate([(Jt.real - Ju) * s1, (Jt.imag + 1.0 / (w * tau_m * Gu)) * s2])
        dJ, _ = nnls(A, b, maxiter=50 * tn.size)
        keep = dJ > 0
        tn, dJ = tn[keep], dJ[keep]
    elif mode != "exact":
        raise ValueError("mode must be 'exact' or 'calibrated'")
    m = GSMModel.from_retardation(Ju, dJ, tau_m * tn, eta_ss=tau_m * Gu, name=name)
    m.tau_m, m.Gu, m.mode = float(tau_m), float(Gu), mode
    if mode == "calibrated":
        q_fit = m.Qinv(w); q_t = Qinv_from_Jstar(Jt)
        m.calib_misfit = float(np.max(np.abs(q_fit / q_t - 1)))
        m.calib_misfit_median = float(np.median(np.abs(q_fit / q_t - 1)))
    return m


def mxw_gsm(Gu, tau_m, mode="calibrated", taun_min=1e-24, taun_max=1e3, per_decade=12,
            p_fit=(1e-14, 1e2)):
    """KK-exact GSM of the McCarthy et al. (2011) master curve (VBRc `xfit_mxw`); modes as premelt_gsm."""
    return _master_curve_gsm(mxw_X, lambda w: mxw_Jstar(w, Gu, tau_m), Gu, tau_m, taun_min, taun_max,
                             per_decade, mode, p_fit, name="MasterCurveMcCarthy2011")


def eagbs_distributed_modulus(omega, sigma_eta, Delta=0.28, tau0=1.0, N=1500):
    """
    Li & Rudge (2026, arXiv:2606.12090) reduced-order 0-D model for elastically-accommodated
    grain-boundary sliding (EAGBS) with a distribution of grain-boundary viscosities. The macroscopic
    response (their Eq. 4) is a PARALLEL SUPERPOSITION of Debye (standard-linear-solid) elements whose
    relaxation times follow a log-normal distribution, ln tau ~ N(ln tau0, sigma_eta^2) -- i.e. exactly
    a GSM/SHD relaxation (Prony) spectrum with a log-normal density:
        G*(w)/G_0 = 1 - Delta * sum_i p_i / (1 + i w tau_i),   sum_i p_i = 1.
    A broad viscosity distribution (large sigma_eta) suppresses and broadens the Debye loss peak into
    a weak background. Returns G*(omega)/G_0. Q^-1 = |Im|/Re; loss modulus G''/G_0 = |Im(G*/G_0)|.
    """
    omega = np.atleast_1d(np.asarray(omega, float))
    w = max(sigma_eta, 0.2)
    lnt = np.linspace(np.log(tau0) - 9 * w, np.log(tau0) + 9 * w, N)
    p = np.exp(-(lnt - np.log(tau0)) ** 2 / (2 * sigma_eta ** 2)); p /= p.sum()
    tau = np.exp(lnt)
    return 1.0 - Delta * np.sum(p[None, :] / (1 + 1j * omega[:, None] * tau[None, :]), axis=1)


def lau_faul_model(omega, J_U=1/66e9, DeltaB=0.25, DeltaP=0.04, tauL=1e-2, tauH=1e5,
                   alpha=0.27, tauP=1e2, sigmaP=4.0, tauM=1e9, N=600):
    """
    Lau & Faul (2019) / Lau et al. (2021) anelasticity: the Jackson & Faul (2010) extended-Burgers
    relaxation expressed through the complex compliance and the complex viscosity. Returns a dict
    with J* (Gibbs-form GSM), Q^-1 = J''/J', and the complex viscosity eta*(w)=1/(i w J*), the
    diagnostic central to Lau's seismic-to-tidal characterisation. Identical machinery to
    `extended_burgers_*`; provided under the Lau & Faul name for that literature.
    """
    omega = np.atleast_1d(np.asarray(omega, float))
    J = extended_burgers_Jstar(omega, J_U, DeltaB, DeltaP, tauL, tauH, alpha, tauP, sigmaP, tauM, N)
    return {"omega": omega, "Jstar": J, "Qinv": Qinv_from_Jstar(J),
            "eta_star": complex_viscosity(J, omega)}
