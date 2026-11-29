"""
gsmq.squirt: grain-scale squirt flow with COUPLED bulk and shear dispersion (modified-frame form
of Gurevich, Makarynska, de Paula & Pervukhina 2010, with the Mavko & Jizba 1991 4/15 shear rule).

Microstructure: a stiff pore space (porosity phi_s, drained 'high-pressure' frame K_h, mu_h) plus
compliant penny cracks (porosity phi_c, aspect ratio a) that make the dry frame softer (K_dry, mu_dry).
At frequency w the crack fluid has an effective modulus (exp(+i w t)):

    K_f*(w) = K_f [1 - 2 I1(g)/(g I0(g))],   g = sqrt(i w / w_sq),   w_sq = a^2 K_f / (c eta)
    c = 3 (author decision 2026-09-25, following two GJI reproductions of Gurevich et al. 2010; an earlier
    version used 8, which placed the peak 8/3 lower in frequency).

(the disk-crack lubrication kernel; K_f* -> 0 drained at low f, -> K_f at high f). The MODIFIED FRAME
(cracks filled, stiff pores drained):
    1/K_mf = 1/K_h + [ 1/(1/K_dry - 1/K_h) + 1/(phi_c (1/K_f* - 1/K_s)) ]^-1
           (the -1/K_s grain term written as K_f*/(phi_c (1 - K_f*/K_s)), finite as K_f* -> 0)
    1/mu_mf = 1/mu_dry - (4/15) (1/K_dry - 1/K_mf)            (Mavko-Jizba: squirt stiffens SHEAR too)
and the saturated rock follows from Gassmann on the modified frame with the stiff porosity:
    K_sat = gassmann(K_mf, K_s, K_f, phi_s),   mu_sat = mu_mf.
Limits: w->0 gives Gassmann on the dry frame (fully relaxed); w->inf gives the Mavko-Jizba unrelaxed
frame. Both K and mu disperse and attenuate: bulk-only squirt is a misconception (survey finding 1).
This fixes the prototype observation operator's double counting (Gassmann applied to a frame that was
already fluid-stiffened; single crack population with no stiff pores has NO bulk squirt).
"""
from __future__ import annotations
import numpy as np
from scipy.special import ive
from .poro import gassmann

__all__ = ["crack_fluid_modulus", "squirt_moduli", "penny_relaxation_modulus", "omega_diffusion",
           "disk_peak_factor", "penny_gsm", "distributed_penny_gsm", "maxwell_melt_debye"]


def crack_fluid_modulus(omega, K_f, eta, aspect, c=3.0):
    """K_f*(w) = K_f [1 - 2 I1(g)/(g I0(g))], g = sqrt(i w c eta/(a^2 K_f)). Scaled Bessel functions
    (ive) avoid overflow; the ratio I1/I0 is unchanged by the common exp scaling."""
    w = np.atleast_1d(np.asarray(omega, float))
    g = np.sqrt(1j * w * c * eta / (aspect ** 2 * K_f))
    small = np.abs(g) < 1e-6
    ratio = np.where(small, 1.0 - g ** 2 / 8.0, 2.0 * ive(1, g) / (g * np.where(small, 1.0, ive(0, g))))
    return K_f * (1.0 - ratio)


def squirt_moduli(omega, *, K_dry, mu_dry, K_h, phi_c, phi_s, aspect, K_f, eta, K_s, c=3.0, mu_h=None):
    """Saturated complex (K*, mu*) with coupled squirt; see module docstring. Requires
    K_dry < K_h < K_s. `mu_h` is accepted for API compatibility but not used: the modified-frame shear
    follows from the bulk change through the Mavko-Jizba 4/15 rule."""
    if not (0 < K_dry < K_h < K_s):
        raise ValueError(f"need 0 < K_dry < K_h < K_s (got {K_dry:.3g}, {K_h:.3g}, {K_s:.3g})")
    Kfs = crack_fluid_modulus(omega, K_f, eta, aspect, c)
    inv_Kmf = 1.0 / K_h + 1.0 / (1.0 / (1.0 / K_dry - 1.0 / K_h) + Kfs / (phi_c * (1.0 - Kfs / K_s)))
    K_mf = 1.0 / inv_Kmf
    mu_mf = 1.0 / (1.0 / mu_dry - (4.0 / 15.0) * (1.0 / K_dry - inv_Kmf))
    K_sat = gassmann(K_mf, K_s, K_f, phi_s)
    return K_sat, mu_mf


def penny_relaxation_modulus(x, M_U, M_R):
    """Single penny-crack relaxation with the disk lubrication kernel, normalised frequency x = w/w_D
    (DILUTE approximation: linear interpolation in compliance; Gurevich et al. 2010 put the kernel inside
    K_f*, see squirt_moduli):
        M(x) = 1 / (1/M_U + (1/M_R - 1/M_U) Upsilon(x)),  Upsilon = 2 I1(g)/(g I0(g)),  g = sqrt(i x)
    (local variable `Phi` below).
    Broader than Debye (survey benchmark B6: peak Q^-1 = 0.0674, FWHM 1.48 decades for 36/30)."""
    x = np.atleast_1d(np.asarray(x, float))
    g = np.sqrt(1j * x)
    Phi = 2.0 * ive(1, g) / (g * ive(0, g))
    return 1.0 / (1.0 / M_U + (1.0 / M_R - 1.0 / M_U) * Phi)


# ---------------------------------------------------------------- disk-drainage kernel as an exact GSM
# Upsilon(x) = 2 I1(g)/(g I0(g)), g = sqrt(i x), x = w/w_D, has the partial-fraction (Mittag-Leffler) form
#     Upsilon(x) = sum_n (4/j_n^2) / (1 + i x / j_n^2),     j_n = zeros of J0,   sum_n 4/j_n^2 = 1,
# i.e. a retardation spectrum with POSITIVE weights: one crack (or any population of cracks) is an exact
# generalized Burgers chain, causal and passive by construction (bulk audit 2026-09-24, B2).

def omega_diffusion(aspect, eta, E_prime, K_f, c_e=4.0 / np.pi, c=3.0):
    """Diffusion rate w_D = D/a^2 of fluid pressure in a spheroidal penny crack:
        w_D = E' K_f alpha^3 / (c eta (E' alpha + c_e K_f)).
    CONVENTION: alpha is the spheroid SEMI-AXIS ratio (half-aperture / radius), the one used by the crack density
    eps = 3 phi/(4 pi alpha) and by the Sneddon storativity c_e/(E' alpha), c_e = 4/pi. The lubrication conductance
    is taken at the central full aperture 2 alpha a, k = (2 alpha a)^2/12, which gives c = 3 and makes the
    stiff-wall limit alpha^2 K_f/(3 eta) identical to the rate of the Gurevich et al. (2010) kernel with c = 3
    (`crack_fluid_modulus`). Using the mean aperture (4/3) alpha a instead gives c = 6.75: the O(1) prefactor is
    uncertain by about a factor of 2. (Before 2026-09-25 this function used 12, i.e. alpha read as full aperture /
    radius, inconsistent with c_e by a factor of 4.) This is NOT the loss-peak frequency:
    w_pk = disk_peak_factor() * w_D."""
    a = np.asarray(aspect, float)
    return E_prime * K_f * a ** 3 / (c * eta * (E_prime * a + c_e * K_f))


def disk_peak_factor():
    """nu* = argmax_x of -Im Upsilon(x) (the disk-drainage peak factor, ~6.33; close to j_1^2 = 5.78).
    A property of the Bessel kernel only (not of crack topology or nonlocal elasticity).
    NOTE: this is the peak of the kernel -Im Upsilon, NOT of Q^-1. The Q^-1 peak of a penny-crack model lies higher and
    depends on the relaxation strength (e.g. ~6.8 omega_D for M_U/M_R = 36/30), because Q^-1 = M''/M' also
    carries the dispersion of M'."""
    from scipy.optimize import minimize_scalar
    f = lambda lx: float(np.imag(2.0 * ive(1, np.sqrt(1j * np.exp(lx))) /  # noqa: E731
                             (np.sqrt(1j * np.exp(lx)) * ive(0, np.sqrt(1j * np.exp(lx))))))
    r = minimize_scalar(f, bounds=(0.0, 4.0), method="bounded", options=dict(xatol=1e-10))
    return float(np.exp(r.x))


def _bessel_modes(n):
    from scipy.special import jn_zeros
    j = jn_zeros(0, n)
    w = 4.0 / j ** 2
    w[-1] += 1.0 - w.sum()                      # residual weight to the last mode: sum rule exact
    return j, w


def penny_gsm(M_U, M_R, omega_D, n_modes=200):
    """Single penny crack (dilute), 1/M*(w) = 1/M_U + (1/M_R - 1/M_U) Upsilon(w/omega_D), as an exact GSM
    (generalized Burgers chain). Returns a GSMModel with C_u = M_U, C_relax = M_R."""
    from .core import GSMModel
    j, w = _bessel_modes(n_modes)
    dJ = (1.0 / M_R - 1.0 / M_U) * w
    return GSMModel.from_retardation(1.0 / M_U, dJ, 1.0 / (omega_D * j ** 2), name="PennyCrack")


def distributed_penny_gsm(M_U, M_R, omega_D_median, sigma_ln_aspect, *, E_prime=None, K_f=None, eta=None,
                          aspect_median=None, n_pop=61, n_modes=60, width=4.0):
    """Log-normal population of crack aspect ratios alpha (median alpha_m, ln-sd sigma), equal compliance
    share per unit ln(alpha) weight (crack density distributed log-normally), each crack draining with the
    Bessel kernel: an exact GSM (all retardation weights positive).
    Rate per population: w_D(alpha) from `omega_diffusion` when E_prime, K_f, eta, aspect_median are given
    (the full alpha dependence); otherwise the stiff-crack limit w_D ~ alpha^3 scaled to omega_D_median.
    DILUTE approximation (compliance interpolation)."""
    from .core import GSMModel
    z = np.linspace(-width, width, n_pop)
    pw = np.exp(-0.5 * z ** 2); pw /= pw.sum()
    ratio = np.exp(sigma_ln_aspect * z)                 # alpha / alpha_median
    if None not in (E_prime, K_f, eta, aspect_median):
        wD = omega_diffusion(aspect_median * ratio, eta, E_prime, K_f)
    else:
        wD = omega_D_median * ratio ** 3
    j, w = _bessel_modes(n_modes)
    dJtot = 1.0 / M_R - 1.0 / M_U
    dJ = (dJtot * pw[:, None] * w[None, :]).ravel()
    tau = (1.0 / (wD[:, None] * j[None, :] ** 2)).ravel()
    return GSMModel.from_retardation(1.0 / M_U, dJ, tau, name="DistributedPenny")


def maxwell_melt_debye(M_U, dM, tau0, tau_M):
    """Squirt with a Maxwell (viscoelastic) melt in the lubrication time, tau(w) = tau0/(1 + i w tau_M),
    i.e. M*(w) = M_U - dM/(1 + i w tau(w)), is EXACTLY a single Debye relaxation:
        M*(w) = M_U' - dM'/(1 + i w tau'),  tau' = tau0 + tau_M,  dM' = dM tau0/tau',  M_U' = M_U - dM tau_M/tau'.
    So melt viscoelasticity only renormalises tau, the strength and the unrelaxed modulus by O(tau_M/tau0);
    it produces no feature at w ~ 1/tau_M and no high-frequency roll-over (bulk audit B3, correcting the
    prototype's claim). A shear-bearing (solid-like) melt at high frequency needs an inclusion model with a
    complex melt shear modulus (bulk_mechanisms.melt_shear_modulus), not a complex viscosity in tau.
    Returns (M_U', dM', tau')."""
    tp = tau0 + tau_M
    return M_U - dM * tau_M / tp, dM * tau0 / tp, tp
