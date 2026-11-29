"""
gsmq.texture: melt texture (grain-boundary contiguity, pocket shape) and how it enters the GSM.

Texture enters the attenuation of partially molten rock in two places, and only there:
  1. STRENGTH.  Contiguity psi (the solid-solid fraction of grain-boundary area) sets the drained skeleton
     moduli (K_sk, G_sk). Together with the melt modulus these fix the RELAXED limit (melt pressure equilibrated
     through the pore network) and the UNRELAXED limit (each melt pocket isolated, undrained). Their difference
     is the relaxation strength Delta = C_u - C_r of the melt-squirt modes.
  2. TIME.  The shape of the melt pockets (aspect ratio alpha; tubules alpha ~ 0.1-1, grain-boundary films
     alpha << 0.1) sets the pressure-diffusion rate w_D(alpha) of each pocket (gsmq.squirt.omega_diffusion), i.e.
     WHERE in frequency that strength is released.
Everything downstream is the standard GSM machinery: the relaxation between the two limits is built with the
disk-drainage kernel as an exact positive retardation series (gsmq.squirt.distributed_penny_gsm), so it is causal,
passive and obeys the sum rule whatever texture law is chosen.

Contiguity laws (`contiguity(phi, law=...)`):
  "equilibrium" (DEFAULT, author decision 2026-09-25): textural-equilibrium contiguity for a ~30 deg dihedral angle,
      the 3-D numerical fit of Wimert & Hier-Majumder (2012, JGR 117, B04203, eq. 30 and Table 3):
          psi = p1 phi^5 + p2 phi^4 + p3 phi^3 + p4 phi^2 + p5 phi + 1,
          (p1..p5) = (-8065, 6149, -1778, 249.0, -19.77)
      (signs recovered from the requirements psi(0) = 1 and a monotonic decrease to disaggregation near 0.25; the
      magnitudes are the published values). Fitted on 0.05 <= phi <= 0.25 and agreeing with the tetrakaidecahedral
      geometry of von Bargen & Waff (1986) below 0.05; used below 0.05 as the paper's extrapolated fit; zero beyond
      disaggregation.
  "sqrt": psi = 1 - A(theta) sqrt(phi), A = 1.5 + 2(1 - sin theta) (earlier v2 form; square-root drop of
      equilibrium tube networks, coefficients illustrative).
  "power": psi = (1 - phi)^m, m = 1 + 4.5 cos^2 theta (Paper-2 prototypes; nearly linear at small phi).
Skeleton moduli: K_sk = K_s psi^n_K, G_sk = G_s psi^n_G. The exponent is CALIBRATED by default (n = None): it is
chosen so that the closure reproduces the small-melt softening of Takei's equilibrium-geometry model,
Delta G/G = Lambda phi with Lambda = 4 (Yamauchi & Takei 2024; the c_mu of Paper 1) at phi_ref = 1%, for whichever
contiguity law is used. This matters: contiguity falls fast with melt, but the remaining contacts keep carrying load,
so moduli fall much more slowly -- an uncalibrated n ~ 1-2 on the equilibrium contiguity overstates the drained
shear softening several-fold (43% vs 8% at 2% melt). The same n is used for K (assumption). VALIDITY: the
calibrated closure is anchored at small melt fractions; near disaggregation (psi -> 0) a small n keeps a finite
modulus until psi is exactly zero, so results within a few per cent of disaggregation are not meaningful.
"""
from __future__ import annotations
import numpy as np
from .squirt import omega_diffusion, _bessel_modes

__all__ = ["WHM12_COEFFS", "LAMBDA_TAKEI", "contiguity", "calibrated_exponent", "skeleton_moduli", "pockets",
           "melt_limits", "drainage_rates", "melt_squirt_gsm", "melt_squirt_Qinv", "plane_strain_modulus"]

LAMBDA_TAKEI = 4.0      # small-melt shear softening Delta G/G = Lambda phi (Yamauchi & Takei 2024; Paper 1 c_mu)

WHM12_COEFFS = (-8065.0, 6149.0, -1778.0, 249.0, -19.77, 1.0)   # Wimert & Hier-Majumder (2012) Table 3


def contiguity(phi, law="equilibrium", dihedral_deg=30.0):
    """Grain-boundary contiguity psi(phi) in [0, 1] (see module docstring for the laws)."""
    phi = np.clip(np.asarray(phi, float), 0.0, 1.0)
    if law == "equilibrium":
        psi = np.polyval(WHM12_COEFFS, phi)
        dis = _whm12_disaggregation()
        return np.where(phi >= dis, 0.0, np.clip(psi, 0.0, 1.0))
    if law == "sqrt":
        th = np.deg2rad(dihedral_deg)
        return np.clip(1.0 - (1.5 + 2.0 * (1.0 - np.sin(th))) * np.sqrt(phi), 0.0, 1.0)
    if law == "power":
        m = 1.0 + 4.5 * np.cos(np.deg2rad(dihedral_deg)) ** 2
        return np.clip((1.0 - phi) ** m, 0.0, 1.0)
    raise ValueError("law must be 'equilibrium', 'sqrt' or 'power'")


def _whm12_disaggregation():
    """Smallest positive root of the WHM12 polynomial (disaggregation melt fraction, ~0.24)."""
    r = np.roots(WHM12_COEFFS)
    r = r[np.isreal(r)].real
    r = r[(r > 0.05) & (r < 0.5)]
    return float(r.min())


def calibrated_exponent(law="equilibrium", dihedral_deg=30.0, Lambda=LAMBDA_TAKEI, phi_ref=0.01):
    """n such that psi(phi_ref)^n = 1 - Lambda phi_ref (Takei-model small-melt softening)."""
    return float(np.log(1.0 - Lambda * phi_ref) / np.log(contiguity(phi_ref, law, dihedral_deg)))


def skeleton_moduli(K_s, G_s, phi, law="equilibrium", dihedral_deg=30.0, n_K=None, n_G=None, Lambda=LAMBDA_TAKEI):
    """Drained skeleton moduli from contiguity: K_sk = K_s psi^n_K, G_sk = G_s psi^n_G. n = None: calibrated
    exponent (see module docstring); a number overrides it (used to show the sensitivity)."""
    psi = contiguity(phi, law, dihedral_deg)
    nc = calibrated_exponent(law, dihedral_deg, Lambda)
    nK = nc if n_K is None else n_K; nG = nc if n_G is None else n_G
    return K_s * psi ** nK, G_s * psi ** nG


def plane_strain_modulus(K_s, G_s):
    """Plane-strain Young's modulus E' = E/(1 - nu^2) = 2 G (1 + nu)/(1 - nu^2) of the solid (crack-opening stiffness)."""
    nu = (3 * K_s - 2 * G_s) / (2 * (3 * K_s + G_s))
    return 2 * G_s * (1 + nu) / (1 - nu ** 2)


_plane_strain_modulus = plane_strain_modulus         # old private name (kept for existing callers)


def pockets(phi, aspect_median, sigma_ln_aspect=0.0, film_fraction=0.0, aspect_film=1e-3, n_pop=41, width=4.0):
    """Discrete melt-pocket populations: (phi_k, alpha_k). A fraction 1 - f of the melt is log-normal in aspect ratio
    about `aspect_median` (ln-sd sigma), a fraction f = film_fraction about `aspect_film` (same sigma). sigma = 0
    gives one bin per population. alpha = spheroid semi-axis ratio (the convention of squirt.omega_diffusion)."""
    if sigma_ln_aspect > 0:
        z = np.linspace(-width, width, n_pop); pw = np.exp(-0.5 * z ** 2); pw /= pw.sum()
        r = np.exp(sigma_ln_aspect * z)
    else:
        pw, r = np.array([1.0]), np.array([1.0])
    f = float(film_fraction)
    ph, al = [], []
    for share, a0 in ((1.0 - f, aspect_median), (f, aspect_film)):
        if share > 0:
            ph.append(phi * share * pw); al.append(a0 * r)
    return np.concatenate(ph), np.concatenate(al)


def melt_limits(phi, K_s, G_s, K_m, aspect_median=0.1, sigma_ln_aspect=0.0, film_fraction=0.0, aspect_film=1e-3,
                E_prime=None, n_pop=41, **kw):
    """Relaxed and unrelaxed moduli of a melt-bearing aggregate from its texture, for ANY mix of pocket shapes.

    STRENGTH of the skeleton: the calibrated contiguity closure gives the drained excess compliance
    dS = 1/K_sk - 1/K_s (law, dihedral_deg, n_K, n_G, Lambda via **kw). It is shared among the pocket bins
    (`pockets`) in proportion to phi_k g(alpha_k), g = c_e/(E' alpha) + (3K_s + 4G_s)/(4 G_s K_s): the dilute
    compliance per unit porosity of a spheroidal pocket (crack-opening term + equant-pore term), so thin pockets carry
    more of it. With b_k = phi_k (1/K_m - 1/K_s) (melt minus grain compressibility, as in Gassmann):
      RELAXED (melt pressure uniform): 1/K_R = 1/K_s + [1/dS + 1/b]^-1  (= Gassmann), G_R = G_sk.
      UNRELAXED (every pocket isolated and undrained): 1/K_U = 1/K_s + sum_k [1/dS_k + 1/b_k]^-1, and the Mavko &
      Jizba (1991) shear stiffening restricted to the crack-like part of each bin's compliance,
      1/G_U = 1/G_sk - (4/15) sum_k dS_k^crack B_k,  B_k = dS_k/(dS_k + b_k) (the bin's undrained pressure ratio).
    Because x y/(x + y) is concave and homogeneous of degree one, sum_k [1/dS_k + 1/b_k]^-1 <= [1/dS + 1/b]^-1, so
    K_U >= K_R always, with EQUALITY iff every bin has the same compliance per unit porosity (identical pockets):
    bulk squirt needs a spread of pocket compliance (shape spread, films + tubules), shear squirt does not.
    The limits are continuous in film_fraction and sigma. Per-bin strengths (for the spectrum):
      bulk  d_k = dS_k (B_k - B_R) (> 0: the bin expels melt on compression; sum = 1/K_R - 1/K_U),
      shear e_k = (4/15) dS_k^crack B_k.
    storage_scale s = dS / sum_k phi_k g(alpha_k): the factor by which the calibrated skeleton holds less compliance
    than the dilute pockets would (s ~ 1e-2 for films). By reciprocity a pocket's storage (volume change per unit
    melt pressure) is its assigned compliance, so the consistent drainage rate uses the crack-opening storage
    s c_e/(E' alpha) rather than the dilute c_e/(E' alpha) (`drainage_rates`; final review 2026-11-27).
    Returns dict(K_R, G_R, K_U, G_U, psi, phi_k, alpha_k, d_bulk, e_shear, storage_scale)."""
    phi = float(phi)
    law = kw.get("law", "equilibrium"); th = kw.get("dihedral_deg", 30.0)
    ph_k, al_k = pockets(phi, aspect_median, sigma_ln_aspect, film_fraction, aspect_film, n_pop)
    empty = dict(phi_k=ph_k, alpha_k=al_k, d_bulk=np.zeros_like(ph_k), e_shear=np.zeros_like(ph_k), storage_scale=1.0)
    if phi <= 0.0:
        return dict(K_R=K_s, G_R=G_s, K_U=K_s, G_U=G_s, psi=1.0, **empty)
    K_sk, G_sk = (float(x) for x in skeleton_moduli(K_s, G_s, phi, **kw))
    if K_sk <= 0.0:                                   # disaggregated: suspension, no shear strength
        K_R = 1.0 / (phi / K_m + (1 - phi) / K_s)
        return dict(K_R=K_R, G_R=0.0, K_U=K_R, G_U=0.0, psi=0.0, **empty)
    Ep = E_prime if E_prime is not None else _plane_strain_modulus(K_s, G_s)
    c_e = 4.0 / np.pi
    g_crack = c_e / (Ep * al_k); g = g_crack + (3 * K_s + 4 * G_s) / (4 * G_s * K_s)
    dS = 1.0 / K_sk - 1.0 / K_s
    dS_k = dS * ph_k * g / np.sum(ph_k * g)
    b_k = ph_k * (1.0 / K_m - 1.0 / K_s); b = float(b_k.sum())
    B_k = dS_k / (dS_k + b_k); B_R = dS / (dS + b)
    K_R = 1.0 / (1.0 / K_s + 1.0 / (1.0 / dS + 1.0 / b))
    K_U = 1.0 / (1.0 / K_s + np.sum(1.0 / (1.0 / dS_k + 1.0 / b_k)))
    e_k = (4.0 / 15.0) * dS_k * (g_crack / g) * B_k
    G_U = 1.0 / (1.0 / G_sk - e_k.sum())
    return dict(K_R=float(K_R), G_R=G_sk, K_U=float(K_U), G_U=float(G_U), psi=float(contiguity(phi, law, th)),
                phi_k=ph_k, alpha_k=al_k, d_bulk=dS_k * (B_k - B_R), e_shear=e_k,
                storage_scale=float(dS / np.sum(ph_k * g)))


def drainage_rates(L, eta_m, E_prime, K_m, storage="assigned"):
    """Pressure-diffusion rates w_D of the pocket bins of `melt_limits` output L. storage="assigned" (default) uses
    the crack-opening storage of the compliance each bin is assigned, s c_e/(E' alpha) with s = L["storage_scale"],
    so strength and rate refer to the same pocket; storage="dilute" uses the isolated-crack value c_e/(E' alpha)
    (the form used before 2026-11-27, kept for comparison). The conductance (aperture^3) is geometric in both."""
    if storage == "assigned":
        c_e = (4.0 / np.pi) * L.get("storage_scale", 1.0)
    elif storage == "dilute":
        c_e = 4.0 / np.pi
    else:
        raise ValueError("storage must be 'assigned' or 'dilute'")
    return omega_diffusion(L["alpha_k"], eta_m, E_prime, K_m, c_e=c_e)


def _channel_retardation(U, R, weights, wD, j, wj):
    """Retardation spectrum (J_U, dJ, tau) of the melt squirt in one modulus (bulk or shear) between the unrelaxed U
    and relaxed R moduli:
    the relaxing compliance 1/R - 1/U shared among the pocket bins in proportion to max(weights, 0), each bin
    draining with the disk kernel (Bessel modes j, weights wj) at its rate wD. None if there is no relaxation."""
    wts = np.maximum(np.asarray(weights, float), 0.0)
    if U <= 0.0 or (U - R) <= 1e-9 * U or wts.sum() <= 0.0:
        return None
    wts = wts / wts.sum()
    dJ = (1.0 / R - 1.0 / U) * np.outer(wts, wj).ravel()
    tau = (1.0 / np.outer(wD, j ** 2)).ravel()
    return 1.0 / U, dJ, tau


def melt_squirt_gsm(phi, K_s, G_s, K_m, eta_m, aspect_median, sigma_ln_aspect=1.0, E_prime=None,
                    film_fraction=0.0, aspect_film=1e-3, n_pop=41, n_modes=40, storage="assigned", **kw):
    """Melt squirt between the textural limits (`melt_limits`) as two exact GSMs (bulk and shear, compliance form).
    The relaxing compliance 1/C_R - 1/C_U of each modulus is distributed over the pocket bins with positive weights
    (bulk: the bins that expel melt, max(d_k, 0); shear: e_k), and each bin drains with the disk kernel at
    w_D(alpha_k) (`squirt.omega_diffusion`, rate-limited by the draining pocket). A modulus with no relaxation
    (e.g. bulk for identical pockets) is returned as an elastic GSM. Returns (gsm_K, gsm_G, limits).
    For Q^-1 only, `melt_squirt_Qinv` evaluates the same spectra directly (much faster)."""
    from .core import GSMModel
    L = melt_limits(phi, K_s, G_s, K_m, aspect_median, sigma_ln_aspect, film_fraction, aspect_film, E_prime, n_pop, **kw)
    Ep = E_prime if E_prime is not None else _plane_strain_modulus(K_s, G_s)
    wD = drainage_rates(L, eta_m, Ep, K_m, storage)
    j, wj = _bessel_modes(n_modes)

    def one(U, R, weights, label):
        spec = _channel_retardation(U, R, weights, wD, j, wj)
        if spec is None:
            return GSMModel.from_spectrum([1.0], [0.0], C_u=max(U, 1e-30), name=f"elastic ({label}, no squirt strength)")
        JU, dJ, tau = spec
        keep = dJ > 1e-14 * dJ.sum()
        return GSMModel.from_retardation(JU, dJ[keep], tau[keep], name=f"MeltSquirt({label})")
    return one(L["K_U"], L["K_R"], L["d_bulk"], "bulk"), one(L["G_U"], L["G_R"], L["e_shear"], "shear"), L


def melt_squirt_Qinv(f, phi, K_s, G_s, K_m, eta_m, aspect_median, sigma_ln_aspect=1.0, film_fraction=0.0,
                     aspect_film=1e-3, E_prime=None, n_pop=41, n_modes=40, storage="assigned", **kw):
    """(Q_K^-1(f), Q_S^-1(f)) of `melt_squirt_gsm` with the same arguments, evaluated directly from the retardation
    (compliance) spectrum, J(w) = J_U + sum_k dJ_k/(1 + i w tau_k), Q^-1 = -Im J/Re J, instead of converting it to a
    relaxation spectrum (~10^3 times faster; same physics; agrees with melt_squirt_gsm to ~1e-10 relative, the
    difference being the gsm's pruning of modes below 1e-14 of the strength and its eigen-solution). f in Hz.
    A modulus with no relaxation returns zeros. Used for the Paper-2 Hawaii fits (repro/paper2/hawaii_fit.py)."""
    L = melt_limits(phi, K_s, G_s, K_m, aspect_median, sigma_ln_aspect, film_fraction, aspect_film, E_prime, n_pop, **kw)
    Ep = E_prime if E_prime is not None else _plane_strain_modulus(K_s, G_s)
    wD = drainage_rates(L, eta_m, Ep, K_m, storage)
    j, wj = _bessel_modes(n_modes)
    w = 2 * np.pi * np.atleast_1d(np.asarray(f, float))
    out = []
    for U, R, wts in ((L["K_U"], L["K_R"], L["d_bulk"]), (L["G_U"], L["G_R"], L["e_shear"])):
        spec = _channel_retardation(U, R, wts, wD, j, wj)
        if spec is None:
            out.append(np.zeros_like(w)); continue
        JU, dJ, tau = spec
        J = JU + np.sum(dJ[None, :] / (1.0 + 1j * w[:, None] * tau[None, :]), axis=1)
        out.append(-J.imag / J.real)
    return out[0], out[1]
