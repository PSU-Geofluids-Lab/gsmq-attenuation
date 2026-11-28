"""
gsmq.poro -- poroelastic closures and wave-induced-flow (WIFF) models for the BULK channel.

Convention: exp(+i w t); complex moduli M* = M' + i M'' with M'' >= 0; Q^-1 = M''/M'.
(Several source papers use exp(-i w t); formulas below are already converted.)

Closures (one implementation each; the Paper-2 prototypes carried several inconsistent copies):
    biot_modulus, gassmann, brown_korringa, wood, gassmann_wood, gassmann_hill, biot_frequency
Frequency-dependent models:
    layered_wiff_modulus     exact periodic two-layer P-wave (plane-strain) modulus (White 1975 /
                             Norris 1993 class), symmetric-layer closed form (well conditioned)
    layered_wiff_limits      relaxed/unrelaxed (Norris) limits H_R, H_U
    johnson_patchy_modulus   Johnson (2001) branch-point patchy-saturation model
    johnson_patchy_saturation  the same between the Gassmann-Wood and Gassmann-Hill limits of a rock with
                             water saturation S_w (limits computed here)
    johnson_params_from_layering  tau, zeta of Johnson's form from the low- and high-frequency asymptotes of the
                             exact periodic layering (layered_wiff_modulus), with the same limits:
                               K_GH - K ~ dK/sqrt(i w tau)  (w -> inf)  ->  tau = |dK/(H_U - H(w_hi))|^2/w_hi
                               K - K_GW ~ i w tau dK/(2 zeta) (w -> 0)  ->  zeta = dK tau w_lo/(2 Im H(w_lo))
    Layer / PoroLayer        parameter container with storage S = alpha^2/H + 1/M and D = kappa/eta
Benchmarks B2-B5 and B9 are those of the Paper II Supporting Information (tests/test_poro_bulk.py).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

__all__ = ["layered_wiff_fd", "biot_modulus", "gassmann", "gassmann_dry", "frame_from_velocities", "brown_korringa", "wood", "gassmann_wood", "gassmann_hill",
           "biot_frequency", "PoroLayer", "layered_wiff_modulus", "layered_wiff_limits",
           "johnson_patchy_modulus", "johnson_patchy_saturation", "johnson_params_from_layering", "Qinv"]


def Qinv(M):
    """Q^-1 = Im M / Re M of a complex modulus (array)."""
    M = np.asarray(M, complex)
    return M.imag / M.real


def biot_modulus(alpha_B, phi, K_s, K_f):
    """1/M = (alpha_B - phi)/K_s + phi/K_f."""
    return 1.0 / ((alpha_B - phi) / K_s + phi / K_f)


def gassmann(K_dry, K_s, K_f, phi):
    """Undrained (Gassmann) bulk modulus K_dry + alpha^2 M, alpha = 1 - K_dry/K_s."""
    a = 1.0 - K_dry / K_s
    return K_dry + a ** 2 * biot_modulus(a, phi, K_s, K_f)


def gassmann_dry(K_sat, K_s, K_f, phi):
    """Inverse of `gassmann`: the drained modulus K_dry whose Gassmann modulus with fluid K_f is K_sat,
    K_dry = [K_sat (phi K_s/K_f + 1 - phi) - K_s] / [phi K_s/K_f + K_sat/K_s - 1 - phi]
    (solve K_sat = K_dry + (1 - K_dry/K_s)^2 / [(1 - K_dry/K_s - phi)/K_s + phi/K_f] for K_dry; it is linear in K_dry).
    Ill-conditioned when K_sat -> K_s at small phi: K_dry then follows K_sat closely and depends more on K_s than
    on phi."""
    x = phi * K_s / K_f
    return (K_sat * (x + 1.0 - phi) - K_s) / (x + K_sat / K_s - 1.0 - phi)


def frame_from_velocities(V_P, V_S, rho, K_s, K_f, phi):
    """Drained frame (K_dry, G_dry) of a fluid-saturated rock from its relaxed velocities: G_dry = G_sat = rho V_S^2
    (Gassmann leaves shear unchanged), K_sat = rho (V_P^2 - 4/3 V_S^2), K_dry = gassmann_dry(K_sat, K_s, K_f, phi).
    Raises ValueError unless 0 < K_dry <= K_sat < K_s and G_dry > 0 (a frame cannot be stiffer than its grains)."""
    G = rho * V_S ** 2
    K_sat = rho * (V_P ** 2 - 4.0 / 3.0 * V_S ** 2)
    if not K_sat < K_s:
        raise ValueError(f"K_sat = {K_sat / 1e9:.1f} GPa >= K_s = {K_s / 1e9:.1f} GPa")
    K_dry = gassmann_dry(K_sat, K_s, K_f, phi)
    if not (0.0 < K_dry <= K_sat and G > 0.0):
        raise ValueError(f"inconsistent frame: K_dry = {K_dry / 1e9:.2f} GPa, K_sat = {K_sat / 1e9:.2f} GPa")
    return float(K_dry), float(G)


def brown_korringa(K_dry, K_s, K_f, phi, K_phi):
    """Brown & Korringa (1975) undrained modulus with an unjacketed pore modulus K_phi (K_phi = K_s
    recovers Gassmann): 1/K_u = 1/K_dry - x^2/(x + phi(1/K_f - 1/K_phi)), x = 1/K_dry - 1/K_s."""
    x = 1.0 / K_dry - 1.0 / K_s
    return 1.0 / (1.0 / K_dry - x ** 2 / (x + phi * (1.0 / K_f - 1.0 / K_phi)))


def wood(S_w, K_w, K_g):
    """Reuss (Wood) fluid mixture modulus."""
    return 1.0 / (S_w / K_w + (1.0 - S_w) / K_g)


def gassmann_wood(K_dry, K_s, phi, S_w, K_w, K_g):
    """Uniform (fine-scale) saturation: Gassmann with the Wood fluid -- the low-frequency bound."""
    return gassmann(K_dry, K_s, wood(S_w, K_w, K_g), phi)


def gassmann_hill(K_dry, K_s, phi, S_w, K_w, K_g, mu):
    """Patchy (coarse) saturation: Hill average of the P-wave moduli of the two fully saturated
    end-members (shear modulus mu unchanged) -- the high-frequency bound (Mavko & Mukerji 1998)."""
    Mw = gassmann(K_dry, K_s, K_w, phi) + 4.0 / 3.0 * mu
    Mg = gassmann(K_dry, K_s, K_g, phi) + 4.0 / 3.0 * mu
    return 1.0 / (S_w / Mw + (1.0 - S_w) / Mg) - 4.0 / 3.0 * mu


def biot_frequency(eta_f, phi, rho_f, kappa, tortuosity=1.0):
    """Biot characteristic frequency f_c = eta phi / (2 pi rho_f kappa alpha_inf) [Hz]."""
    return eta_f * phi / (2.0 * np.pi * rho_f * kappa * tortuosity)


@dataclass
class PoroLayer:
    """One layer of a periodic poroelastic stack under normally incident P (plane strain).
    H = drained P-wave modulus, alpha_B, M = Biot modulus, kappa, eta_f. Derived: storage
    S = alpha^2/H + 1/M (the flow-rate storage, NOT 1/M alone), D = kappa/eta_f, H_u = H + alpha^2 M."""
    H: float
    alpha_B: float
    M: float
    kappa: float
    eta_f: float

    @property
    def S(self):
        return self.alpha_B ** 2 / self.H + 1.0 / self.M

    @property
    def D(self):
        return self.kappa / self.eta_f

    @property
    def H_u(self):
        return self.H + self.alpha_B ** 2 * self.M

    @classmethod
    def from_moduli(cls, K_dry, G_dry, K_s, K_f, phi, kappa, eta_f):
        """Layer from drained moduli (K_dry, G_dry), grain and fluid bulk moduli, porosity, permeability and fluid viscosity (alpha_B = 1 - K_dry/K_s)."""
        a = 1.0 - K_dry / K_s
        return cls(H=K_dry + 4.0 / 3.0 * G_dry, alpha_B=a, M=biot_modulus(a, phi, K_s, K_f),
                   kappa=kappa, eta_f=eta_f)


def layered_wiff_limits(f1, L1: PoroLayer, L2: PoroLayer):
    """Relaxed H_R (pressure equilibrated across layers) and unrelaxed H_U (each layer undrained)
    P-wave moduli of the periodic stack (Norris 1993)."""
    f2 = 1.0 - f1
    mi = f1 / L1.H + f2 / L2.H
    ma = f1 * L1.alpha_B / L1.H + f2 * L2.alpha_B / L2.H
    mS = f1 * L1.S + f2 * L2.S
    return 1.0 / (mi - ma ** 2 / mS), 1.0 / (f1 / L1.H_u + f2 / L2.H_u)


def layered_wiff_modulus(omega, period, f1, L1: PoroLayer, L2: PoroLayer):
    """Exact complex P-wave modulus of a periodic two-layer poroelastic stack (layer thicknesses
    f1*period and (1-f1)*period), quasi-static, normal incidence: total stress uniform through the stack
    (1-D momentum balance), result per unit mean strain. Pressure in each layer is
    written symmetric about its mid-plane, reducing the problem to two unknowns fixed by continuity
    of pressure and flux at the interface (well conditioned at every frequency; this replaces the
    prototype's ill-conditioned 4x4 system). Low-f slope Q ~ w, high-f slope Q ~ w^-1/2."""
    w = np.atleast_1d(np.asarray(omega, float))
    La, Lb = f1 * period, (1.0 - f1) * period
    k1 = np.sqrt(1j * w * L1.S / L1.D); k2 = np.sqrt(1j * w * L2.S / L2.D)
    pp1 = -L1.alpha_B / (L1.H * L1.S); pp2 = -L2.alpha_B / (L2.H * L2.S)   # undrained p per unit total stress
    t1, t2 = np.tanh(k1 * La / 2), np.tanh(k2 * Lb / 2)
    A1 = (pp2 - pp1) / (1.0 + (L1.D * k1 * t1) / (L2.D * k2 * t2))
    A2 = A1 + pp1 - pp2
    m1 = pp1 + A1 * 2 * t1 / (k1 * La)
    m2 = pp2 + A2 * 2 * t2 / (k2 * Lb)
    compl = f1 * (1 + L1.alpha_B * m1) / L1.H + (1 - f1) * (1 + L2.alpha_B * m2) / L2.H
    # with p ~ exp(+i w t): i w S p = D p'' -> k = sqrt(i w S/D); this yields Im H >= 0 directly
    return 1.0 / compl


def layered_wiff_fd(omega, period, f1, L1: PoroLayer, L2: PoroLayer, N=2000, sigma=1.0):
    """Independent finite-difference check of `layered_wiff_modulus` (ported from the Paper-2 prototype
    mesoscopic_wiff_upscaling.py). Uniform total stress sigma per layer (1-D quasi-static); pressure
    diffusion with an elastic-mismatch source,
        D p'' - i w S p = i w (alpha/H) sigma,     eps = (sigma + alpha p)/H,
    periodic cell, flux-conservative harmonic-mean faces; H*(w) = sigma/<eps>. Also returns the
    time-averaged Darcy dissipation <|q|^2/D>/2 per unit volume for the energy balance
        (1/2) w Im(H*) |<eps>|^2 = <eta |q|^2 / (2 kappa)>.
    Corner frequency (bulk audit B4): set by the layer whose pressure must relax (usually the stiff matrix)
    and ITS half-thickness l:  f_c ~ (pi^2/4) D_hyd/(2 pi l^2),  D_hyd = kappa/(eta S) -- not by the band.
    Returns (H*, dissipation) arrays over omega."""
    import scipy.sparse as sps
    import scipy.sparse.linalg as spla
    w = np.atleast_1d(np.asarray(omega, float))
    x = (np.arange(N) + 0.5) / N * period
    in1 = x < f1 * period
    D = np.where(in1, L1.D, L2.D); S = np.where(in1, L1.S, L2.S)
    aB = np.where(in1, L1.alpha_B, L2.alpha_B); H = np.where(in1, L1.H, L2.H)
    h = period / N
    Dp = np.roll(D, -1); Df = 2 * D * Dp / (D + Dp)            # face i+1/2
    Dm = np.roll(Df, 1)                                         # face i-1/2
    Hs, diss = np.empty(w.size, complex), np.empty(w.size)
    for k, wk in enumerate(w):
        A = sps.diags([-(Df + Dm) / h ** 2 - 1j * wk * S, Df[:-1] / h ** 2, Dm[1:] / h ** 2], [0, 1, -1],
                      shape=(N, N), format="lil", dtype=complex)
        A[0, N - 1] = Dm[0] / h ** 2; A[N - 1, 0] = Df[N - 1] / h ** 2
        pr = spla.spsolve(A.tocsc(), 1j * wk * (aB / H) * sigma)
        eb = np.mean((sigma + aB * pr) / H)
        Hs[k] = sigma / eb
        q = -Df * (np.roll(pr, -1) - pr) / h                    # D = kappa/eta, so eta|q|^2/kappa = |q|^2/D
        diss[k] = 0.5 * np.mean(np.abs(q) ** 2 / Df)
    return Hs, diss


def johnson_patchy_modulus(omega, K_GW, K_GH, tau, zeta):
    """Johnson (2001) patchy-saturation bulk modulus (branch-point form), exp(+i w t):
        K(w) = K_GH - (K_GH - K_GW) / (1 - zeta + zeta sqrt(1 + i w tau / zeta^2)).
    Limits K(0) = K_GW (Gassmann-Wood), K(inf) = K_GH (Gassmann-Hill). tau and zeta encode patch
    size/shape (zeta = 1 is Debye-like at low f; the branch point gives the w^-1/2 high-f tail)."""
    w = np.atleast_1d(np.asarray(omega, float))
    return K_GH - (K_GH - K_GW) / (1.0 - zeta + zeta * np.sqrt(1.0 + 1j * w * tau / zeta ** 2))


def johnson_patchy_saturation(omega, K_dry, G_dry, K_s, phi, S_w, K_w, K_g, tau, zeta):
    """Johnson (2001) patchy-saturation bulk modulus between the Gassmann-Wood (uniform, low-frequency) and
    Gassmann-Hill (patchy, high-frequency) limits of a rock with drained moduli (K_dry, G_dry), grain modulus
    K_s, porosity phi and water saturation S_w (the rest gas/CO2 of modulus K_g). tau, zeta: patch time and shape
    (`johnson_params_from_layering` gives them for periodic layers)."""
    Kgw = gassmann_wood(K_dry, K_s, phi, S_w, K_w, K_g)
    Kgh = gassmann_hill(K_dry, K_s, phi, S_w, K_w, K_g, G_dry)
    return johnson_patchy_modulus(omega, Kgw, Kgh, tau, zeta)


def johnson_params_from_layering(period, S_w, L_w: PoroLayer, L_g: PoroLayer, K_GW, K_GH, w_lo=1e-7, w_hi=1e10):
    """tau, zeta of Johnson's form fitted to the exact periodic two-layer solution (layer fractions S_w, 1 - S_w,
    `layered_wiff_modulus`) from its asymptotes (module docstring): the high-frequency branch-point tail sets tau
    (evaluated at w_hi), the low-frequency Debye slope sets zeta (at w_lo). K_GW, K_GH: the limits of the Johnson
    form (`gassmann_wood`, `gassmann_hill`); the layered unrelaxed limit H_U is `layered_wiff_limits`.
    Returns (tau, zeta)."""
    HR, HU = layered_wiff_limits(S_w, L_w, L_g)
    dK = K_GH - K_GW
    Hl = layered_wiff_modulus(w_lo, period, S_w, L_w, L_g)[0]
    Hh = layered_wiff_modulus(w_hi, period, S_w, L_w, L_g)[0]
    tau = abs(dK / (HU - Hh)) ** 2 / w_hi                      # K_GH - K ~ dK / sqrt(i w tau)
    zeta = dK * tau * w_lo / (2 * Hl.imag)                      # K - K_GW ~ i w tau dK / (2 zeta)
    return tau, zeta
