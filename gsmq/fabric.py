"""
gsmq.fabric -- transversely isotropic (VTI) media from aligned penny cracks / melt sills, with the
CORRECT fluid-saturated low-frequency limit (anisotropic Gassmann = Brown & Korringa 1975 with an
isotropic mineral), and Thomsen parameters.

    iso_stiffness(K, G)                      6x6 Voigt stiffness
    aligned_crack_dry_vti(K0, G0, eps)       Schoenberg linear-slip: S = S_iso + Z_N e33 + Z_T (e44, e55),
                                             dry penny cracks  Z_N = 16 e (1-nu^2)/(3 E),
                                                               Z_T = 32 e (1-nu^2)/(3 (2-nu) E)
                                             (Z_T/Z_N = 2/(2-nu); Kachanov 1992 / Sayers & Kachanov 1995; = Hudson 1981 first order; verified 2026-09-25)
    anisotropic_gassmann(C_dry, K_s, K_f, phi)  C_sat = C_dry + M a a^T, a_i = 1 - sum_j C_ij/(3 K_s) (i<=3),
                                             1/M = phi/K_f + (1 - phi)/K_s - sum_{ij<=3} C_ij/(9 K_s^2)
    thomsen(C, rho)                          epsilon, gamma, delta
    backus_vti(K, mu, frac)                  Backus (1962) long-wavelength VTI stiffness of a fine layering,
                                             complex moduli allowed (correspondence principle)
    christoffel_vti(C, theta)                complex rho v^2 of qP, qSV, SH at angle theta from x3
    directional_Qinv(C, theta)               Q^-1 = Im/Re of each Christoffel eigenvalue
The prototype's 'P-anisotropy relaxes 24% -> 4%' compared the DRY frame (as the low-f limit) with the
unrelaxed saturated frame. With the saturated (Brown-Korringa) low-f limit the change is small WHEN THE
CRACKS ARE THE ONLY POROSITY; with stiff equant porosity as well (e.g. 10%), a large relaxation of P
anisotropy between the saturated low- and high-frequency limits is possible (review round 2, M11).
"""
from __future__ import annotations
import numpy as np

__all__ = ["iso_stiffness", "aligned_crack_dry_vti", "anisotropic_gassmann", "thomsen",
           "backus_vti", "christoffel_vti", "directional_Qinv"]


def iso_stiffness(K, G):
    """Isotropic 6x6 Voigt stiffness from (K, G)."""
    lam = K - 2.0 / 3.0 * G
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(3), np.arange(3)] = lam + 2 * G
    C[3, 3] = C[4, 4] = C[5, 5] = G
    return C


def aligned_crack_dry_vti(K0, G0, eps):
    """Dry VTI stiffness for cracks with normals along x3, crack density eps."""
    E = 9 * K0 * G0 / (3 * K0 + G0); nu = (3 * K0 - 2 * G0) / (2 * (3 * K0 + G0))
    ZN = 16.0 * eps * (1 - nu ** 2) / (3.0 * E)
    ZT = 32.0 * eps * (1 - nu ** 2) / (3.0 * (2 - nu) * E)
    S = np.linalg.inv(iso_stiffness(K0, G0))
    S[2, 2] += ZN; S[3, 3] += ZT; S[4, 4] += ZT
    return np.linalg.inv(S)


def anisotropic_gassmann(C_dry, K_s, K_f, phi):
    """Brown-Korringa / anisotropic Gassmann with an isotropic mineral of bulk modulus K_s."""
    C = np.asarray(C_dry, float)
    a = np.zeros(6)
    a[:3] = 1.0 - C[:3, :3].sum(axis=1) / (3.0 * K_s)
    inv_M = phi / K_f + (1.0 - phi) / K_s - C[:3, :3].sum() / (9.0 * K_s ** 2)
    return C + np.outer(a, a) / inv_M


def thomsen(C, rho=1.0):
    """Thomsen (1986) parameters epsilon, gamma, delta of a VTI stiffness (x3 symmetry axis)."""
    C = np.asarray(C, float)
    eps = (C[0, 0] - C[2, 2]) / (2 * C[2, 2])
    gam = (C[5, 5] - C[3, 3]) / (2 * C[3, 3])
    dlt = ((C[0, 2] + C[3, 3]) ** 2 - (C[2, 2] - C[3, 3]) ** 2) / (2 * C[2, 2] * (C[2, 2] - C[3, 3]))
    return dict(epsilon=float(eps), gamma=float(gam), delta=float(dlt))


def backus_vti(K, mu, frac):
    """Backus (1962) average of a fine isotropic layering (layer normal x3) -> 6x6 Voigt VTI stiffness.
    K, mu may be complex (viscoelastic layers, correspondence principle); frac are volume fractions.
        C33 = <1/(lam+2mu)>^-1,  C13 = C33 <lam/(lam+2mu)>,
        C11 = <4 mu (lam+mu)/(lam+2mu)> + C33 <lam/(lam+2mu)>^2,  C12 = C11 - 2 C66,
        C44 = C55 = <1/mu>^-1,  C66 = <mu>."""
    K = np.asarray(K, complex); mu = np.asarray(mu, complex)
    f = np.asarray(frac, float); f = f / f.sum()
    lam = K - 2.0 / 3.0 * mu; c = lam + 2.0 * mu
    avg = lambda x: np.sum(f * x)  # noqa: E731
    C33 = 1.0 / avg(1.0 / c); r = avg(lam / c)
    C11 = avg(4.0 * mu * (lam + mu) / c) + C33 * r ** 2
    C44 = 1.0 / avg(1.0 / mu); C66 = avg(mu)
    C = np.zeros((6, 6), complex)
    C[0, 0] = C[1, 1] = C11; C[2, 2] = C33
    C[0, 1] = C[1, 0] = C11 - 2.0 * C66
    C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = C33 * r
    C[3, 3] = C[4, 4] = C44; C[5, 5] = C66
    return C


def christoffel_vti(C, theta):
    """Christoffel eigenvalues rho v^2 (complex) for a VTI 6x6 stiffness, propagation at angle theta
    [rad] from the symmetry axis x3: returns (qP, qSV, SH). For complex C these are the complex plane-
    wave moduli; Q^-1 = Im/Re (see directional_Qinv)."""
    s, c = np.sin(theta), np.cos(theta)
    G11 = C[0, 0] * s ** 2 + C[3, 3] * c ** 2
    G33 = C[3, 3] * s ** 2 + C[2, 2] * c ** 2
    G13 = (C[0, 2] + C[3, 3]) * s * c
    disc = np.sqrt((G11 - G33) ** 2 + 4.0 * G13 ** 2)
    qP, qSV = 0.5 * (G11 + G33 + disc), 0.5 * (G11 + G33 - disc)
    if np.real(qSV) > np.real(qP):                     # keep the branch labels by real part
        qP, qSV = qSV, qP
    SH = C[5, 5] * s ** 2 + C[3, 3] * c ** 2
    return qP, qSV, SH


def directional_Qinv(C, theta):
    """(Q_P^-1, Q_SV^-1, Q_SH^-1) at angle theta from the symmetry axis."""
    return tuple(float(np.imag(m) / np.real(m)) for m in christoffel_vti(C, theta))
