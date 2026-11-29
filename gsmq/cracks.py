"""
gsmq.cracks: effective elastic moduli of solids with randomly oriented penny-shaped DRY cracks
(crack density eps = N <a^3>/V), used as the relaxed/drained frame of the bulk-attenuation models.

    dilute_dry(K0, G0, eps)   first order in eps, written in COMPLIANCE form (never negative):
                              1/K = (1 + c_K eps)/K0, 1/G = (1 + c_G eps)/G0,
                              c_K = 16(1-nu^2)/(9(1-2nu)), c_G = 32(1-nu)(5-nu)/(45(2-nu)) at nu = nu0
    sc_dry(K0, G0, eps)       O'Connell & Budiansky (1974) self-consistent scheme, solved EXACTLY by
                              root-finding for the effective Poisson ratio nu(eps):
                              eps = (45/16) (nu0 - nu)(2 - nu) / ((1 - nu^2)(10 nu0 - nu(1 + 3 nu0)))
                              K/K0 = 1 - (16/9) (1-nu^2)/(1-2nu) eps,
                              G/G0 = 1 - (32/45) (1-nu)(5-nu)/(2-nu) eps;
                              moduli vanish at eps = 9/16 (nu -> 0). (The Paper-2 prototype's
                              percolation at 0.356 was a fixed-point-iteration artefact.)
    dem_dry(K0, G0, eps)      differential effective medium: dK/deps = -c_K(nu) K, dG/deps = -c_G(nu) G,
                              nu from the current K, G (no percolation at finite eps).
    crack_density_from_porosity(phi, aspect) / crack_porosity(eps, aspect)
                              penny-crack (oblate spheroid, aspect = c/a) conversion eps = 3 phi/(4 pi aspect).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

__all__ = ["poisson", "c_K", "c_G", "dilute_dry", "sc_dry", "dem_dry", "SC_PERCOLATION",
           "crack_density_from_porosity", "crack_porosity"]


def crack_density_from_porosity(phi, aspect):
    """Crack density eps = N a^3/V = 3 phi/(4 pi aspect) of penny cracks (oblate spheroids of aspect ratio c/a)
    occupying porosity phi."""
    return 3.0 * phi / (4.0 * np.pi * aspect)


def crack_porosity(eps, aspect):
    """Porosity phi = 4 pi aspect eps/3 of penny cracks of density eps and aspect ratio c/a (inverse of
    `crack_density_from_porosity`)."""
    return 4 * np.pi * aspect * eps / 3

SC_PERCOLATION = 9.0 / 16.0


def poisson(K, G):
    """Poisson ratio from (K, G)."""
    return (3 * K - 2 * G) / (2 * (3 * K + G))


def c_K(nu):
    """Dilute penny-crack bulk-compliance coefficient c_K(nu) = 16(1 - nu^2)/(9(1 - 2 nu)) (O'Connell & Budiansky 1974)."""
    return 16.0 * (1 - nu ** 2) / (9.0 * (1 - 2 * nu))


def c_G(nu):
    """Dilute penny-crack shear-compliance coefficient c_G(nu) = 32(1 - nu)(5 - nu)/(45(2 - nu))."""
    return 32.0 * (1 - nu) * (5 - nu) / (45.0 * (2 - nu))


def dilute_dry(K0, G0, eps):
    """Non-interacting dry cracks, compliance form: 1/K = (1 + c_K eps)/K0, 1/G = (1 + c_G eps)/G0 (crack
    compliances add to the host compliance; to first order K = K0(1 - c_K eps)). Crack density eps."""
    nu0 = poisson(K0, G0)
    eps = np.asarray(eps, float)
    return K0 / (1 + c_K(nu0) * eps), G0 / (1 + c_G(nu0) * eps)


def _sc_eps_of_nu(nu, nu0):
    return (45.0 / 16.0) * (nu0 - nu) * (2 - nu) / ((1 - nu ** 2) * (10 * nu0 - nu * (1 + 3 * nu0)))


def sc_dry(K0, G0, eps):
    """Exact O'Connell-Budiansky SC dry-crack moduli; returns (K, G) (zeros for eps >= 9/16)."""
    nu0 = poisson(K0, G0)
    eps = np.atleast_1d(np.asarray(eps, float))
    K = np.zeros_like(eps); G = np.zeros_like(eps)
    for i, e in enumerate(eps):
        if e <= 0:
            K[i], G[i] = K0, G0; continue
        if e >= SC_PERCOLATION:
            continue
        nu = brentq(lambda n: _sc_eps_of_nu(n, nu0) - e, 0.0, nu0, xtol=1e-15)
        K[i] = K0 * (1 - c_K(nu) * e); G[i] = G0 * (1 - c_G(nu) * e)
    return K, G


def dem_dry(K0, G0, eps):
    """Differential effective medium for dry penny cracks; returns (K, G) at the requested eps."""
    eps = np.atleast_1d(np.asarray(eps, float))
    if eps.max() <= 0.0:
        return np.full(eps.shape, float(K0)), np.full(eps.shape, float(G0))
    def rhs(_e, y):
        K, G = y; nu = poisson(K, G)
        return [-c_K(nu) * K, -c_G(nu) * G]
    sol = solve_ivp(rhs, (0.0, float(eps.max())), [K0, G0], t_eval=np.sort(eps), rtol=1e-10, atol=1e-6)
    order = np.argsort(np.argsort(eps))
    return sol.y[0][order], sol.y[1][order]
