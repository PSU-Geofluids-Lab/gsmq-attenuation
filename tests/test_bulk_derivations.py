"""Derivation checks ported from the Paper-2 prototype (verify_derivations.py), keeping only the ones
that are NOT self-referential (bulk audit B2: several prototype checks compared an expression with
itself). Each check here compares an independent derivation with the gsmq implementation."""
import numpy as np
import sympy as sp
from scipy.special import ive
import gsmq
from gsmq.squirt import omega_diffusion
from gsmq.poro import PoroLayer, gassmann


def test_zener_peak_location_height_width_against_gsm():
    MU, MR = 36e9, 30e9
    m = gsmq.GSMModel.from_spectrum([1.0], [MU - MR], C_u=MU)
    x = np.logspace(-4, 4, 200001); q = m.Qinv(x)
    i = q.argmax()
    assert np.isclose(x[i], np.sqrt(MR / MU), rtol=1e-3)                     # w tau = sqrt(M_R/M_U)
    assert np.isclose(q[i], (MU - MR) / (2 * np.sqrt(MR * MU)), rtol=1e-8)
    h = q >= q[i] / 2
    assert np.isclose(np.log10(x[h][-1] / x[h][0]), 2 * np.log10(2 + np.sqrt(3)), atol=1e-3)


def test_bessel_integral_and_kernel_limits():
    r, a, g = sp.symbols("r a gamma", positive=True)
    lhs = sp.integrate(sp.besseli(0, g * r) * r, (r, 0, a))
    assert sp.simplify(lhs - a / g * sp.besseli(1, g * a)) == 0
    Phi = lambda xx: 2 * ive(1, np.sqrt(1j * xx)) / (np.sqrt(1j * xx) * ive(0, np.sqrt(1j * xx)))  # noqa: E731
    assert abs(Phi(1e-8) - 1) < 1e-8 and abs(Phi(1e10)) < 1e-4


def test_undrained_pressure_and_gassmann_uniaxial():
    Kd, Gd, Ks, Kf, phi = 20e9, 15e9, 50e9, 2.2e9, 0.1
    L = PoroLayer.from_moduli(Kd, Gd, Ks, Kf, phi, 1e-15, 1e-3)
    # undrained: zeta = alpha eps + p/M = 0 with sigma = H eps - alpha p  ->  H_u = H + alpha^2 M
    assert np.isclose(L.H_u, gassmann(Kd, Ks, Kf, phi) + 4 / 3 * Gd, rtol=1e-12)
    # pressure per unit stress at uniform stress: p = -alpha sigma/(H S), S = alpha^2/H + 1/M
    eps, p = sp.symbols("eps p"); H, aB, M = L.H, L.alpha_B, L.M
    sol = sp.solve([sp.Eq(1.0, H * eps - aB * p), sp.Eq(aB * eps + p / M, 0)], [eps, p])
    assert np.isclose(float(sol[p]), -aB / (H * L.S), rtol=1e-10)


def test_squirt_rate_exponent_crosses_from_3_to_2():
    """w_D ~ alpha^3 for thin (compliant) cracks, ~ alpha^2 when fluid storage dominates; crossover at
    alpha_c = c_e K_f/E' where the local exponent is 2.5."""
    Ep, Kf, eta, ce = 120e9, 15e9, 100.0, 4 / np.pi
    a = np.logspace(-6, 2, 4001); lw = np.log(omega_diffusion(a, eta, Ep, Kf))
    n = np.gradient(lw, np.log(a))
    assert abs(n[0] - 3) < 1e-3 and abs(n[-1] - 2) < 5e-3          # slow approach to the alpha^2 asymptote
    ac = ce * Kf / Ep
    assert np.isclose(np.interp(np.log(ac), np.log(a), n), 2.5, atol=1e-3)
