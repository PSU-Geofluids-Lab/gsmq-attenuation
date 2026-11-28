"""Verifies every step of the SI derivation (paper1/si/SI_andrade_prefactor.tex):
power-law retardation/relaxation density X(tau) = A tau^alpha per d ln tau.
  loss:     int_0^inf s^alpha/(1+s^2) ds       = (pi/2) sec(pi alpha/2)
  storage:  int_0^inf s^(alpha-1)/(1+s^2) ds   = (pi/2) csc(pi alpha/2)
  loss/storage = tan(pi alpha/2); narrow-kernel (step + delta) approximations give 1 and 1/alpha;
  error factors sec(pi a/2) and (pi a/2) csc(pi a/2); amplitude inconsistency tan(x)/x = 1/F(alpha),
  F = (pi a/2) cot(pi a/2) (Karato 1993 Eq. 7)."""
import numpy as np
import sympy as sp
from scipy.integrate import quad


def test_beta_function_step_symbolic():
    s, u = sp.symbols("s u", positive=True)
    p = sp.Rational(3, 7)                                          # any 0<p<1 as a spot check
    lhs = sp.integrate(u ** (p - 1) / (1 + u), (u, 0, sp.oo))
    assert sp.simplify(lhs - sp.pi / sp.sin(sp.pi * p)) == 0       # Mellin / Euler reflection


def test_loss_and_storage_integrals_numeric():
    for a in (0.1, 0.26, 0.38, 0.6, 0.9):
        loss = quad(lambda s: s ** a / (1 + s * s), 0, np.inf, limit=400)[0]
        stor = quad(lambda s: s ** (a - 1) / (1 + s * s), 0, np.inf, limit=400)[0]
        assert np.isclose(loss, np.pi / 2 / np.cos(np.pi * a / 2), rtol=1e-8)
        assert np.isclose(stor, np.pi / 2 / np.sin(np.pi * a / 2), rtol=1e-8)
        assert np.isclose(loss / stor, np.tan(np.pi * a / 2), rtol=1e-8)


def test_narrow_kernel_error_factors_and_inconsistency():
    for a in (0.26, 0.38):
        x = np.pi * a / 2
        sec, stor_fac = 1 / np.cos(x), x / np.sin(x)
        F = x / np.tan(x)                                            # Karato 1993 F(alpha)
        assert np.isclose(sec / stor_fac, 1 / F, rtol=1e-12)
    assert np.isclose(np.tan(np.pi * 0.38 / 2) / (np.pi * 0.38 / 2), 1.137, atol=2e-3)
    assert np.isclose(np.tan(np.pi * 0.26 / 2) / (np.pi * 0.26 / 2), 1.059, atol=2e-3)


def test_discrete_band_reproduces_sec_prefactor():
    """A wide discrete tau^alpha band (GSM Prony, exact kernels): Q^-1 in the band interior equals
    (pi/2) sec(pi a/2) A w^-a / C_u to within the low-loss correction."""
    import gsmq
    a = 0.26
    m = gsmq.AndradeModel(80e9, 79.5e9, a, 1e-10, 1e10, N=2000)
    D = m.Delta_n; tau = m.tau_n; A = (D / np.log(tau[1] / tau[0]) / tau ** a).mean()
    w = 2 * np.pi * np.array([1e-2, 1.0])
    pred = (np.pi / 2) / np.cos(np.pi * a / 2) * A * w ** (-a) / m.M_prime(w)
    assert np.allclose(m.Qinv(w), pred, rtol=2e-3)
