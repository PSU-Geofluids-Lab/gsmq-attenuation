"""gsmq.linearise: the automatic tangent of a nonlinear rate model (symbolic Jacobian, 40-digit
arithmetic) against cases whose tangent is known in closed form."""
import numpy as np
import sympy as sp

from gsmq.dislocation import DislocationCreep
from gsmq.linearise import SymbolicRateModel
from gsmq.rheology_library import powerlaw_tangent_maxwell


def test_linear_burgers_is_recovered_exactly():
    """A linear model written as rate equations: eps_p_dot = (sigma - x)/eta1 + sigma/eta2,
    x_dot = k (sigma - x)/eta1 (Kelvin element k, eta1 in series with a dashpot eta2).
    Its compliance is 1/E + (1/k)/(1 + i w eta1/k) + 1/(i w eta2): a Burgers body."""
    s, x = sp.symbols("sigma x", real=True)
    E, k, eta1, eta2 = 70e9, 30e9, 3e18, 1e21
    f = (s - x) / eta1 + s / eta2
    # Kelvin strain e_K obeys eta1 e_K' = sigma - k e_K; with x = k e_K (its spring stress): x' = k (sigma - x)/eta1
    g = k * (s - x) / eta1
    m, info = SymbolicRateModel(s, [x], f, [g], E).tangent(1e6, [1e6])
    assert abs(m.dJ_ret[0] * k - 1) < 1e-12
    assert abs(m.tau_ret[0] * k / eta1 - 1) < 1e-12
    assert abs(m.eta_ss / eta2 - 1) < 1e-12


def test_powerlaw_tangent_is_secant_over_n():
    m = powerlaw_tangent_maxwell(60e9, 1e-30, 3.5, 2e6)
    assert abs(m.eta_tan * 3.5 / m.eta_sec - 1) < 1e-12


def test_dislocation_automatic_tangent_matches_hand_closed_form():
    """tangent_gsm (automatic, from the potentials) equals the hand-derived SI closed form."""
    for lg in (True, False):
        mdl = DislocationCreep(T=1473.0, d=1e-3, large_grain=lg)
        for b in (1e6, 5e6, 20e6, 100e6):
            tg, pa = mdl.tangent_gsm(b), mdl.tangent_partials(b)
            lam = pa["lam"]
            assert abs(tg.tau_ret[0] * lam - 1) < 1e-9
            assert abs(tg.dJ_ret[0] / (-pa["b"] * pa["c"] / lam ** 2) - 1) < 1e-9
            assert abs(tg.eta_ss / (lam / pa["a_lam_plus_bc"]) - 1) < 1e-9
