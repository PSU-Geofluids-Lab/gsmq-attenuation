"""Energy route to Q (ported from v1 extensions_sketch/energy_route_check.py, new Burgers API).
For sinusoidal strain in steady state: loop area oint sigma d eps = cycle integral of adot^T H adot
(= 2 x dissipation potential) = pi M'' eps0^2, so Q^-1 = dW / (2 pi * 1/2 M' eps0^2) = M''/M'."""
import numpy as np
import pytest
import gsmq


def _energy_route(model, f, eps0=1e-6, ncyc=30, ppc=1500):
    w = 2 * np.pi * f; T = 1.0 / f
    t = np.linspace(0.0, ncyc * T, int(ncyc * ppc) + 1)
    sigma, alpha = model.time_domain_response(t, lambda tt: eps0 * np.sin(w * tt))
    last = t >= (ncyc - 1) * T
    tc, sc, ac = t[last], sigma[last], alpha[last]
    deps = eps0 * w * np.cos(w * tc)
    dW_loop = np.trapezoid(sc * deps, tc)
    adot = np.gradient(ac, tc, axis=0)
    dW_diss = np.trapezoid(np.einsum("ti,ij,tj->t", adot, model.H, adot), tc)
    Mp = float(np.ravel(model.M_prime(w))[0]); Mpp = float(np.ravel(model.M_double_prime(w))[0])
    return dW_loop, dW_diss, np.pi * Mpp * eps0 ** 2, dW_loop / (np.pi * Mp * eps0 ** 2), Mpp / Mp


@pytest.mark.parametrize("model,f", [
    (gsmq.StandardLinearSolid(k1=40e9, k2=20e9, eta=1e9), None),
    (gsmq.BurgersModel(k_M=60e9, k_K=30e9, eta_M=5e9, eta_K=1e8), 0.5)])
def test_loop_area_equals_dissipation_and_spectral_Q(model, f):
    f = f or 1.0 / (2 * np.pi * model.tau_n[0])                     # SLS: at the loss peak
    dW_loop, dW_diss, dW_an, q_energy, q_spec = _energy_route(model, f)
    assert abs(dW_loop / dW_an - 1) < 5e-3
    assert abs(dW_diss / dW_an - 1) < 5e-3
    assert abs(q_energy / q_spec - 1) < 5e-3
