"""MesoscopicFlowModel: exact drained-slab pressure diffusion as a multi-mode GSM.
Certifies: Prony expansion == closed-form K* = K_dry + a^2 M [1 - tanh(kL)/(kL)] (independent);
Gassmann C_u; drained C_relax; sum rule; lowest-mode weight 8/pi^2; omega^-1/2 high-f tail."""
import numpy as np
import gsmq

W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731
P = dict(K_dry=25e9, K_s=60e9, phi=0.05, K_f=2.2e9, eta_f=3e-4, kappa=1e-15, L=0.5)


def test_prony_matches_closed_form_slab():
    m = gsmq.MesoscopicFlowModel(**P, n_modes=400)
    f = np.logspace(-4, 2, 60) / m.tau_1
    Kex = m.modulus_exact(W(f))
    assert np.allclose(m.complex_modulus(W(f)), Kex, rtol=2e-3)       # truncation remainder only
    q_ex = Kex.imag / Kex.real
    assert np.allclose(m.Qinv(W(f)), q_ex, rtol=0.05, atol=1e-6)


def test_gassmann_drained_and_sum_rule():
    m = gsmq.MesoscopicFlowModel(**P)
    a = 1 - P["K_dry"] / P["K_s"]
    K_gass = P["K_dry"] + a**2 / ((a - P["phi"]) / P["K_s"] + P["phi"] / P["K_f"])
    assert np.isclose(m.C_u, K_gass, rtol=1e-12)
    assert np.isclose(m.C_relax, P["K_dry"], rtol=1e-10)
    assert np.isclose(m.Delta_n.max() / m.Delta_n.sum(), 8 / np.pi**2, rtol=1e-12)


def test_high_frequency_tail_is_half_power():
    m = gsmq.MesoscopicFlowModel(**P)
    f = np.array([1e3, 1e4]) / m.tau_1
    K = m.modulus_exact(W(f)); q = K.imag / K.real
    slope = np.log(q[1] / q[0]) / np.log(10.0)
    assert abs(slope + 0.5) < 0.02


def test_rejects_inconsistent_biot_coefficient():
    import pytest
    with pytest.raises(ValueError):
        gsmq.MesoscopicFlowModel(K_dry=58e9, K_s=60e9, phi=0.05, K_f=2.2e9, eta_f=3e-4, kappa=1e-15, L=0.5)
