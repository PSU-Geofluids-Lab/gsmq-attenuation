"""Gibbs dual in the time domain (audit P1 item H): creep is STRESS-controlled with retardation
times; relaxation is STRAIN-controlled with relaxation times. Independent analytic references."""
import numpy as np
import gsmq

W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731


def test_sls_creep_matches_analytic_with_retardation_time():
    m = gsmq.StandardLinearSolid(k1=60e9, k2=20e9, eta=1e10)
    Cu, Cr = m.C_u, m.C_relax
    tau_ret = m.tau_n[0] * Cu / Cr                      # single-mode identity
    t = np.linspace(0, 8 * tau_ret, 800); s0 = 1e3
    eps, _ = m.creep_response(t, lambda _t: s0)
    J_an = 1 / Cu + (1 / Cr - 1 / Cu) * (1 - np.exp(-t / tau_ret))
    assert np.allclose(eps / s0, J_an, rtol=1e-6)
    tr, dJ, eta = m.retardation_spectrum()
    assert np.isclose(tr[0], tau_ret, rtol=1e-10) and np.isclose(dJ[0], 1 / Cr - 1 / Cu, rtol=1e-10)
    assert np.isinf(eta)


def test_retardation_spectrum_is_exact_dual_and_interlaces():
    rng = np.random.default_rng(3)
    tau = np.sort(10 ** rng.uniform(-3, 3, 6)); Dl = rng.uniform(0.1, 2.0, 6)
    m = gsmq.GSMModel.from_spectrum(tau, Dl, C_u=Dl.sum() + 0.5)
    tr, dJ, eta = m.retardation_spectrum()
    f = np.logspace(-5, 5, 200)
    J = 1 / m.C_u + np.sum(dJ[None] / (1 + 1j * W(f)[:, None] * tr[None]), axis=1)
    assert np.allclose(J * m.complex_modulus(W(f)), 1.0, atol=1e-10)
    seq = np.empty(12); seq[0::2] = np.sort(tau); seq[1::2] = np.sort(tr)
    assert np.all(np.diff(seq) > 0) and np.all(dJ > 0)


def test_burgers_retardation_recovers_maxwell_viscosity_and_kelvin_time():
    b = gsmq.BurgersModel(k_M=60e9, k_K=30e9, eta_M=1e19, eta_K=1e17)
    tr, dJ, eta = b.retardation_spectrum()
    assert np.isclose(eta, 1e19, rtol=1e-8)
    assert np.isclose(tr[0], 1e17 / 30e9, rtol=1e-8) and np.isclose(dJ[0], 1 / 30e9, rtol=1e-8)


def test_backstress_matches_hein_eq19_young_form():
    """Independent of the VBRc transcription: Hein et al. (2025) Eq 19 in Young's-modulus form with
    E_U = 3 G_U, Q^-1 = eta E_U w / (E_R^2 + E_R E_U + eta^2 w^2)."""
    m = gsmq.BackstressModel(T=1400.0, sig_MPa=0.3, d=1e-3)
    f = np.logspace(-10, -6, 40); w = W(f)
    EU = 3 * m.G_U
    q19 = m.eta_glide * EU * w / (m.E_R ** 2 + m.E_R * EU + m.eta_glide ** 2 * w ** 2)
    assert np.allclose(m.Qinv(w), q19, rtol=1e-8)
