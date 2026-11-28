"""Tests for gsmq.readouts (one GSM object -> every observable read-out).

Convention under test (docs/notation.md, gsmq/readouts.py docstring): fields Re[X e^{+i w t}],
M* = M' + i M'' with M'' >= 0. For eps = eps0 cos wt,
    dW = oint sigma d eps = pi M'' eps0^2,   W = 2<Psi>_cycle = 1/2 M' eps0^2,
    Q^-1 = dW / (2 pi W) = M''/M'   (exact identity for any GSM).
"""
import numpy as np
import pytest
import gsmq
from gsmq import readouts as R


@pytest.fixture(scope="module")
def sls():
    # SLS: C_u = 70 GPa, one mode Delta = 20 GPa, tau = 10 s (built from explicit potentials)
    return gsmq.GSMModel(K=[[1.0]], H=[[10.0]], B=[np.sqrt(20e9)], C_u=70e9)


@pytest.fixture(scope="module")
def burgers():
    # generalized Burgers chain with a Maxwell dashpot (a fluid), 3 Kelvin modes
    return gsmq.GSMModel.from_retardation(1 / 60e9, [2e-12, 5e-12, 3e-12], [1.0, 1e3, 1e6], eta_ss=1e18)


@pytest.fixture(scope="module")
def olivine():
    return gsmq.OlivineJF10(T=1600.0, P=4.7e9, d=5e-3, ntau=60)


# ------------------------------------------------------------------ energy identity
@pytest.mark.parametrize("f", [1e-4, 1e-2, 0.0159, 1.0, 1e2])
def test_energy_identity_sls(sls, f):
    h = R.hysteresis_loop(sls, 1e-6, 2 * np.pi * f)
    M = sls.complex_modulus(2 * np.pi * f)
    assert h["dW_loop"] == pytest.approx(np.pi * M.imag * 1e-12, rel=1e-10)
    assert h["W"] == pytest.approx(0.5 * M.real * 1e-12, rel=1e-12)
    assert h["W_mean2"] == pytest.approx(h["W"], rel=1e-10)            # W = 2 <Psi>
    assert h["Qinv_energy"] == pytest.approx(M.imag / M.real, rel=1e-10)
    assert h["dW_diss"] == pytest.approx(h["dW_loop"], rel=1e-10)      # loop area = int adot^T H adot dt
    assert h["diss_rate"].min() >= 0.0                                   # second law, pointwise


@pytest.mark.parametrize("f", [1e-9, 1e-5, 1e-1, 10.0])
def test_energy_identity_fluid_chain(burgers, f):
    h = R.hysteresis_loop(burgers, 1.0, 2 * np.pi * f, n=2000)
    assert h["Qinv_energy"] == pytest.approx(float(burgers.Qinv(2 * np.pi * f)[0]), rel=1e-9)
    assert h["W_mean2"] == pytest.approx(h["W"], rel=1e-9)
    assert h["diss_rate"].min() >= -1e-12 * h["diss_rate"].max()


def test_stress_leads_strain(sls):
    """e^{+iwt}: sigma = eps0 (M' cos - M'' sin); stress peaks BEFORE strain (lead = arctan Q^-1)."""
    w = 2 * np.pi * 0.0159
    h = R.hysteresis_loop(sls, 1.0, w, n=100000)
    lead = ((1.0 - h["phase"][np.argmax(h["sigma"])]) % 1.0) * 2 * np.pi   # strain peaks at phase 0
    assert lead == pytest.approx(np.arctan(float(sls.Qinv(w)[0])), abs=2e-4)


def test_peak_energy_is_not_W(olivine):
    """Only W = 2<Psi> makes the identity exact; the peak free energy differs when Q^-1 is not small."""
    h = R.hysteresis_loop(olivine, 1.0, 2 * np.pi / 3.15576e7)
    assert abs(h["psi_max"] / h["W"] - 1) > 1e-2


# ------------------------------------------------------------------ matrix vs spectral routes
def test_matrix_route_equals_spectral(burgers, olivine):
    for m in (burgers, olivine):
        w = 2 * np.pi * np.logspace(-14, 2, 40)
        assert np.allclose(R.modulus_matrix_route(m, w), m.complex_modulus(w), rtol=1e-10, atol=0)


def test_kk_loss_integral(olivine, burgers, sls):
    for m in (olivine, burgers, sls):
        assert R.loss_integral_sum_rule(m)[2] < 1e-8


# ------------------------------------------------------------------ Love number
def test_love_elastic_limit():
    rho, Rr = 5514.0, 6.371e6
    mu = 70e9
    g = 4 / 3 * np.pi * R.G_NEWTON * rho * Rr
    k = R.love_k2_homogeneous(lambda w: np.full(np.shape(w), mu + 0j), [1.0], rho, Rr)
    assert k["k2"][0].real == pytest.approx(1.5 / (1 + 19 * mu / (2 * rho * g * Rr)), rel=1e-14)
    assert k["k2"][0].imag == 0.0 and k["lag_rad"][0] == 0.0


def test_love_limits_on_model(burgers):
    rho, Rr = 5514.0, 6.371e6
    g = 4 / 3 * np.pi * R.G_NEWTON * rho * Rr
    k_hi = R.love_k2_homogeneous(burgers, [1e6], rho, Rr)
    k_el = 1.5 / (1 + 19 * burgers.C_u / (2 * rho * g * Rr))
    assert k_hi["abs"][0] == pytest.approx(k_el, rel=1e-5)
    k_lo = R.love_k2_homogeneous(burgers, [1e-16], rho, Rr)              # far below 1/tau_M: fluid
    assert k_lo["abs"][0] == pytest.approx(1.5, rel=1e-4)


def test_love_passive_and_lag(burgers):
    w = 2 * np.pi * np.logspace(-14, 3, 300)
    k = R.love_k2_homogeneous(burgers, w, 3300.0, 1.737e6)
    assert np.all(k["minus_imag"] >= 0) and np.all(k["lag_rad"] >= 0)
    assert np.allclose(k["Q_k"], 1 / np.sin(k["lag_rad"]), rtol=1e-10)


def test_love_explicit_g():
    k = R.love_k2_homogeneous(lambda w: np.zeros(np.shape(w), complex), [1.0], 3000.0, 1e6, g=1.0)
    assert k["k2"][0] == pytest.approx(1.5)


# ------------------------------------------------------------------ complex viscosity
def test_complex_viscosity_limits(burgers):
    lo = np.abs(R.complex_viscosity(burgers, [1e-12]))[0]
    assert lo == pytest.approx(1e18, rel=1e-4)                            # eta_ss
    hi = np.abs(R.complex_viscosity(burgers, [1e8]))[0]
    assert hi == pytest.approx(burgers.C_u / 1e8, rel=1e-6)


# ------------------------------------------------------------------ time domain: ODE vs spectrum
def test_step_ode_matches_prony(olivine):
    t = np.concatenate([[0.0], np.logspace(-6, 15.5, 1291)])             # 60 per decade
    s, _ = R.forward_strain_ode(olivine, t, lambda x: 1.0)
    assert np.max(np.abs(s - R.relaxation_modulus(olivine, t))) / olivine.C_u < 2e-5
    e, _ = R.forward_stress_ode(olivine, t, lambda x: olivine.C_u)
    J = R.creep_compliance(olivine, t) * olivine.C_u
    assert np.max(np.abs(e - J) / J) < 2e-5


def test_ode_second_order(sls):
    t1 = np.linspace(0, 50, 201); t2 = np.linspace(0, 50, 401)
    e1 = np.max(np.abs(R.forward_strain_ode(sls, t1, lambda x: 1.0)[0] - R.relaxation_modulus(sls, t1)))
    e2 = np.max(np.abs(R.forward_strain_ode(sls, t2, lambda x: 1.0)[0] - R.relaxation_modulus(sls, t2)))
    assert 3.5 < e1 / e2 < 4.5


def test_boltzmann_vs_ode_arbitrary_history(burgers):
    rng = np.random.default_rng(0)
    knots = np.linspace(0, 3e6, 12); vals = np.concatenate([[0.0], rng.normal(size=11)])
    t = np.linspace(0, 3e6, 30001)
    eps_fn = lambda x: np.interp(x, knots, vals)                          # noqa: E731
    s_ode, _ = R.forward_strain_ode(burgers, t, eps_fn)
    s_sp = R.boltzmann_stress_spectral(burgers, t, eps_fn(t))
    assert np.max(np.abs(s_ode - s_sp)) / (burgers.C_u * np.abs(vals).max()) < 1e-5


def test_energy_balance_time_domain(sls):
    """First law along an ODE path: int sigma deps = Psi(t) + int adot^T H adot dt."""
    t = np.linspace(0, 100, 20001)
    eps_fn = lambda x: 1e-3 * np.sin(0.3 * x) * (1 - np.exp(-x / 5))     # noqa: E731
    s, a = R.forward_strain_ode(sls, t, eps_fn)
    e = eps_fn(t)
    Win = np.concatenate([[0], np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(e))])
    adot = np.gradient(a, t, axis=0)
    Wd = np.concatenate([[0], np.cumsum(0.5 * (R.dissipation_rate(sls, adot)[1:] + R.dissipation_rate(sls, adot)[:-1]) * np.diff(t))])
    psi = R.stored_energy(sls, e, a)
    assert np.max(np.abs(Win - psi - Wd)) / Wd[-1] < 1e-3
