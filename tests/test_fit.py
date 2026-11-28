"""Tests for gsmq.fit (admissible GSM fits to time series and Q^-1(f)) and gsmq.examples.

Each test is tied to a statement in Paper 1, Section 'Fitting the potentials to data':
  exactness of the convolution basis (A), (B)              -> test_*_basis_exact, test_wrong_quadrature_fails
  independent forward route (TR-BDF2 time stepping)          -> test_stress_history_matches_time_stepping
  time series identify absolute moduli and Q^-1 in window   -> test_creep_record_recovers_Q_in_window
  Q^-1 alone identifies only Delta/C_u                       -> test_Q_only_is_normalised_and_modulus_makes_it_absolute
  inside vs outside the sensitivity window                   -> test_window_separates_data_from_penalty
  the fitted matrices are potentials that generate the spectrum -> test_potential_gauges_regenerate_spectrum
"""
import numpy as np
import pytest

import gsmq
from gsmq import examples as X
from gsmq import fit as F
from gsmq.readouts import boltzmann_stress_spectral, creep_compliance, forward_stress_ode

TWO_PI = 2 * np.pi


def _sls_on_grid():
    m = gsmq.StandardLinearSolid(60e9, 30e9, 900e9)               # tau = 10 s, Delta = 40 GPa, C_r = 20 GPa
    tau = np.logspace(-1, 3, 33)
    i = int(np.argmin(np.abs(tau - m.tau_n[0])))
    tau[i] = m.tau_n[0]
    return m, tau, i


def _ramp_hold():
    t = np.concatenate([np.linspace(0, 1, 11), np.linspace(1.1, 200, 400)])
    return t, 1e-5 * np.minimum(t, 1.0)


def test_strain_basis_exact():
    m, tau, i = _sls_on_grid()
    t, eps = _ramp_hold()
    sig = boltzmann_stress_spectral(m, t, eps)
    r = F.fit_strain_controlled(t, eps, sig, tau=tau, smooth=0.0)
    assert abs(r.extras["C_r"] / m.C_relax - 1) < 1e-10
    assert abs(r.weights[i] / m.Delta_n[0] - 1) < 1e-10
    assert np.delete(r.weights, i).sum() < 1e-10 * m.Delta_n[0]


def test_stress_basis_exact():
    b = gsmq.BurgersModel(k_M=50e9, k_K=20e9, eta_M=1e13, eta_K=2e11)
    tr, dJ, eta = b.retardation_spectrum()
    t = np.concatenate([[0.0], np.logspace(-2, 3, 300)])
    sig = np.full(t.size, 1e6)                                   # step at t = 0
    eps = creep_compliance(b, t) * 1e6
    tau = np.logspace(-2, 3, 41)
    k = int(np.argmin(np.abs(tau - tr[0])))
    tau[k] = tr[0]
    r = F.fit_stress_controlled(t, sig, eps, tau=tau, smooth=0.0)
    assert abs(r.extras["J_U"] * b.C_u - 1) < 1e-10
    assert abs(r.extras["eta"] / eta - 1) < 1e-10
    assert abs(r.weights[k] / dJ[0] - 1) < 1e-10


def test_wrong_quadrature_fails(monkeypatch):
    """The exactness test above can fail: a left-rectangle quadrature of the convolution (a plausible shortcut)
    misses Delta by far more than the 1e-10 tolerance on the same data."""
    m, tau, i = _sls_on_grid()
    t, eps = _ramp_hold()
    sig = boltzmann_stress_spectral(m, t, eps)

    def left_rectangle(t_, x, tau_):
        tau_ = np.atleast_1d(tau_)
        h = np.diff(t_)
        out = np.empty((t_.size, tau_.size))
        q = np.full(tau_.size, x[0])
        out[0] = q
        for k in range(h.size):
            q = np.exp(-h[k] / tau_) * (q + (x[k + 1] - x[k]))
            out[k + 1] = q
        return out

    monkeypatch.setattr(F, "exp_convolution", left_rectangle)
    r = F.fit_strain_controlled(t, eps, sig, tau=tau, smooth=0.0)
    err = abs(r.weights[i] / m.Delta_n[0] - 1) + np.delete(r.weights, i).sum() / m.Delta_n[0]
    assert err > 1e-3


def test_stress_history_matches_time_stepping():
    """examples._strain_from_stress (exact convolution with the retardation spectrum) against an independent
    TR-BDF2 time stepping of H a' + (K - B B^T/C_u) a = -B sigma/C_u from the matrices of the potentials."""
    b = gsmq.BurgersModel(k_M=50e9, k_K=20e9, eta_M=1e13, eta_K=2e11)
    t = np.array([0.0, 0.05, 0.2, 1.0, 5.0, 20.0, 50.0, 50.1, 60.0, 100.0])
    sig = np.where(t <= 50.0, 1e6, 0.0)
    eps = X._strain_from_stress(b, t, sig)
    s_fun = lambda s: np.interp(s, t, sig)                      # noqa: E731
    errs = []
    for n in (2001, 8001):
        tt = np.unique(np.concatenate([np.linspace(0, 100, n), t]))
        e_ode, _ = forward_stress_ode(b, tt, s_fun)
        errs.append(np.max(np.abs(np.interp(t, tt, e_ode) - eps)) / np.abs(eps).max())
    assert errs[1] < 1e-5
    assert errs[1] < errs[0] / 8                                 # second order: x4 refinement -> x16


def test_creep_record_recovers_Q_in_window():
    d = X.olivine_creep_recovery()
    r = F.fit_time_series(d["t"], d["strain"], d["stress"], "stress", noise=d["noise"])
    assert not r.normalised
    assert 0.8 < r.chi2_red < 1.25
    assert abs(r.model.C_u / d["truth"].C_u - 1) < 0.01            # absolute unrelaxed modulus
    lo, hi = r.window
    # interior of the window: half a decade from the slow end, a decade from the fast end, where the transient
    # creep in the first samples is comparable to the strain noise (the window is necessary, not sufficient)
    f = np.logspace(np.log10(1 / (TWO_PI * hi)) + 0.5, np.log10(1 / (TWO_PI * lo)) - 1.0, 15)
    ratio = r.model.Qinv(TWO_PI * f) / d["truth"].Qinv(TWO_PI * f)
    assert np.max(np.abs(ratio - 1)) < 0.02


def test_strain_record_and_forced_oscillation_examples():
    d = X.sls_relaxation()
    r = F.fit_time_series(d["t"], d["strain"], d["stress"], "strain", noise=d["noise"])
    assert abs(r.model.C_u / d["truth"].C_u - 1) < 0.01
    assert abs(r.model.C_relax / d["truth"].C_relax - 1) < 0.01
    d = X.olivine_forced_oscillation()
    r = F.fit_time_series(d["t"], d["strain"], d["stress"], "stress", noise=d["noise"])
    f = 1.0 / np.array([1.0, 10.0, 100.0])                        # the forcing periods
    ratio = r.model.Qinv(TWO_PI * f) / d["truth"].Qinv(TWO_PI * f)
    assert np.max(np.abs(ratio - 1)) < 0.05


def test_Q_only_is_normalised_and_modulus_makes_it_absolute():
    m = gsmq.StandardLinearSolid(60e9, 30e9, 900e9)
    f = np.logspace(-3, 1, 25)
    q = m.Qinv(TWO_PI * f)
    r = F.fit_frequency(f, q, sigma_lnQ=0.01)
    assert r.normalised and abs(r.model.C_u - 1) < 1e-12
    assert np.max(np.abs(r.model.Qinv(TWO_PI * f) / q - 1)) < 0.03
    assert abs(r.model.Delta_n.sum() - m.Delta_n.sum() / m.C_u) < 0.02     # only Delta/C_u
    ra = F.fit_frequency(f, q, M_prime=m.M_prime(TWO_PI * f), sigma_lnQ=0.01)
    assert not ra.normalised and abs(ra.model.C_u / m.C_u - 1) < 0.01


def test_velocity_conversion_exact():
    m = gsmq.OlivineJF10(T=1600.0, P=4.7e9, d=5e-3)
    f = np.logspace(-3, 0, 7)
    rho = gsmq.thermometry.density(1600.0, 4.7e9)
    V = gsmq.thermometry.phase_velocity(m, f, rho)
    Mp, Mpp = F.modulus_from_velocity(V, m.Qinv(TWO_PI * f), rho)
    assert np.allclose(Mp, m.M_prime(TWO_PI * f), rtol=1e-12)
    assert np.allclose(Mpp, m.M_double_prime(TWO_PI * f), rtol=1e-12)


def test_window_separates_data_from_penalty():
    """Inside the window, fits with smoothing weights 100x apart agree with each other and the truth; far
    outside it they need not agree with the truth (the penalty, not the data, sets them)."""
    d = X.olivine_Q_lab()
    r1 = F.fit_frequency(d["f"], d["Qinv"], sigma_lnQ=0.05, smooth=1.0)
    r2 = F.fit_frequency(d["f"], d["Qinv"], sigma_lnQ=0.05, smooth=100.0)
    f_in = np.logspace(-2.5, -0.5, 5)
    f_out = np.array([1e-6, 1e2])
    tru = d["truth"]
    for r in (r1, r2):
        assert np.max(np.abs(r.model.Qinv(TWO_PI * f_in) / tru.Qinv(TWO_PI * f_in) - 1)) < 0.08
        assert np.max(np.abs(r.model.Qinv(TWO_PI * f_out) / tru.Qinv(TWO_PI * f_out) - 1)) > 0.3


def test_potential_gauges_regenerate_spectrum():
    d = X.olivine_creep_recovery()
    r = F.fit_time_series(d["t"], d["strain"], d["stress"], "stress", noise=d["noise"])
    w = TWO_PI * np.logspace(-5, 1, 30)
    for gauge in ("maxwell", "burgers"):
        p = r.potentials(gauge)
        g = gsmq.GSMModel(p["K"], p["H"], p["B"], p["C_u"], validate=False)
        assert np.allclose(g.Qinv(w), r.model.Qinv(w), rtol=1e-6)
        assert np.allclose(g.M_prime(w), r.model.M_prime(w), rtol=1e-8)


def test_identified_text_and_ensemble():
    d = X.mantle_Q_seismic()
    r = F.fit_frequency(d["f"], d["Qinv"], sigma_lnQ=d["sigma_lnQ"])
    idf = r.identified()
    assert idf["absolute_moduli"] is False
    assert "Delta_n/C_u" in idf["text"][0]
    rv = F.fit_frequency(d["f"], d["Qinv"], V=d["V"], rho=d["rho"], sigma_lnQ=d["sigma_lnQ"])
    assert rv.identified()["absolute_moduli"] is True
    assert abs(rv.model.M_prime(TWO_PI * d["f"][4]) / d["truth"].M_prime(TWO_PI * d["f"][4]) - 1) < 0.02
    E = r.ensemble_readouts(f=d["f"], n_boot=3, lam_factors=(1.0,))
    assert E["Qinv"].shape == (3, d["f"].size)


def test_input_validation():
    t = np.linspace(0, 1, 10)
    with pytest.raises(ValueError):
        F.fit_strain_controlled(t[:3], t[:3], t[:3])
    with pytest.raises(ValueError):
        F.fit_frequency([1.0, 2.0, 3.0], [0.01, -0.01, 0.01])
    with pytest.raises(ValueError):
        F.fit_time_series(t, t, t, "both")
    with pytest.raises(ValueError):
        F.exp_convolution([0.0, 1.0, 1.0], [0.0, 1.0, 2.0], [1.0])


def test_examples_csv_roundtrip(tmp_path):
    for name, gen in X.EXAMPLES.items():
        d = gen()
        p = tmp_path / f"{name}.csv"
        X.write_csv(d, p)
        arr = np.genfromtxt(p, delimiter=",", names=True, comments="#")
        assert list(arr.dtype.names) == list(d["columns"])
        assert arr.shape[0] == len(d["t"] if "t" in d else d["f"])
