"""Tests for gsmq.learned — learned (NN) GSM potentials.
Certifies: (1) a learned spectrum reproduces an analytic target; (2) every learned/ICNN model is
thermodynamically admissible by construction (Delta_n>=0, C_relax>0, Q^-1>=0)."""
import numpy as np
import gsmq


def test_learned_fit_reproduces_andrade():
    f = np.logspace(-3, 1, 40); w = 2 * np.pi * f
    ol = gsmq.OlivineModel(T=1400.0); target = ol.Qinv(w)
    m = gsmq.fit_admissible_spectrum(w, target, tau_min=1e-3, tau_max=1e3, n_modes=40, C_u=ol.C_u)
    assert m.fit_cost < 0.02                                   # RMS(ln Q^-1) misfit small (fit_cost uses natural logs)
    assert np.median(np.abs(m.Qinv(w) - target) / target) < 0.05


def test_learned_fit_admissible():
    f = np.logspace(-3, 1, 30); w = 2 * np.pi * f
    target = gsmq.OlivineModel(T=1300.0).Qinv(w)
    m = gsmq.fit_admissible_spectrum(w, target, C_u=80e9, n_modes=30)
    assert np.all(m.Delta_n >= 0) and m.C_relax > 0 and np.all(m.Qinv(w) >= 0)


def test_icnn_training_generalizes_in_T():
    """Training on two temperatures improves the held-out (interpolated) temperature, and the
    trained prediction stays admissible."""
    w = 2 * np.pi * np.logspace(-2, 0, 10)
    Cu = gsmq.OlivineModel(T=1300.0).C_u
    Ttr, Tho = [1200., 1400.], 1300.
    conds = [[(T - 1300.) / 150.] for T in Ttr]
    data = [gsmq.OlivineModel(T=T).Qinv(w) for T in Ttr]
    net = gsmq.ICNNSpectrum(n_cond=1, n_modes=14, n_hidden=6, tau_min=1e-3, tau_max=1e3, C_u=Cu, seed=2)
    rms = lambda T: np.sqrt(np.mean((np.log10(net.Qinv([(T-1300.)/150.], w))
                                     - np.log10(gsmq.OlivineModel(T=T).Qinv(w)))**2))
    before = rms(Tho); net.train(conds, w, data, maxiter=200); after = rms(Tho)
    assert after < before                       # training improves the held-out fit
    g = net.build([(Tho - 1300.) / 150.])
    assert g.C_relax > 0 and np.all(g.Delta_n >= 0)


def test_icnn_admissible_for_any_weights_and_conditions():
    w = 2 * np.pi * np.logspace(-4, 2, 50)
    for seed in (0, 1, 2, 7):
        net = gsmq.ICNNSpectrum(n_cond=2, n_modes=24, C_u=8e10, seed=seed)
        for cond in ([0, 0], [1, 0], [0, 1], [1, 1], [-2, 2]):
            g = net.build(cond)
            assert np.all(g.Delta_n >= 0)            # softmax * positive total
            assert g.C_relax > 0                     # total strength < C_u by construction
            assert np.all(net.Qinv(cond, w) >= -1e-12)


def test_arrhenius_spectrum_recovers_Ea():
    """The parameterised (Arrhenius) inversion recovers the activation energy from multi-T Q^-1
    data, expressing the T-dependence as a physical constant rather than an opaque reweighting."""
    w = 2 * np.pi * np.logspace(-2.5, 0.5, 16)
    Ts = [1250., 1350., 1450., 1550.]
    Cu = gsmq.OlivineModel(T=1350.).C_u
    data = [gsmq.OlivineModel(T=T).Qinv(w) for T in Ts]      # synthetic: Arrhenius-slid olivine
    r = gsmq.fit_arrhenius_spectrum(Ts, w, data, T_ref=1350., C_u=Cu, n_modes=30, smooth=1e-3)
    assert abs(r["Ea_kJ"] - 303.0) < 20.0                  # recovers JF10 bg_only E_a (303 kJ/mol)
    assert r["rms_logQ"] < 0.05
    g = r["predict"](1300.)                                # generalises to an unseen T, admissibly
    assert np.all(r["Delta"] >= 0) and g.C_relax > 0
