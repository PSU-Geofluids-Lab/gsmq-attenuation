"""Crack effective media (dilute compliance form, exact O'Connell-Budiansky SC, DEM) and the exact
observation operator (survey benchmark B11: Butler 2025 Mauna Loa/Kilauea Q_P)."""
import numpy as np
from gsmq import cracks as cr, observation as ob

K0, G0 = 75e9, 45e9


def test_sc_matches_dilute_at_small_density_and_percolates_at_9_16():
    Kd, Gd = cr.dilute_dry(K0, G0, 1e-3)
    Ks, Gs = cr.sc_dry(K0, G0, 1e-3)
    assert abs(Ks[0] / Kd - 1) < 1e-4 and abs(Gs[0] / Gd - 1) < 1e-4
    K, G = cr.sc_dry(K0, G0, [0.3, 0.5, 0.56, 0.5624, 0.6])
    assert np.all(np.diff(K[:4]) < 0) and np.all(K[:4] > 0) and K[-1] == 0 and G[-1] == 0
    assert K[3] < 0.01 * K0 and G[3] < 0.01 * G0          # -> 0 at eps = 9/16 = 0.5625


def test_sc_is_self_consistent():
    e = 0.40
    K, G = cr.sc_dry(K0, G0, e); nu = cr.poisson(K[0], G[0])
    assert np.isclose(K[0], K0 * (1 - cr.c_K(nu) * e), rtol=1e-8)
    assert np.isclose(G[0], G0 * (1 - cr.c_G(nu) * e), rtol=1e-8)


def test_dem_positive_and_stiffer_than_sc():
    e = np.array([0.2, 0.4, 0.55])
    Kd, Gd = cr.dem_dry(K0, G0, e); Ks, Gs = cr.sc_dry(K0, G0, e)
    assert np.all(Kd > 0) and np.all(Gd > Ks * 0) and np.all(Kd > Ks) and np.all(Gd > Gs)


def test_dilute_compliance_form_never_negative():
    K, G = cr.dilute_dry(K0, G0, np.array([0.5, 2.0, 10.0]))
    assert np.all(K > 0) and np.all(G > 0)


def test_observation_partition_exact_and_butler_benchmark():
    rho = 2900.0
    for Qmu, Qk, target in [(115.0, 25.0, (36.0, 39.5)), (400.0, 425.0, (405.0, 420.0))]:
        for vpvs in (1.73, 1.78):
            mu_r = 30e9; K_r = mu_r * (vpvs ** 2 - 4 / 3)
            mu = mu_r * (1 + 1j / Qmu); K = K_r * (1 + 1j / Qk)
            o = ob.observables(np.array([K]), np.array([mu]), rho)
            assert np.isclose(o["L_K"][0] * o["Qinv_K"][0] + o["L_S"][0] * o["Qinv_S"][0], o["Qinv_P"][0], rtol=1e-12)
            assert target[0] < 1 / o["Qinv_P"][0] < target[1]
    # velocity-form partition error is O(Q^-2)
    mu = 30e9 * (1 + 0.05j); K = 50e9 * (1 + 0.1j)
    err = ob.partition_velocity_form_error(np.array([K]), np.array([mu]), rho)[0]
    assert 1e-5 < abs(err) < 5e-3
