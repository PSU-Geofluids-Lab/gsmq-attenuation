"""Thermometry from one spectrum: exact phase velocity, anharmonic/anelastic split, low-loss
correction, and T inversion (synthetic recovery)."""
import numpy as np
import gsmq
from gsmq import thermometry as th


def test_phase_velocity_elastic_limit():
    m = gsmq.StandardLinearSolid(k1=70e9, k2=1e30, eta=1.0)       # effectively elastic
    assert np.isclose(th.phase_velocity(m, [1.0], 3300.0)[0], np.sqrt(70e9 / 3300.0), rtol=1e-9)


def test_lowloss_correction_matches_exact_in_wide_andrade_band():
    a = 0.26
    mat = lambda T, P, d: gsmq.AndradeModel(70e9, 69e9, a, 1e-9, 1e9, N=800)  # noqa: E731
    ex, ll = th.lowloss_velocity_correction(1500.0, 3e9, 5e-3, 1.0, a, material=mat)
    assert abs(ll / ex - 1) < 0.05


def test_anelastic_share_grows_with_T():
    fr = [th.dlnV_dT_decomposition(T, 3e9, 5e-3, 0.02)["anelastic_fraction"] for T in (1350.0, 1650.0)]
    assert 0 < fr[0] < fr[1] < 1


def test_temperature_recovery_joint():
    T0, d0, P, f = 1550.0, 5e-3, 3e9, 0.02
    m = gsmq.OlivineJF10(T=T0, P=P, d=d0, ntau=120)
    V = th.phase_velocity(m, [f], th.density(T0, P))[0]; q = m.Qinv(2 * np.pi * np.array([f]))[0]
    r = th.invert_temperature(f, P, Vs_obs=V, sig_lnV=0.005, Qinv_obs=q, sig_lnQ=0.1,
                              T_grid=np.arange(1400.0, 1701.0, 10.0), d_grid=np.logspace(-3, -1.5, 8))
    assert abs(r["T_mean"] - T0) < 2 * r["T_sd"] + 10
