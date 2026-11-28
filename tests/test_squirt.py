"""SquirtFlowModel tests. The Table-5 regressions pin the v1 incompressible-grain limit (K_s=inf);
the default (Biot-Willis-consistent K_s) is checked against Gassmann independently below.
Original: reproduces the lower-crustal Table 5 (audit HR-15).
Anchors the corrected C_u = K_dry + alpha_B^2 K_f/phi_c, Delta = alpha_B^2 K_f/phi_c,
tau = eta_f L_d^2 phi_c/(kappa K_f) with L_d = 1 m."""
import numpy as np
import gsmq


def test_squirt_table5_water():
    s = gsmq.SquirtFlowModel(K_dry=55e9, alpha_B=0.65, phi_c=0.01, K_f=2.2e9, eta_f=5e-4, kappa=1e-16, K_s=np.inf)
    assert np.isclose(s.C_u / 1e9, 148.0, atol=0.3)
    assert np.isclose(s.Delta_n.sum() / 1e9, 93.0, atol=0.3)
    assert np.isclose(s.C_relax / 1e9, 55.0, atol=0.1)
    assert np.isclose(s.tau_sq, 22.7, rtol=0.02)
    assert np.isclose(1 / (2 * np.pi * s.tau_sq), 0.007, atol=0.001)


def test_squirt_table5_co2():
    s = gsmq.SquirtFlowModel(K_dry=55e9, alpha_B=0.65, phi_c=0.01, K_f=0.5e9, eta_f=7e-5, kappa=1e-16, K_s=np.inf)
    assert np.isclose(s.C_u / 1e9, 76.1, atol=0.3)
    assert np.isclose(s.Delta_n.sum() / 1e9, 21.1, atol=0.3)
    assert np.isclose(s.tau_sq, 14.0, rtol=0.02)


def test_squirt_Ld_scaling():
    """tau scales as L_d^2; the rest is unchanged."""
    a = gsmq.SquirtFlowModel(K_dry=55e9, alpha_B=0.65, phi_c=0.01, K_f=2.2e9, eta_f=5e-4, kappa=1e-16, L_d=1.0, K_s=np.inf)
    b = gsmq.SquirtFlowModel(K_dry=55e9, alpha_B=0.65, phi_c=0.01, K_f=2.2e9, eta_f=5e-4, kappa=1e-16, L_d=2.0, K_s=np.inf)
    assert np.isclose(b.tau_sq / a.tau_sq, 4.0, rtol=1e-12)
    assert np.isclose(a.C_u, b.C_u)


def test_squirt_water_vs_co2_peak_contrast():
    """Peak Q^-1 contrast ~3x (water vs CO2), sublinear in Delta (audit cross-check)."""
    w = gsmq.SquirtFlowModel(K_dry=55e9, alpha_B=0.65, phi_c=0.01, K_f=2.2e9, eta_f=5e-4, kappa=1e-16, K_s=np.inf)
    c = gsmq.SquirtFlowModel(K_dry=55e9, alpha_B=0.65, phi_c=0.01, K_f=0.5e9, eta_f=7e-5, kappa=1e-16, K_s=np.inf)
    fw = np.logspace(-5, 0, 400)
    qw = w.Qinv(2 * np.pi * fw).max(); qc = c.Qinv(2 * np.pi * fw).max()
    assert 2.5 < qw / qc < 3.6


def test_squirt_undrained_is_gassmann():
    """C_u must equal the Gassmann undrained modulus, written independently."""
    K_dry, a, phi, K_f, K_s = 20e9, 0.7, 0.05, 2.2e9, 37e9
    s = gsmq.SquirtFlowModel(K_dry=K_dry, alpha_B=a, phi_c=phi, K_f=K_f, eta_f=1e-3, kappa=1e-15, K_s=K_s)
    K_gass = K_dry + a**2 / ((a - phi) / K_s + phi / K_f)
    assert np.isclose(s.C_u, K_gass, rtol=1e-12)
    assert np.isclose(s.C_relax, K_dry, rtol=1e-10)


def test_squirt_default_Ks_is_biot_willis():
    s = gsmq.SquirtFlowModel(K_dry=55e9, alpha_B=0.65, phi_c=0.01, K_f=2.2e9, eta_f=5e-4, kappa=1e-16)
    assert np.isclose(s.K_s, 55e9 / 0.35, rtol=1e-12)
    # grain compressibility lowers Delta relative to the incompressible-grain limit
    s_inf = gsmq.SquirtFlowModel(K_dry=55e9, alpha_B=0.65, phi_c=0.01, K_f=2.2e9, eta_f=5e-4, kappa=1e-16, K_s=np.inf)
    assert s.Delta_n.sum() < s_inf.Delta_n.sum()
