"""
Test certifies: standard rheologies reduce to their known analytic Q^-1 / modulus limits.
Certifies prior: docs/priors.md P-LIM-MAXWELL / P-LIM-SLS / P-LIM-BURGERS / P-LIM-OMEGA
Certifies eq:    Paper I: Prony modulus, Q^-1 = M''/M'; standard models (SI)
Pattern:         T4 (limiting-case recovery)
Pass criterion:  numeric == analytic to stated rtol (per test)
Reference:       analytic Maxwell/SLS/Burgers; Mellin Andrade slope -alpha (Paper I SI)
"""
import numpy as np
import gsmq


def test_maxwell_matches_analytic():
    # Q^-1 = 1/(omega tau), tau=eta/k  [exact]
    m = gsmq.MaxwellModel(k=1e10, eta=1e10)
    w = 2 * np.pi * np.logspace(-2, 2, 25)
    num, ana = m.Qinv(w), m.Qinv_analytical(w)
    assert np.allclose(num, ana, rtol=1e-10, atol=0.0)
    assert abs(m.C_relax) < 1e-4 * m.C_u            # Maxwell relaxes fully


def test_sls_debye_peak():
    # Zener: single Debye, true peak Q^-1 = Delta/(2 sqrt(C_relax C_u)) (Delta/(2 C_relax + Delta) is the value at omega tau = 1)
    m = gsmq.StandardLinearSolid(k1=8e10, k2=2e10, eta=1e10)
    f = np.logspace(-3, 3, 6000)
    q = m.Qinv(2 * np.pi * f)
    assert abs(q.max() - m.Qinv_peak_analytical()) < 1e-3 * m.Qinv_peak_analytical()


def test_burgers_gep_matches_closed_form_compliance():
    # Independent check: GEP modulus == 1/J*(w), J* = 1/k_M + 1/(i w eta_M) + 1/(k_K + i w eta_K)
    k_M, k_K, eta_M, eta_K = 1e10, 2e10, 5e11, 3e9
    m = gsmq.BurgersModel(k_M, k_K, eta_M, eta_K)
    w = 2 * np.pi * np.logspace(-5, 3, 60)
    assert np.allclose(m.complex_modulus(w), m.modulus_analytical(w), rtol=1e-10, atol=0.0)
    assert abs(m.C_relax) < 1e-4 * m.C_u            # complete relaxation (Maxwell dashpot)
    assert np.isclose(m.Delta_n.sum(), k_M, rtol=1e-12)   # sum rule


def test_modulus_omega_limits():
    # P-LIM-OMEGA: M(0)=C_relax, M(inf)=C_u ; Q^-1 -> 0 at both ends
    m = gsmq.AndradeModel(80e9, 65e9, 0.26, 1e-2, 1e4, N=200)
    M0 = m.complex_modulus(np.array([1e-12]))[0]
    Minf = m.complex_modulus(np.array([1e12]))[0]
    assert abs(M0.real - m.C_relax) < 1e-6 * m.C_u
    assert abs(Minf.real - m.C_u) < 1e-6 * m.C_u
    assert abs(M0.imag) < 1e-6 * m.C_u and abs(Minf.imag) < 1e-6 * m.C_u


def test_andrade_band_slope_is_minus_alpha():
    # In the absorption band Q^-1 ~ omega^{-alpha}; slope -> -alpha (Mellin limit)
    alpha = 0.26
    m = gsmq.AndradeModel(80e9, 65e9, alpha, 1e-5, 1e7, N=600)
    f = np.logspace(-1, 1, 5)                       # mid-band, away from edges
    slope = np.polyfit(np.log(2 * np.pi * f), np.log(m.Qinv(2 * np.pi * f)), 1)[0]
    assert abs(slope - (-alpha)) < 0.03


def test_maxwell_loss_modulus_peaks_but_Qinv_monotone():
    """Ported from verify_models.py [1]: for Maxwell the loss MODULUS M'' peaks at w tau = 1 while the loss
    TANGENT Q^-1 = 1/(w tau) is monotone -- a Debye peak in M'' is not a peak in Q^-1."""
    m = gsmq.MaxwellModel(k=1e10, eta=1e10)          # tau = 1 s
    w = np.logspace(-3, 3, 6001)
    M = m.complex_modulus(w)
    assert abs(np.log10(w[np.argmax(M.imag)])) < 2e-3
    assert np.all(np.diff(m.Qinv(w)) < 0)


def test_sls_tends_to_maxwell_as_Crelax_to_zero():
    """Ported from verify_models.py V5: as k2 -> 0 (C_relax -> 0) the SLS loss peak moves to w -> 0 and the
    Maxwell 1/(w tau) wherever C_u (w tau)^2 >> C_relax (here w >= 0.1 rad/s for k2 = 1e5)."""
    k1, eta = 1e10, 1e10
    w = np.logspace(-1, 2, 50)
    peaks = []
    for k2 in (1e9, 1e8, 1e7):
        s = gsmq.StandardLinearSolid(k1=k1, k2=k2, eta=eta)
        f = np.logspace(-6, 3, 4000)
        peaks.append(f[np.argmax(s.Qinv(2 * np.pi * f))])
    assert peaks[0] > peaks[1] > peaks[2]
    s = gsmq.StandardLinearSolid(k1=k1, k2=1e5, eta=eta)
    mx = gsmq.MaxwellModel(k=k1, eta=eta)
    assert np.allclose(s.Qinv(w), mx.Qinv(w), rtol=2e-3)
