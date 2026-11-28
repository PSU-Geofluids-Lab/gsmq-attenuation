"""Coupled K+mu squirt (Gurevich et al. 2010 modified frame + Mavko-Jizba 4/15)."""
import numpy as np
from gsmq.squirt import squirt_moduli, crack_fluid_modulus
from gsmq.poro import gassmann, Qinv

# consistent frame (review round 2, M8): K_dry < K_h < K_s (quartz grains)
P = dict(K_dry=25e9, mu_dry=22e9, K_h=32e9, phi_c=1e-3, phi_s=0.05, aspect=1e-3,
         K_f=2.2e9, eta=1e-3, K_s=37e9)


def test_limits_passivity_and_shear_coupling():
    f = np.logspace(-3, 11, 281); K, mu = squirt_moduli(2 * np.pi * f, **P)
    assert np.all(K.imag > 0) and np.all(mu.imag > 0)
    assert np.isclose(K[0].real, gassmann(25e9, 37e9, 2.2e9, 0.05), rtol=1e-9)
    assert np.isclose(mu[0].real, 22e9, rtol=1e-9)
    # high-f: Gurevich et al. (2010) unrelaxed modified frame incl. the grain term, then 4/15 rule
    inv_Kmf_hi = 1 / 32e9 + 1 / (1 / (1 / 25e9 - 1 / 32e9) + 1 / (1e-3 * (1 / 2.2e9 - 1 / 37e9)))
    assert np.isclose(mu[-1].real, 1 / (1 / 22e9 - 4 / 15 * (1 / 25e9 - inv_Kmf_hi)), rtol=1e-3)
    assert Qinv(mu).max() > 0.1 * Qinv(K).max()               # shear loss is not negligible


def test_crack_fluid_kernel_limits():
    w = np.array([1e-8, 1e14])
    Kf = crack_fluid_modulus(w, 2.2e9, 1e-3, 1e-3)
    assert abs(Kf[0]) < 1e-6 * 2.2e9 and np.isclose(Kf[1].real, 2.2e9, rtol=1e-3)


def test_corner_scales_as_aspect_cubed_over_viscosity():
    """Peak frequency ~ a^3? For the lubrication kernel alone w_sq ~ a^2 K_f/eta; the frame factor
    adds the crack compliance ~ 1/a, so the rock-scale corner scales ~ a^3 (Mavko-Jizba). Check the
    kernel scaling a^2/eta exactly."""
    f = np.logspace(-2, 12, 1401)
    def fpk(a, eta):
        Kf = crack_fluid_modulus(2 * np.pi * f, 2.2e9, eta, a); return f[np.argmax(Kf.imag)]
    assert np.isclose(fpk(2e-3, 1e-3) / fpk(1e-3, 1e-3), 4.0, rtol=0.05)
    assert np.isclose(fpk(1e-3, 1e-2) / fpk(1e-3, 1e-3), 0.1, rtol=0.05)


def test_benchmark_B1_zener_and_B6_penny():
    import gsmq
    from gsmq.squirt import penny_relaxation_modulus
    m = gsmq.GSMModel.from_spectrum([1.0], [6e9], C_u=36e9)
    f = np.logspace(-3, 3, 20001); q = m.Qinv(2 * np.pi * f)
    assert np.isclose(q.max(), 0.0913, atol=2e-4)
    x = np.logspace(-4, 4, 20001); M = penny_relaxation_modulus(x, 36.0, 30.0); qq = M.imag / M.real
    h = qq >= qq.max() / 2
    assert np.isclose(qq.max(), 0.0674, atol=2e-4) and np.isclose(np.log10(x[h][-1] / x[h][0]), 1.48, atol=0.02)


def test_frame_guard():
    import pytest
    bad = dict(P, K_h=40e9)                                   # K_h > K_s: impossible frame
    with pytest.raises(ValueError):
        squirt_moduli(np.array([1.0]), **bad)


def test_penny_kernel_is_exact_gsm_and_peak_factor():
    """The disk kernel is a positive retardation series: penny_gsm reproduces the closed-form Bessel
    modulus; nu* = argmax -Im Phi ~ 6.325 (bulk audit B2)."""
    from gsmq.squirt import penny_gsm, penny_relaxation_modulus, disk_peak_factor
    wD = 2.0
    m = penny_gsm(36e9, 30e9, wD, n_modes=400)
    x = np.logspace(-3, 2.5, 60)
    M_cf = penny_relaxation_modulus(x, 36e9, 30e9)
    assert np.max(np.abs(m.complex_modulus(x * wD) / M_cf - 1)) < 2e-4
    assert np.isclose(disk_peak_factor(), 6.325, atol=2e-3)


def test_distributed_penny_passive_and_causal():
    """Log-normal aspect ratios: an exact GSM (Delta >= 0), broader than one crack; Kramers-Kronig
    checked with the correct sign only (an anti-causal twin must FAIL -- the prototype test accepted both)."""
    from gsmq.squirt import distributed_penny_gsm, penny_gsm
    m1 = penny_gsm(36e9, 30e9, 1.0); md = distributed_penny_gsm(36e9, 30e9, 1.0, 0.5)
    assert np.all(md.Delta_n >= 0) and np.isclose(md.C_relax, 30e9, rtol=1e-8)
    x = np.logspace(-6, 6, 4001)
    def fwhm(m):
        q = m.Qinv(x); h = q >= q.max() / 2; return np.log10(x[h][-1] / x[h][0])
    assert fwhm(md) > fwhm(m1) + 0.5
    # KK: for exp(+i w t), M'(w) - M(0) = (2 w^2/pi) PV int M''(s)/(s (w^2 - s^2)) ds; check at a few w
    from scipy.integrate import quad
    def kk_real(m, w0, sign=1.0):
        g = lambda ls: sign * float(m.M_double_prime(np.array([np.exp(ls)]))[0])  # noqa: E731
        f = lambda ls: (g(ls) - g(np.log(w0)) * (np.exp(ls) / w0)) / (w0 ** 2 - np.exp(2 * ls))  # noqa: E731
        val = quad(f, -25, 25, limit=400, points=[np.log(w0)])[0]
        return m.C_relax + 2 * w0 ** 2 / np.pi * val
    for w0 in (0.3, 3.0, 30.0):
        re = float(md.M_prime(np.array([w0]))[0])
        assert abs(kk_real(md, w0) / re - 1) < 2e-3
        assert abs(kk_real(md, w0, sign=-1.0) / re - 1) > 1e-2       # anti-causal twin (M'' -> -M'') fails


def test_maxwell_melt_is_single_debye():
    from gsmq.squirt import maxwell_melt_debye
    M_U, dM, t0, tM = 66e9, 8e9, 1e-3, 3e-4
    w = np.logspace(-2, 8, 200)
    proto = M_U - dM / (1 + 1j * w * t0 / (1 + 1j * w * tM))
    Mu2, dM2, t2 = maxwell_melt_debye(M_U, dM, t0, tM)
    assert np.max(np.abs(proto / (Mu2 - dM2 / (1 + 1j * w * t2)) - 1)) < 1e-14
