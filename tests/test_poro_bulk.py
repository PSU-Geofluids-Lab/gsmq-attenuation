"""Bulk-channel poroelastic closures and WIFF models vs the survey benchmarks
(Paper II SI benchmarks: B2 Gassmann/BK, B3 Wood/Hill, B4 layered WIFF, B5 Johnson, B9 Biot)
and against an independent finite-difference solve of the layered problem."""
import numpy as np
import scipy.sparse as sps, scipy.sparse.linalg as spla
from gsmq import poro as pr


def test_gassmann_bk_benchmark():
    Ks, Kd, phi, Kw = 36e9, 12e9, 0.2, 2.25e9
    assert np.isclose(pr.gassmann(Kd, Ks, Kw, phi) / 1e9, 16.3636, atol=1e-3)
    assert np.isclose(pr.brown_korringa(Kd, Ks, Kw, phi, Ks), pr.gassmann(Kd, Ks, Kw, phi), rtol=1e-12)
    assert np.isclose(pr.brown_korringa(Kd, Ks, Kw, phi, 30e9) / 1e9, 16.4118, atol=1e-3)


def test_wood_hill_bounds_benchmark():
    Ks, Kd, mu, phi, Kw, Kg = 36e9, 12e9, 10e9, 0.2, 2.25e9, 0.1e9
    assert np.isclose(pr.gassmann_wood(Kd, Ks, phi, 0.5, Kw, Kg) / 1e9, 12.420, atol=2e-3)
    assert np.isclose(pr.gassmann_hill(Kd, Ks, phi, 0.5, Kw, Kg, mu) / 1e9, 14.137, atol=2e-3)


def _poro(phi, Ks=50e9, mu_s=30e9, Kf=18e9, d_grain=1e-3, C_perm=300.0, n_perm=3.0, eta=100.0):
    Kdr = Ks * (1 - phi) ** 3; mudr = mu_s * (1 - phi) ** 3; a = 1 - Kdr / Ks
    return pr.PoroLayer(H=Kdr + 4 / 3 * mudr, alpha_B=a, M=pr.biot_modulus(a, phi, Ks, Kf),
                        kappa=phi ** n_perm * d_grain ** 2 / C_perm, eta_f=eta)


def _fd(w, L, f1, P1, P2, N=4000):
    h = L / N; xc = (np.arange(N) + .5) * h; in1 = xc < f1 * L
    g = lambda a, b: np.where(in1, a, b)  # noqa: E731
    D, S, aB, H = g(P1.D, P2.D), g(P1.S, P2.S), g(P1.alpha_B, P2.alpha_B), g(P1.H, P2.H)
    Dp, Dm = np.roll(D, -1), np.roll(D, 1); Fp = 2 * D * Dp / (D + Dp); Fm = 2 * D * Dm / (D + Dm)
    A = sps.diags([-(Fp + Fm) / h ** 2 - 1j * w * S, (Fp / h ** 2)[:-1], (Fm / h ** 2)[1:]], [0, 1, -1],
                  shape=(N, N), format='lil', dtype=complex)
    A[0, N - 1] = Fm[0] / h ** 2; A[N - 1, 0] = Fp[N - 1] / h ** 2
    p = spla.spsolve(A.tocsc(), 1j * w * (aB / H)); return 1 / np.mean((1 + aB * p) / H)


def test_layered_wiff_benchmark_and_fd():
    P1, P2 = _poro(0.10, Kf=0.5e9), _poro(0.02)
    HR, HU = pr.layered_wiff_limits(0.5, P1, P2)
    assert np.isclose(HR / 1e9, 74.2550, atol=1e-3) and np.isclose(HU / 1e9, 74.8684, atol=1e-3)
    f = np.logspace(-6, 6, 2401); H = pr.layered_wiff_modulus(2 * np.pi * f, 0.10, 0.5, P1, P2)
    q = pr.Qinv(H)
    assert np.all(H.imag >= -1e-9 * np.abs(H))
    assert np.isclose(q.max(), 3.4295e-3, rtol=2e-3) and np.isclose(f[q.argmax()], 0.089, rtol=0.05)
    assert np.isclose(H[0].real, HR, rtol=1e-6) and np.isclose(H[-1].real, HU, rtol=1e-4)
    for fx in (0.0089, 0.089, 0.89):
        Hx = pr.layered_wiff_modulus(2 * np.pi * np.array([fx]), 0.10, 0.5, P1, P2)[0]
        assert abs(_fd(2 * np.pi * fx, 0.10, 0.5, P1, P2) / Hx - 1) < 1e-6
    s = np.gradient(np.log(q), np.log(f))
    assert abs(s[20] - 1.0) < 0.05 and abs(s[-20] + 0.5) < 0.05


def test_johnson_patchy_limits_and_slopes():
    w = np.logspace(-4, 6, 4001)
    for zeta in (0.3, 1.0, 3.0):
        K = pr.johnson_patchy_modulus(w, 12.42, 14.137, 1.0, zeta)
        assert np.isclose(K[0].real, 12.42, rtol=1e-3) and np.isclose(K[-1].real, 14.137, rtol=1e-2)
        q = pr.Qinv(K); s = np.gradient(np.log(q), np.log(w))
        assert np.all(q > 0) and abs(s[3] - 1.0) < 0.05 and abs(s[-3] + 0.5) < 0.05


def test_biot_frequency_melt_irrelevant():
    assert pr.biot_frequency(10.0, 0.02, 2700.0, 1e-12) > 1e7


def test_layered_wiff_fd_matches_closed_form_and_energy_balance():
    """Independent periodic finite-difference solve (ported prototype solver) vs the closed form, over 7
    decades; Darcy dissipation = (1/2) w Im(H*) |<eps>|^2 wherever the loss is resolvable."""
    import numpy as np
    from gsmq.poro import PoroLayer, layered_wiff_modulus, layered_wiff_fd
    L1 = PoroLayer.from_moduli(20e9, 15e9, 50e9, 0.5e9, 0.10, 1e-13, 1e-3)    # compliant volatile band
    L2 = PoroLayer.from_moduli(40e9, 30e9, 50e9, 2.2e9, 0.02, 1e-15, 1e-3)    # stiff matrix
    w = 2 * np.pi * np.logspace(-4, 3, 15)
    Hc = layered_wiff_modulus(w, 0.1, 0.5, L1, L2)
    Hf, dis = layered_wiff_fd(w, 0.1, 0.5, L1, L2, N=4000)
    assert np.max(np.abs(Hf / Hc - 1)) < 1e-5
    ok = Hf.imag / Hf.real > 1e-4
    assert ok.sum() >= 6
    assert np.allclose(0.5 * w[ok] * Hf.imag[ok] * np.abs(1 / Hf[ok]) ** 2, dis[ok], rtol=2e-3)
