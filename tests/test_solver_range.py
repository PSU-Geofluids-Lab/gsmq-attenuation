"""
The secular route over wide spectra and over the full range in which the models are fitted or extrapolated
(Paper I SI, Section S3; repro/paper1/si_solver_range.py is the full sweep). Priors: P-SUM-1, P-NUM-CONV.

Each accuracy test is paired with the failure it guards against: SciPy's default dense driver (LAPACK
divide and conquer, dsygvd) on the same matrices, which must fail where the secular route passes.
"""
import warnings
import numpy as np
import pytest
from scipy import linalg

from gsmq.core import GSMModel, _secular_spectrum
from gsmq.materials import OlivineJF10
from gsmq import vbr_bridge as vb

mp = pytest.importorskip("mpmath")


def chain(D, per_dec=2, alpha=0.3, maxwell_dec=None):
    n = int(round(D * per_dec)) + 1
    tau = np.logspace(0.0, D, n)
    w = tau ** alpha
    eta = np.inf if maxwell_dec is None else tau.max() * 10.0 ** maxwell_dec
    return 1.0, w / w.sum(), tau, eta


def mp_spectrum(J_U, dJ, tau, eta, dps=90):
    """Rates and strengths of the same chain from a 90-digit symmetric eigensolver."""
    mp.mp.dps = dps
    dJm = [mp.mpf(x) for x in dJ]; tm = [mp.mpf(x) for x in tau]
    k = [1 / x for x in dJm]; et = [t / x for t, x in zip(tm, dJm)]
    if np.isfinite(eta):
        k.append(mp.mpf(0)); et.append(mp.mpf(eta))
    n = len(k); s = [1 / mp.sqrt(e) for e in et]; G = 1 / mp.mpf(J_U)
    C = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            C[i, j] = (G + (k[i] if i == j else 0)) * s[i] * s[j]
    E, Q = mp.eigsy(C)
    lam = np.array([float(E[i]) for i in range(n)])
    Dl = np.array([float(mp.fsum(-G * s[i] * Q[i, kk] for i in range(n)) ** 2 / E[kk]) for kk in range(n)])
    o = np.argsort(lam)
    return lam[o], Dl[o]


@pytest.mark.parametrize("D,mx", [(27, None), (30, 5)])
def test_secular_exact_over_27_to_35_decades_and_dense_default_fails(D, mx):
    J_U, dJ, tau, eta = chain(D, maxwell_dec=mx)
    m = GSMModel.from_retardation(J_U, dJ, tau, eta)
    o = np.argsort(1 / m.tau_n); lam_s, D_s = (1 / m.tau_n)[o], m.Delta_n[o]
    lam, Dm = mp_spectrum(J_U, dJ, tau, eta)
    assert np.log10(lam.max() / lam.min()) > 26
    assert np.max(np.abs(lam_s / lam - 1)) < 1e-13
    assert np.max(np.abs(D_s - Dm)) / Dm.sum() < 1e-12
    # the failure this guards against: the default dense driver on the same (K, H)
    lam_d = np.sort(linalg.eigh(m.K, m.H, eigvals_only=False, driver="gvd")[0])
    assert np.max(np.abs(lam_d / lam - 1)) > 1e-3


def test_general_constructor_uses_qr_driver_on_wide_chain():
    """GSMModel(K, H) on a 20-decade chain: within 1e-6 of the secular route (dsygvd errs by order 1)."""
    m_ref = GSMModel.from_retardation(*chain(20, per_dec=4))
    m = GSMModel(m_ref.K, m_ref.H, m_ref.B, m_ref.C_u)
    lam_ref = np.sort(1 / m_ref.tau_n)
    assert np.max(np.abs(np.sort(1 / m.tau_n) / lam_ref - 1)) < 1e-6
    lam_d = np.sort(linalg.eigh(m_ref.K, m_ref.H, driver="gvd")[0])
    assert np.max(np.abs(lam_d / lam_ref - 1)) > 1e-2


def test_root_closer_to_its_pole_than_the_bracket_is_kept():
    """A Kelvin element of tiny strength next to a strong one: its root lies within 1e-12 (relative) of its
    pole, where no bracket can hold it. It is returned from first-order perturbation, to full precision."""
    tau = np.array([1.0, 1.0 * np.exp(1.0e-4), 10.0, 100.0])
    dJ = np.array([1e-11, 0.3, 0.2, 0.1])               # the first element is ~1e-11 of the anelastic total
    lam, Dl = _secular_spectrum(1.0, dJ, tau, np.inf)
    assert lam.size == tau.size
    i = np.argmin(np.abs(lam - 1.0))
    assert 0 < abs(lam[i] - 1.0) < 1e-12                 # unbracketable: inside the 1e-12 offset of its pole
    mp.mp.dps = 60
    dJm = [mp.mpf(x) for x in dJ]; tm = [mp.mpf(x) for x in tau]
    F = lambda x: 1 + mp.fsum(d / (1 - x * t) for d, t in zip(dJm, tm))
    Fs = lambda x: -mp.fsum(d * t / (1 - x * t) ** 2 for d, t in zip(dJm, tm))
    # the strong neighbour (rate exp(-1e-4)) sits just below, so the root lies between it and the pole at 1
    a, b = (1 / tm[1]) * (1 + mp.mpf(10) ** -40), mp.mpf(1) - mp.mpf(10) ** -40
    assert F(a) < 0 < F(b)
    for _ in range(300):
        c = (a + b) / 2
        a, b = (a, c) if F(c) > 0 else (c, b)
    lam_mp = (a + b) / 2
    assert abs(lam[i] / float(lam_mp) - 1) < 4 * np.finfo(float).eps     # the rate to a few ulp
    assert abs(Dl[i] / float(-1 / (lam_mp * Fs(lam_mp))) - 1) < 1e-6


def _dual(m):
    lam = 1 / m.tau_n
    w = np.logspace(np.log10(lam.min()) - 3, np.log10(lam.max()) + 3, 300)
    J = m.J_U + np.sum(m.dJ_ret[None, :] / (1 + 1j * w[:, None] * m.tau_ret[None, :]), axis=1)
    if np.isfinite(m.eta_ss):
        J = J + 1 / (1j * w * m.eta_ss)
    return float(np.max(np.abs(m.complex_modulus(w) * J - 1)))


@pytest.mark.parametrize("fit", ["bg_only", "bg_peak"])
@pytest.mark.parametrize("T,P,d", [(900.0, 0.0, 1e-6), (900.0, 15e9, 5e-2), (2000.0, 0.0, 1e-6),
                                   (2000.0, 15e9, 5e-2), (1500.0, 3e9, 5e-3)])
def test_olivine_builds_with_every_mode_at_the_corners_of_its_range(fit, T, P, d):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = OlivineJF10(T=T, P=P, d=d, fit=fit)
    assert m.tau_n.size == m.dJ_ret.size + 1
    assert _dual(m) < 1e-11


@pytest.mark.parametrize("build", [lambda: vb.premelt_gsm(70e9, 1e5, 1.05, phi=0.05, mode="exact"),
                                   lambda: vb.premelt_gsm(70e9, 1e5, 0.6, mode="exact"),
                                   lambda: vb.mxw_gsm(70e9, 1e12, mode="exact")])
def test_27_decade_master_curves_build(build):
    m = build()
    assert np.log10(m.tau_n.max() / m.tau_n.min()) > 26
    assert _dual(m) < 1e-11
