"""Regression tests for the careful line-by-line review (2026-09-24)."""
import warnings
import numpy as np
import pytest
import gsmq
from gsmq.bipotential import ArmstrongFrederick


def _JM(m, w):
    tr, dJ, eta = m.retardation_spectrum()
    J = 1 / m.C_u + np.sum(dJ[None] / (1 + 1j * w[:, None] * tr[None]), axis=1)
    if np.isfinite(eta):
        J = J + 1 / (1j * w * eta)
    return J * m.complex_modulus(w), tr, eta


@pytest.mark.parametrize("k", [1e8, 1e9, 3e10, 7e10])
@pytest.mark.parametrize("eta", [1e12, 1e15, 1e19, 1e21])
def test_fluid_retardation_no_double_dashpot(k, eta):
    """Maxwell and Burgers are fluids: the retardation spectrum must not add a spurious slow mode
    that duplicates the steady-state dashpot (round-off in C_relax once did this)."""
    for m in (gsmq.MaxwellModel(k, eta), gsmq.BurgersModel(k, 0.7 * k, eta, 0.01 * eta)):
        tau_M = eta / k
        w = np.logspace(-3, 3, 25) / tau_M
        JM, tr, e = _JM(m, w)
        assert np.isfinite(e)
        assert tr.size == m.n_dof - 1
        assert np.max(np.abs(JM - 1)) < 1e-8


@pytest.mark.parametrize("T,d", [(1300.0, 1e-2), (1500.0, 3e-3), (1700.0, 5e-3)])
def test_olivine_retardation_roundtrip(T, d):
    m = gsmq.OlivineJF10(T=T, P=3e9, d=d, ntau=80)
    tr, dJ, eta = m.retardation_spectrum()
    w = np.logspace(-14, 2, 40) * 2 * np.pi
    JM, _, _ = _JM(m, w)
    assert np.max(np.abs(JM - 1)) < 1e-7


def test_af_return_map_consistency():
    """Stress returned by the AF return map must equal X_{n+1} + sigma_y n (on the yield surface)
    and match E (eps - eps_p) independent of step size."""
    for nstep in (20, 200):
        af = ArmstrongFrederick()
        errs = []
        for e in np.linspace(0, 0.02, nstep):
            sig = af.step_strain(e)
            sig = sig[0] if isinstance(sig, tuple) else sig
            errs.append(abs(sig - af.E * (e - af.ep)))
        assert max(errs) < 1e-6 * af.sigma_y


def test_modulus_no_cancellation_at_long_period():
    """M' must stay positive (Q^-1 > 0) far below the Maxwell frequency (hostile review: C_u - sum
    Delta cancellation gave Q^-1 = -3e7 for JF10 at 1573 K, 10 um)."""
    m = gsmq.OlivineJF10(T=1573.0, P=0.2e9, d=1e-5, ntau=100)
    w = np.logspace(-12, 0, 13) / m.tau_M
    q = m.Qinv(w)
    assert np.all(q > 0)
    # fluid limit: Q^-1 -> 1/(w tau_eff) with M' ~ w^2, i.e. log-slope -1
    s = np.polyfit(np.log(w[:4]), np.log(q[:4]), 1)[0]
    assert abs(s + 1) < 1e-3


@pytest.mark.parametrize("Tn", [0.85, 0.98])
def test_premelt_calibrated_keeps_G_U_and_roundtrips(Tn):
    from gsmq.vbr_bridge import premelt_gsm
    Gu, tm = 60e9, 1e9
    m = premelt_gsm(Gu, tm, Tn)
    w_hi = np.array([1e20 / tm])                         # p = 1e-20: above every retained mode
    assert abs(abs(m.complex_modulus(w_hi))[0] / Gu - 1) < 1e-3
    assert m.calib_misfit < 0.12                         # whole fit window, up to p = 100
    w = np.logspace(-14, 3, 30) / tm
    JM, _, _ = _JM(m, w)
    assert np.max(np.abs(JM - 1)) < 1e-7


def test_mxw_calibrated_keeps_G_U():
    from gsmq.vbr_bridge import mxw_gsm
    m = mxw_gsm(60e9, 1e9)
    assert abs(abs(m.complex_modulus(np.array([1e11])))[0] / 60e9 - 1) < 1e-3


def test_mush_guards_and_roundtrip():
    with pytest.raises(ValueError):
        gsmq.MushJF10(phi=-0.01)
    with pytest.raises(ValueError):
        gsmq.MushJF10(phi=0.25)
    m = gsmq.MushJF10(phi=0.05, T=1600.0, P=4.7e9, d=5e-3, ntau=80)
    JM, _, e = _JM(m, np.logspace(-14, 2, 30) * 2 * np.pi)
    assert np.isfinite(e) and np.max(np.abs(JM - 1)) < 1e-7
