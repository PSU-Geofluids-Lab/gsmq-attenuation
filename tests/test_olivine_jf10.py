"""OlivineJF10: the full Jackson & Faul (2010) extended Burgers as an exact GSM.
Certifies: (1) generalized-Burgers GSM == direct Gibbs J* (exact dual); (2) matches the VBRc
transcription with matched quadrature; (3) monotonic Q^-1(T) at long period (no truncated-band
roll-over); (4) complete relaxation (Maxwell) and sum rule; (5) finer grains attenuate more."""
import numpy as np
import pytest
import gsmq
from gsmq import vbr_reference as vr, vbr_bridge as vb

W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731


@pytest.mark.parametrize("fit", ["bg_only", "bg_peak"])
def test_matches_vbrc_transcription(fit):
    f = np.logspace(-4, 1, 30)
    for T, d in [(1273.0, 3e-3), (1573.0, 1e-2)]:
        m = gsmq.OlivineJF10(T=T, P=2e9, d=d, fit=fit, ntau=500)
        r = vr.eburgers_vbrc(f, T, 2e9, d * 1e6, fit=fit)
        tol = 1e-8 if fit == "bg_only" else 2e-2      # peak: our log-normal grid differs from VBRc's
        assert np.allclose(m.Qinv(W(f)), r["Qinv"], rtol=tol)


def test_gsm_is_exact_gibbs_dual():
    m = gsmq.OlivineJF10(T=1500.0, P=3e9, d=5e-3, ntau=150)
    f = np.logspace(-7, 2, 40)
    Jd = vb.compliance_prony_Jstar(W(f), m.J_U, m.dJ_ret, m.tau_ret, m.eta_ss)
    assert np.allclose(m.compliance(W(f)), Jd, rtol=1e-9)


def test_no_rolloff_at_long_period_high_T():
    for f in (1e-2, 2.2366e-5):
        q = [gsmq.OlivineJF10(T=T, P=3e9, d=3e-3, ntau=150).Qinv(W([f]))[0] for T in range(1300, 1901, 100)]
        assert np.all(np.diff(q) > 0)


def test_complete_relaxation_and_sum_rule():
    m = gsmq.OlivineJF10(T=1600.0, P=3e9, d=3e-3, ntau=150)
    assert abs(m.C_relax) < 1e-6 * m.C_u
    assert np.isclose(m.Delta_n.sum(), float(m.B @ np.linalg.solve(m.K, m.B)), rtol=1e-6)


def test_finer_grains_attenuate_more():
    q = [gsmq.OlivineJF10(T=1573.0, P=3e9, d=d, ntau=150).Qinv(W([0.05]))[0] for d in (1e-3, 3e-3, 1e-2)]
    assert q[0] > q[1] > q[2]


def test_secular_spectrum_equals_dense_gep_when_well_conditioned():
    """Secular-equation roots == dense eigh(K, H) for a moderate-range chain; one mode per variable."""
    from scipy import linalg
    rng = np.random.default_rng(1)
    tau = np.logspace(-2, 3, 25); dJ = rng.uniform(0.2, 1.0, 25) * 1e-12
    m = gsmq.GSMModel.from_retardation(1 / 60e9, dJ, tau, eta_ss=1e17)
    lam = linalg.eigh(m.K, m.H, eigvals_only=True)
    assert m.tau_n.size == 26
    assert np.allclose(np.sort(1 / m.tau_n), np.sort(lam), rtol=1e-8)
    f = np.logspace(-6, 3, 30)
    assert np.allclose(m.compliance(W(f)),
                       vb.compliance_prony_Jstar(W(f), 1 / 60e9, dJ, tau, 1e17), rtol=1e-10)
