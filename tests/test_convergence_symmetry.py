"""
Test certifies: Andrade discretization converges to the Mellin continuum; time-temperature
                superposition is an exact invariance of the linear GSM.
Certifies prior: docs/priors.md P-LIM-ANDRADE, P-NUM-CONV ; P-SUM-1 (exact for all N)
Certifies eq:    Paper I SI: Andrade prefactor (sec), Arrhenius a_T
Pattern:         T2 (convergence), T5 (symmetry/invariance)
Pass criterion:  sum rule exact (any N); Q^-1 -> continuum as N grows; TTS rel err < 1e-10
Reference:       Paper I SI (I_alpha = pi/(2 cos) exact); modal decoupling => TTS exact
"""
import numpy as np
import gsmq
from gsmq.models import _andrade_spectrum


def test_sum_rule_exact_for_all_N():
    # P-SUM-1 is structural: ΣΔ = C_u - C_relax for ANY discretization N
    for N in [10, 50, 200, 800]:
        m = gsmq.AndradeModel(80e9, 65e9, 0.26, 1e-3, 1e3, N=N)
        assert abs(m.Delta_n.sum() - (80e9 - 65e9)) < 1e-6 * 80e9


def test_andrade_Qinv_converges_in_N():
    # Q^-1 at a fixed in-band frequency converges as N increases (Cauchy: successive diffs shrink)
    alpha = 0.26
    fw = np.array([2 * np.pi * 0.3])
    vals = []
    for N in [50, 100, 200, 400, 800]:
        m = gsmq.AndradeModel(80e9, 65e9, alpha, 1e-4, 1e4, N=N)
        vals.append(float(m.Qinv(fw)[0]))
    d1 = abs(vals[2] - vals[1]); d2 = abs(vals[3] - vals[2]); d3 = abs(vals[4] - vals[3])
    assert d3 < d2 < d1                              # monotone Cauchy convergence
    # log-grid trapezoidal rate ~ O(1/N^2): each N-doubling shrinks the increment by ~2-4x
    assert d2 < 0.6 * d1 and d3 < 0.6 * d2
    assert d3 / max(vals[-1], 1e-30) < 5e-3          # converged to <0.5% at N=800


def test_andrade_prefactor_is_sec_not_cot():
    # absorption-band Q^-1 ~ (pi D0 sec(alpha pi/2)/(2 C_u)) w^-alpha  (sec, the VERIFIED prefactor)
    alpha = 0.26
    Cu, Cr = 80e9, 65e9
    m = gsmq.AndradeModel(Cu, Cr, alpha, 1e-6, 1e8, N=1000)
    # D0 from normalization: Delta_n = D0 tau^alpha dlnt ; recover D0
    tau, Delta = _andrade_spectrum(Cu, Cr, alpha, 1e-6, 1e8, 1000)
    dlnt = np.log(1e8 / 1e-6) / (1000 - 1)
    D0 = Delta[0] / (tau[0] ** alpha * dlnt)
    f = 0.5; w = 2 * np.pi * f
    pred_sec = (np.pi * D0 / (2 * Cu)) * (1 / np.cos(alpha * np.pi / 2)) * w ** (-alpha)
    q = float(m.Qinv(np.array([w]))[0])
    assert abs(q - pred_sec) / pred_sec < 0.05       # matches sec to 5%
    pred_cot = (np.pi * D0 / (2 * Cu)) * (np.cos(alpha*np.pi/2)/np.sin(alpha*np.pi/2)) * w ** (-alpha)
    assert abs(q - pred_cot) / pred_cot > 0.5        # clearly NOT cot (F=2.12 away)


def test_time_temperature_superposition_invariance():
    # P / T5: Q^-1(w; T) == Q^-1(w * a_T^{-1}; T_ref) exactly (modal decoupling)
    base = gsmq.AndradeModel(80e9, 65e9, 0.26, 5e-3, 2e3, N=300)
    aT = gsmq.arrhenius_shift(1450.0, 1273.0)
    w = 2 * np.pi * np.logspace(-3, 2, 30)
    q_scaled = base.Qinv(w, tau_scale=aT)            # apply shift
    q_shifted = base.Qinv(w * aT)                    # shift frequency instead
    assert np.allclose(q_scaled, q_shifted, rtol=1e-10, atol=0.0)
