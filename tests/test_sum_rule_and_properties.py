"""
Test certifies: sum-rule EQUALITY (energy conservation) + thermodynamic-admissibility properties.
Certifies prior: docs/priors.md P-SUM-1, P-PASS-1, P-DISS-1, P-POS-1/2, P-MONO-T, P-MONO-PHI, P-SPD-1/2
Certifies eq:    Paper I: sum rule, modal times and strengths, Q^-1 = M''/M'
Pattern:         T3 (conservation), T8 (property-based)
Pass criterion:  sum-rule rel err < 1e-8 ; positivity/passivity strict ; signs as predicted
Reference:       Paper I (sum rule to machine precision); Arrhenius +alpha Ea/RT^2
"""
import numpy as np
import pytest
import gsmq
from gsmq.core import GSMModel


def _rand_spd(n, rng, s):
    A = rng.standard_normal((n, n))
    return s * (A @ A.T + n * np.eye(n))


@pytest.mark.parametrize("n", [1, 2, 3, 5, 10, 50])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sum_rule_equality_random_spd(n, seed):
    # P-SUM-1: sum_n Delta_n == B^T K^{-1} B  for ANY SPD K, H  [T3 conservation]
    rng = np.random.default_rng(seed)
    K = _rand_spd(n, rng, 1e10); H = _rand_spd(n, rng, 1e9)
    B = rng.standard_normal(n) * 1e10
    m = GSMModel(K, H, B, C_u=8e10, validate=False)
    bkb = float(B @ np.linalg.solve(K, B))
    assert abs(m.Delta_n.sum() - bkb) / abs(bkb) < 1e-8


def test_passivity_and_positivity():
    # P-PASS-1 / P-POS-1: M'' >= 0 and M' > 0 and Q^-1 >= 0 over the spectrum
    m = gsmq.OlivineModel(T=1400.0)
    f = np.logspace(-5, 3, 400); w = 2 * np.pi * f
    Mp = m.M_prime(w); Mpp = m.M_double_prime(w)
    assert np.all(Mp > 0)
    assert np.all(Mpp >= -1e-12 * m.C_u)
    assert np.all(m.Qinv(w) >= -1e-12)


def test_positive_relaxation_times_and_weights():
    # P-POS-2 / P-DISS-1: tau_n>0, lambda_n>0, Delta_n>=0
    m = gsmq.AndradeModel(80e9, 65e9, 0.3, 1e-3, 1e3, N=120)
    assert np.all(m.tau_n > 0) and np.all(m.eigenvalues > 0) and np.all(m.Delta_n >= 0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_qinv_increases_with_temperature(seed):
    # P-MONO-T: at fixed f in-band, Q^-1 increases with T (thermally activated)
    rng = np.random.default_rng(seed)
    f = 10 ** rng.uniform(-2, 0)                    # 0.01..1 Hz, in band
    w = np.array([2 * np.pi * f])
    Ts = [1200, 1300, 1400, 1500]
    q = [float(gsmq.OlivineModel(T=T).Qinv(w)[0]) for T in Ts]
    assert all(q[i] < q[i + 1] for i in range(len(q) - 1))


def test_mush_budget_is_non_monotonic_with_peak_near_0p122():
    # P-MONO-PHI: relaxation budget C_u(phi)-C_relax(phi) peaks at an interior phi ~ 0.122
    phis = np.linspace(0, 0.3, 61)
    budget = np.array([gsmq.MushModel(phi_melt=p).relaxation_budget() for p in phis])
    ipk = int(np.argmax(budget))
    assert 0 < ipk < len(phis) - 1                  # interior maximum (non-monotonic)
    assert abs(phis[ipk] - 0.122) < 0.01
    assert abs(budget[ipk] / 1e9 - 37.4) < 0.5


def test_spd_validation_rejects_indefinite():
    # P-SPD: non-SPD K must be rejected
    with pytest.raises(ValueError):
        GSMModel([[1.0, 2.0], [2.0, 1.0]], np.eye(2), [1.0, 0.0], C_u=1.0)  # eigenvalues -1,3


@pytest.mark.parametrize("n", [1, 2, 5, 20, 50])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_prony_equals_direct_resolvent_random_spd(n, seed):
    """Independent path (ported from talk/code/verify_models.py V6): the modal Prony modulus equals the direct
    resolvent M(w) = C_u - B^T (K + i w H)^-1 B for random SPD K, H over eight decades of frequency."""
    rng = np.random.default_rng(seed)
    K = _rand_spd(n, rng, 1e10); H = _rand_spd(n, rng, 1e9)
    B = rng.standard_normal(n) * 1e10
    C_u = 1.2 * float(B @ np.linalg.solve(K, B))
    m = GSMModel(K, H, B, C_u=C_u, validate=False)
    w = np.logspace(-4, 4, 40)
    direct = np.array([C_u - B @ np.linalg.solve(K + 1j * wi * H, B) for wi in w])
    assert np.max(np.abs(m.complex_modulus(w) - direct) / np.abs(direct)) < 1e-10
