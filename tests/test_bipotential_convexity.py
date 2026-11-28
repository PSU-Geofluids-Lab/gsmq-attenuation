"""Stage-2 bipotential checks (audit 2026-09-24, item B/C): separate convexity + Fenchel-Young.
DP: repaired form passes; the SI form (flux restricted to the cone SURFACE) fails convexity in the
flux. SCAM: associative dual potential is convex in Y with d phi*/dY = Ddot; gated SCAM b obeys FY."""
import numpy as np
import gsmq
from gsmq.bipotential import dp_bipotential, check_bipotential, scam_bipotential, scam_dual_potential

K_, AF, AG = 10.0, 0.5, 0.2


def _dev(rng):
    A = rng.normal(size=(3, 3)); A = 0.5 * (A + A.T); return A - np.trace(A) / 3 * np.eye(3)


def _eeq(e):
    return np.sqrt(2 * np.tensordot(e, e))


def force(rng):
    p = rng.uniform(-30, K_ / AF); s0 = _dev(rng); t0 = np.sqrt(0.5 * np.tensordot(s0, s0))
    tau = (K_ - AF * p) * (1.0 if rng.random() < 0.3 else rng.uniform(0, 1))
    return s0 * tau / t0 + p * np.eye(3)


def flux(rng):
    e = _dev(rng) * rng.uniform(0.1, 3)
    extra = 0.0 if rng.random() < 0.3 else rng.exponential(1.0)
    return e + (AG * _eeq(e) + extra) / 3 * np.eye(3)


def test_dp_repaired_is_separately_convex_and_FY():
    b = lambda x, s: dp_bipotential(x, s, K_, AF, AG)  # noqa: E731
    r = check_bipotential(b, flux, force, n=4000)
    assert r["tested"] > 1000
    assert r["fails_convex_flux"] == 0 and r["fails_convex_force"] == 0 and r["fails_FY"] == 0


def test_dp_extremal_on_flow_rule():
    """On the yield surface with the non-associated flow (theta = ag eps_eq, deviatoric flow along
    the stress deviator), b = <sig, ep> exactly."""
    rng = np.random.default_rng(5)
    for _ in range(50):
        p = rng.uniform(-20, K_ / AF - 1); s0 = _dev(rng); t0 = np.sqrt(0.5 * np.tensordot(s0, s0))
        sig = s0 * (K_ - AF * p) / t0 + p * np.eye(3)
        lam = rng.uniform(0.1, 2.0)
        e = lam * s0 / t0 / 2.0                      # deviatoric flow along the stress deviator
        ep = e + AG * _eeq(e) / 3 * np.eye(3)
        assert abs(dp_bipotential(ep, sig, K_, AF, AG) - np.tensordot(sig, ep)) < 1e-9 * (1 + abs(np.tensordot(sig, ep)))


def test_dp_SI_form_is_not_convex_in_flux():
    def b_si(ep, sig):
        p = np.trace(sig) / 3; s = sig - p * np.eye(3)
        if np.sqrt(0.5 * np.tensordot(s, s)) > K_ - AF * p + 1e-12:
            return np.inf
        th = np.trace(ep); e = ep - th / 3 * np.eye(3); ee = _eeq(e)
        if abs(th - AG * ee) > 1e-9 * (1 + ee):
            return np.inf
        return (K_ - (AF - AG) * p) * ee
    def flux_surface(rng):
        e = _dev(rng) * rng.uniform(0.1, 3); return e + AG * _eeq(e) / 3 * np.eye(3)
    r = check_bipotential(b_si, flux_surface, force, n=1500)
    assert r["fails_convex_flux"] > 0.9 * r["tested"]


def test_scam_dual_potential_convex_and_generates_rate():
    m = gsmq.SCAMModel()
    pc, D = 150e6, 1.5 * m.D0
    fD, fp = m.f(D), abs(m.fp)
    dsig_of_Y = lambda Y: np.sqrt(6.0 * Y / (fp * m.G0)) * m.G0 * fD  # noqa: E731
    Ys = np.linspace(2e6, 1.2e7, 9)
    assert m.D_dot(dsig_of_Y(8e6), pc, D) > 0            # non-trivial state (K_I > 0)
    phis = np.array([scam_dual_potential(Y, m, dsig_of_Y, pc, D) for Y in Ys])
    assert np.all(np.diff(phis, 2) >= -1e-12 * np.abs(phis).max())      # convex
    h = 2e3; Y0 = 8e6
    dphi = (scam_dual_potential(Y0 + h, m, dsig_of_Y, pc, D, n=4000)
            - scam_dual_potential(Y0 - h, m, dsig_of_Y, pc, D, n=4000)) / (2 * h)
    Dd = m.D_dot(dsig_of_Y(Y0), pc, D)
    assert abs(dphi / Dd - 1) < 1e-2


def test_scam_bipotential_gated_obeys_FY():
    rng = np.random.default_rng(2)
    C, KIC, n = 1e-3, 1e6, 20
    for _ in range(20000):
        Dd = rng.exponential(1e-6) if rng.random() < 0.9 else -rng.exponential(1e-6)
        Y, Xi = rng.uniform(0, 1e6), rng.normal(0, 1e6)
        b = scam_bipotential(Dd, Y, Xi, C, KIC, n)
        assert (not np.isfinite(b)) or b >= Y * Dd - 1e-9 * (1 + abs(b))


def _graph(ag):
    """(flux, force) pairs on the DP flow rule with dilatancy ag."""
    def g(rng):
        p = rng.uniform(-20, K_ / AF - 1); s0 = _dev(rng); t0 = np.sqrt(0.5 * np.tensordot(s0, s0))
        sig = s0 * (K_ - AF * p) / t0 + p * np.eye(3)
        e = rng.uniform(0.1, 2.0) * s0 / t0 / 2.0
        return e + ag * _eeq(e) / 3 * np.eye(3), sig
    return g


def test_graph_check_passes_on_flow_rule_and_catches_wrong_flow_law():
    """Review round 2 (M15): random pairs rarely reach the flow-rule graph; the graph sampler must
    certify the intended law and flag a different one (here: dilatancy 0.1 instead of AG)."""
    b = lambda x, s: dp_bipotential(x, s, K_, AF, AG)  # noqa: E731
    ok = check_bipotential(b, flux, force, n=200, graph_sampler=_graph(AG))
    assert ok["fails_graph"] == 0 and ok["fails_FY"] == 0
    bad = check_bipotential(b, flux, force, n=50, graph_sampler=_graph(0.1))
    assert bad["fails_graph"] > 0


def test_dp_parameter_range_guard():
    import pytest
    with pytest.raises(ValueError):
        dp_bipotential(np.eye(3), np.zeros((3, 3)), K_, 0.2, 0.5)       # ag > af
    with pytest.raises(ValueError):
        dp_bipotential(np.eye(3), np.zeros((3, 3)), K_, 0.5, -0.1)      # ag < 0
