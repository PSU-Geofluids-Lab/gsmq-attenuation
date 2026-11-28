"""gsmq.DruckerPrager: the non-associated Drucker-Prager law as a bipotential material.
Every property is checked against something independent of the implementation: the yield condition, the flow rule,
the bipotential of gsmq.bipotential.dp_bipotential (extremality b = sigma:d_eps_p), finite differences of the step
(tangent), the tensor-space variational inequality (no reduction assumed), analytic limit states (triaxial strength,
dilatancy), frame indifference, homogeneity, first-order convergence in the step, and the general solver."""
import numpy as np
import pytest
import gsmq
from gsmq import DruckerPrager
from gsmq.bipotential import dp_bipotential

K, G, KC, AF, AG = 10.0, 6.0, 10.0, 0.5, 0.2
I3 = np.eye(3)


def make(ag=AG, k=KC, af=AF, K=K, G=G):
    return DruckerPrager(K, G, k, af, ag)


def rsym(rng, scale=1.0):
    A = rng.normal(size=(3, 3)); return 0.5 * (A + A.T) * scale


def random_strain(rng):
    return rsym(rng, 10 ** rng.uniform(-1, 1)) + rng.uniform(-1, 3) * rng.random() * I3


def tau_of(s):
    return np.sqrt(0.5 * np.tensordot(s, s))


def dev(A):
    return A - np.trace(A) / 3 * I3


def eps_eq(e):
    return np.sqrt(2 * np.tensordot(e, e))


# ----------------------------------------------------------------------------------- validation and state
def test_parameter_validation():
    for bad in (dict(K=-1), dict(G=0), dict(a_f=0.0), dict(a_g=0.6), dict(a_g=-0.1), dict(k=-1)):
        kw = dict(K=K, G=G, k=KC, a_f=AF, a_g=AG); kw.update(bad)
        with pytest.raises(ValueError):
            DruckerPrager(**kw)
    m = make()
    with pytest.raises(ValueError):
        m.step(np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0.0]]))              # not symmetric
    with pytest.raises(ValueError):
        m.step(np.eye(2))
    with pytest.raises(ValueError):
        m.return_map(I3 * 0.1, method="bogus")


def test_return_map_does_not_change_state_and_step_does():
    m = make(); E1 = np.diag([2.0, -0.5, 0.3])
    r = m.return_map(E1)
    assert np.all(m.eps_p == 0) and np.all(m.sigma == 0) and m.W_d == 0
    s = m.step(E1)
    assert np.allclose(s, r["sigma"]) and np.allclose(m.eps_p, r["deps_p"]) and m.W_d > 0
    m.reset(); assert np.all(m.eps_p == 0) and m.W_d == 0 and m.min_dW == np.inf


def test_elastic_step_is_linear_elasticity():
    m = make(); E1 = np.diag([1e-3, -2e-4, 5e-4]) + 1e-4 * (np.ones((3, 3)) - I3)
    r = m.return_map(E1)
    assert r["mode"] == "elastic" and np.allclose(r["sigma"], np.einsum("ijkl,kl->ij", m.stiffness(), E1))
    assert r["dW"] == 0 and np.all(r["deps_p"] == 0)


def test_stiffness_is_isotropic_elasticity_with_major_and_minor_symmetries():
    C = make().stiffness()
    assert np.allclose(C, C.transpose(2, 3, 0, 1)) and np.allclose(C, C.transpose(1, 0, 2, 3))
    E1 = np.diag([1.0, 2.0, 3.0]); s = np.einsum("ijkl,kl->ij", C, E1)
    assert abs(np.trace(s) / 3 - K * np.trace(E1)) < 1e-12 and np.allclose(dev(s), 2 * G * dev(E1))


# ----------------------------------------------------------------------------------- the law
def test_all_three_modes_satisfy_the_law_and_the_bipotential_is_extremal():
    """3000 random steps from random plastic states. Smooth: on the yield surface, flow along the stress deviator with
    dilatancy a_g. Apex: stress is the apex, flux inside the dilatancy fan. Every plastic step: b = sigma:d_eps_p
    (extremality), Fenchel-Young gap zero, dissipation positive."""
    rng = np.random.default_rng(0); seen = {"elastic": 0, "smooth": 0, "apex": 0}
    for _ in range(3000):
        m = make(); m.eps_p = rsym(rng, 0.3)
        r = m.return_map(random_strain(rng)); seen[r["mode"]] += 1
        if r["mode"] == "elastic":
            assert m.yield_function(r["sigma"]) <= 1e-12
            continue
        s, de = r["sigma"], r["deps_p"]
        th, e = np.trace(de), dev(de)
        assert m.yield_function(s) <= 1e-11                                # admissible, and
        assert th >= m.ag * eps_eq(e) - 1e-12                              # flux inside the dilatancy cone
        assert abs(r["bipotential"] - r["dW"]) < 1e-11 * (1 + abs(r["dW"]))   # extremality
        assert r["dW"] > 0
        if r["mode"] == "smooth":
            assert abs(m.yield_function(s)) < 1e-10                        # on the yield surface
            assert abs(th - m.ag * eps_eq(e)) < 1e-12 * (1 + eps_eq(e))    # theta = a_g eps_eq
            sd = dev(s)                                                     # e parallel to s: equality in Cauchy-Schwarz
            assert abs(np.tensordot(sd, e) - tau_of(sd) * eps_eq(e)) < 1e-9 * (1 + tau_of(sd) * eps_eq(e))
        else:
            assert abs(np.trace(s) / 3 - m.apex) < 1e-11 and np.abs(dev(s)).max() < 1e-11
    assert seen["smooth"] > 800 and seen["apex"] > 500 and seen["elastic"] > 200


def test_tensor_variational_inequality_holds_without_the_reduction_assumption():
    """The step solves, in the full tensor space, min over admissible flux d of  b(d, sigma*) + 1/2 d:C:d - sigma_tr:d
    with the force frozen at the solution sigma*. Random admissible tensor perturbations never lower the objective."""
    rng = np.random.default_rng(1); m = make(); C = m.stiffness(); n_checked = 0
    for _ in range(400):
        m.reset(); Enew = random_strain(rng); r = m.return_map(Enew)
        if r["mode"] == "elastic":
            continue
        s_tr = np.einsum("ijkl,kl->ij", C, Enew); s_star, d_star = r["sigma"], r["deps_p"]
        assert np.allclose(s_star, s_tr - np.einsum("ijkl,kl->ij", C, d_star))     # A = A_tr - M z
        phi = lambda d: dp_bipotential(d, s_star, m.k, m.af, m.ag, tol=1e-9 * (1 + np.abs(s_star).max())) \
            + 0.5 * np.tensordot(d, np.einsum("ijkl,kl->ij", C, d)) - np.tensordot(s_tr, d)   # noqa: E731
        p0 = phi(d_star); assert np.isfinite(p0)
        scale = np.abs(s_tr).max() * (np.abs(d_star).max() + 1e-12)
        for _k in range(40):
            dd = rsym(rng); dd *= 10 ** rng.uniform(-4, -0.5) * (np.abs(d_star).max() + 1e-12) / np.abs(dd).max()
            d2 = d_star + dd
            if np.trace(d2) < m.ag * eps_eq(dev(d2)):
                d2 = d2 + (m.ag * eps_eq(dev(d2)) - np.trace(d2) + 1e-12) / 3 * I3          # push into the cone
            v = phi(d2)
            if np.isfinite(v):
                assert v >= p0 - 1e-9 * scale
        n_checked += 1
    assert n_checked > 200


def test_apex_return_for_hydrostatic_tension_and_cohesionless_apex_at_origin():
    m = make(); E1 = 1.0 * I3                                              # p_tr = 3 K eps = 30 > apex p = 20
    r = m.return_map(E1)
    assert r["mode"] == "apex" and np.allclose(r["sigma"], m.apex * I3, atol=1e-12)
    assert abs(np.trace(r["deps_p"]) - (K * 3.0 - m.apex) / K) < 1e-12
    m0 = make(k=0.0); r0 = m0.return_map(1e-3 * I3)
    assert r0["mode"] == "apex" and np.abs(r0["sigma"]).max() < 1e-12       # cohesionless: tension strength is zero
    # in compression the cohesionless material with friction is elastic for hydrostatic states
    assert m0.return_map(-1e-3 * I3)["mode"] == "elastic"


def test_dilatancy_zero_gives_isochoric_plastic_flow():
    m = make(ag=0.0); rng = np.random.default_rng(2)
    for _ in range(200):
        r = m.return_map(random_strain(rng))
        if r["mode"] == "smooth":
            assert abs(np.trace(r["deps_p"])) < 1e-12 * (1 + np.abs(r["deps_p"]).max())


def test_associated_limit_has_normal_flow_and_symmetric_tangent_nonassociated_does_not():
    rng = np.random.default_rng(3); asym_assoc = 0.0; asym_non = 0.0
    for _ in range(200):
        E1 = random_strain(rng)
        ma, mn = make(ag=AF), make(ag=AG)
        ra = ma.return_map(E1)
        if ra["mode"] == "smooth":
            s = ra["sigma"]; sd = dev(s)
            normal = sd / (2 * tau_of(sd)) + AF / 3 * I3                    # gradient of f = tau + a_f p - k
            lam = eps_eq(dev(ra["deps_p"]))
            assert np.allclose(ra["deps_p"], lam * normal, atol=1e-10 * (1 + lam))
            Ca = ma.tangent(E1); asym_assoc = max(asym_assoc, np.abs(Ca - Ca.transpose(2, 3, 0, 1)).max())
        if mn.return_map(E1)["mode"] == "smooth":
            Cn = mn.tangent(E1); asym_non = max(asym_non, np.abs(Cn - Cn.transpose(2, 3, 0, 1)).max())
    assert asym_assoc < 1e-11 and asym_non > 0.05


def test_second_law_guard_and_dissipation_bookkeeping():
    m = make()
    with pytest.raises(AssertionError):
        m._guard(-1.0, 1.0)
    rng = np.random.default_rng(4); path = np.cumsum([rsym(rng, 0.4) for _ in range(60)], axis=0)
    m.simulate(path)
    assert m.min_dW > 0 and m.W_d > 0 and m.n_smooth + m.n_apex > 5


# ----------------------------------------------------------------------------------- tangent
def test_consistent_tangent_matches_central_finite_differences_in_every_mode():
    rng = np.random.default_rng(5); n = {"smooth": 0, "apex": 0, "elastic": 0}; worst = 0.0
    while min(n.values()) < 60:
        m = make(); m.eps_p = rsym(rng, 0.2); E1 = random_strain(rng); r = m.return_map(E1)
        if n[r["mode"]] >= 60 or (r["mode"] == "smooth" and tau_of(2 * G * dev(E1 - m.eps_p)) < 0.5):
            continue                                                       # skip tau_tr ~ 0 (curvature ~ 1/tau)
        C = m.tangent(E1); h = 1e-6
        for (a, b) in [(0, 0), (1, 1), (0, 1), (1, 2), (0, 2)]:
            Ek = np.zeros((3, 3)); Ek[a, b] = Ek[b, a] = 1.0
            rp, rm = m.return_map(E1 + h * Ek), m.return_map(E1 - h * Ek)
            if rp["mode"] == rm["mode"] == r["mode"]:
                fd = (rp["sigma"] - rm["sigma"]) / (2 * h); an = np.einsum("ijkl,kl->ij", C, Ek)
                worst = max(worst, np.abs(fd - an).max() / (1 + np.abs(an).max()))
        n[r["mode"]] += 1
    assert worst < 5e-6
    m = make(); assert np.all(m.tangent(1.0 * I3) == 0)                    # apex: stress independent of strain
    assert np.allclose(m.tangent(1e-4 * I3), m.stiffness())               # elastic


def test_tangent_gives_quadratic_newton_convergence_in_mixed_control():
    """Mixed control (axial strain prescribed, lateral stress fixed): Newton's method on the lateral strain with the
    consistent tangent converges quadratically. (A stress-target Newton solve is singular for perfect plasticity: the
    tangent has a null direction along the flow. Mixed control is well-posed.)"""
    m = make(K=1000.0, G=600.0); sc = -5.0; checked = 0
    for ea in (-0.02, -0.03, -0.05):
        m.reset(); m.eps = sc / (3 * m.K) * I3
        m.drained_triaxial(sc, -np.linspace(0, abs(ea) * 0.9, 60))         # bring the state into plastic flow
        el_true = m.eps[1, 1]
        f = lambda el: m.return_map(np.diag([ea, el, el]))["sigma"][1, 1] - sc      # noqa: E731
        el = el_true * (1 + 0.3); res = []
        for _ in range(8):
            r = abs(f(el)); res.append(r)
            if r < 1e-13:
                break
            C = m.tangent(np.diag([ea, el, el])); el -= f(el) / (C[1, 1, 1, 1] + C[1, 1, 2, 2])
        assert res[-1] < 1e-11, res
        big = [i for i in range(len(res) - 1) if res[i] > 1e-6]
        for i in big:                                                      # quadratic: r_{i+1} <= C r_i^2
            assert res[i + 1] <= 2e2 * res[i] ** 2 + 1e-13, res
        checked += len(big)
    assert checked >= 3


# ----------------------------------------------------------------------------------- symmetries
def test_frame_indifference():
    rng = np.random.default_rng(7)
    for _ in range(100):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        m1, m2 = make(), make(); ep = rsym(rng, 0.2); m1.eps_p = ep; m2.eps_p = Q @ ep @ Q.T
        E1 = random_strain(rng); r1 = m1.return_map(E1); r2 = m2.return_map(Q @ E1 @ Q.T)
        assert r1["mode"] == r2["mode"]
        assert np.allclose(Q @ r1["sigma"] @ Q.T, r2["sigma"], atol=1e-10 * (1 + np.abs(r1["sigma"]).max()))
        assert np.allclose(Q @ r1["deps_p"] @ Q.T, r2["deps_p"], atol=1e-10 * (1 + np.abs(r1["deps_p"]).max()))


def test_homogeneity_of_perfect_plasticity():
    """Scaling K, G and k by lambda scales the stress by lambda and leaves the plastic strain increment unchanged."""
    rng = np.random.default_rng(8)
    for lam in (1e-3, 7.0, 1e6):
        for _ in range(60):
            a, b = make(), make(K=lam * K, G=lam * G, k=lam * KC)
            E1 = random_strain(rng); ra, rb = a.return_map(E1), b.return_map(E1)
            assert ra["mode"] == rb["mode"]
            assert np.allclose(lam * ra["sigma"], rb["sigma"], rtol=1e-9, atol=1e-9 * lam)
            assert np.allclose(ra["deps_p"], rb["deps_p"], rtol=1e-9, atol=1e-12)


# ----------------------------------------------------------------------------------- analytic limit states
def test_drained_triaxial_strength_and_dilatancy():
    """Drained triaxial compression (lateral stress fixed at sigma_c): the deviator stress tends to the analytic
    strength q = (k - a_f sigma_c)/(1/sqrt(3) - a_f/3), and the plastic volumetric strain is a_g times the plastic
    shear strain throughout the flow (theta = a_g eps_eq with a fixed flow direction)."""
    sc = -5.0; m = make(K=1000.0, G=600.0); ax = -np.linspace(0, 0.08, 400)
    ea, el, sa, q, p, trp, eeq = m.drained_triaxial(sc, ax)
    q_theory = (KC - AF * sc) / (1 / np.sqrt(3) - AF / 3)
    assert abs(abs(q[-1]) - q_theory) < 1e-7 * q_theory                    # reaches the analytic strength ...
    assert np.all(np.abs(q) <= q_theory * (1 + 1e-9))                      # ... and never exceeds it
    flowing = eeq > 1e-6
    assert flowing.sum() > 100
    assert np.allclose(trp[flowing], AG * eeq[flowing], rtol=1e-9)         # dilatancy ratio a_g (exact)
    assert np.all(np.abs(sa[0] - sc) < 1e-10)                              # starts hydrostatic
    assert abs(np.trace(m.sigma) / 3 - (sc - abs(q[-1]) / 3)) < 1e-8       # p = sigma_c - q/3 on the compression path
    assert m.min_dW > 0


def test_triaxial_strength_grows_with_confinement_like_the_yield_line():
    m = make(K=1000.0, G=600.0); qs = []
    for sc in (-1.0, -5.0, -20.0):
        *_, q, p, trp, eeq = m.drained_triaxial(sc, -np.linspace(0, 0.2, 300))
        qs.append(abs(q[-1]))
        assert abs(qs[-1] - (KC - AF * sc) / (1 / np.sqrt(3) - AF / 3)) < 1e-6 * qs[-1]
    assert qs[0] < qs[1] < qs[2]


# ----------------------------------------------------------------------------------- step-size convergence
def _path(t, D1, D2):
    return t * D1 + t ** 2 * D2


def test_first_order_convergence_in_the_step_size():
    """Backward Euler is first-order accurate: on a non-proportional shear-dominated strain path the plastic strain (the
    state variable) and the stress converge to a very fine reference, with the error falling by about a factor 2 per
    halving of the step."""
    rng = np.random.default_rng(9)
    D1 = dev(rsym(rng, 1.0)) * 0.6 + 0.02 * I3; D2 = dev(rsym(rng, 1.0)) * 0.6
    def run(N):
        m = make()
        for t in np.linspace(0, 1, N + 1)[1:]:
            m.step(_path(t, D1, D2))
        return m
    ref = run(4096)
    assert ref.mode == "smooth" and ref.n_smooth > 500 and ref.n_apex == 0
    ep_err = {}; s_err = {}
    for N in (16, 32, 64, 128):
        m = run(N); ep_err[N] = np.abs(m.eps_p - ref.eps_p).max(); s_err[N] = np.abs(m.sigma - ref.sigma).max()
    for err in (ep_err,):
        ratios = [err[16] / err[32], err[32] / err[64], err[64] / err[128]]
        assert err[16] > err[32] > err[64] > err[128] > 0
        assert all(1.5 < r < 2.7 for r in ratios), (err, ratios)
    assert s_err[128] < s_err[16]


# ----------------------------------------------------------------------------------- the general solver route
def test_general_solver_route_equals_closed_form_step():
    rng = np.random.default_rng(10); modes = set()
    for _ in range(150):
        m = make(); m.eps_p = rsym(rng, 0.2); E1 = random_strain(rng)
        a = m.return_map(E1); b = m.return_map(E1, method="general")
        assert a["mode"] == b["mode"]; modes.add(a["mode"])
        assert np.allclose(a["sigma"], b["sigma"], atol=1e-8 * (1 + np.abs(a["sigma"]).max()))
        assert np.allclose(a["deps_p"], b["deps_p"], atol=1e-8 * (1 + np.abs(a["deps_p"]).max()))
        if a["mode"] != "elastic":
            assert b["solver"].converged and abs(b["bipotential"] - b["dW"]) < 1e-8 * (1 + abs(b["dW"]))
    assert modes == {"elastic", "smooth", "apex"}


def test_general_solver_path_equals_closed_form_path():
    rng = np.random.default_rng(11); path = np.cumsum([rsym(rng, 0.3) for _ in range(40)], axis=0)
    a, b = make(), make()
    sa = a.simulate(path); sb = b.simulate(path, method="general")
    assert np.abs(sa - sb).max() < 1e-7 and abs(a.W_d - b.W_d) < 1e-8 * a.W_d
    assert a.n_smooth == b.n_smooth and a.n_apex == b.n_apex


def test_package_exports():
    assert gsmq.DruckerPrager is DruckerPrager and hasattr(gsmq, "bipotential_solver")
    assert "DruckerPrager" in gsmq.__all__
