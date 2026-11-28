"""General bipotential solver (gsmq.bipotential_solver): the frozen-force iteration with an exact active-set inner
solve, validated against INDEPENDENT closed forms (the Armstrong-Frederick return map by bisection in
gsmq.bipotential; the Drucker-Prager closed-form step derived in paper1/si2), with theory-based checks of the
contraction factor and of the failure modes. Claims tested are the ones the docstring and SI2 make."""
import numpy as np
import pytest
from gsmq.bipotential import ArmstrongFrederick
from gsmq.bipotential_solver import (solve_step, ArmstrongFrederickLaw, DruckerPragerLaw, SeparableLaw,
                                     BipotentialSolverError, optimality_gap)
import gsmq.bipotential_solver as bs

E, A_, G_, SY = 70e3, 20e3, 80.0, 200.0
K, G, KC, AF, AG = 10.0, 6.0, 10.0, 0.5, 0.2


def dp_closed(p_tr, tau_tr, K=K, G=G, k=KC, af=AF, ag=AG):
    f = tau_tr + af * p_tr - k
    if f <= 0:
        return p_tr, tau_tr, "elastic"
    dl = f / (G + af * ag * K)
    if dl * G <= tau_tr:
        return p_tr - K * ag * dl, tau_tr - G * dl, "smooth"
    return k / af, 0.0, "apex"


def af_states(n, seed, tiny=False):
    """Random AF states (X, plastic strain) and strain increments, returning (af_model, eps) for plastic steps only."""
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        af = ArmstrongFrederick(E, A_, G_, SY)
        X = rng.uniform(-0.95, 0.95) * A_ / G_; af.chi = X / A_; af.ep = rng.uniform(-5e-3, 5e-3)
        scale = 10 ** rng.uniform(-6, 0) if tiny else 1.0
        eps = af.ep + rng.uniform(-3e-2, 3e-2) * scale
        if abs(E * (eps - af.ep) - X) > SY:
            out.append((af, eps, X))
    return out


# ----------------------------------------------------------------------------------- basic behaviour
def test_elastic_step_returns_zero_flux():
    law = DruckerPragerLaw(KC, AF, AG)
    r = solve_step(law, np.diag([K, G]), np.array([-3.0, 2.0]))          # tau < k - af p: inside
    assert r.mode == "elastic" and r.iterations == 0 and np.all(r.z == 0) and r.converged and r.dissipation == 0


def test_associative_separable_law_solved_exactly():
    """Perfect plasticity (associative): the frozen force does not enter, so the iteration stops immediately and
    z = (sigma_tr - sigma_y)/E, A = sigma_y."""
    for n, sig_tr in ((1, 350.0), (-1, -420.0)):
        r = solve_step(SeparableLaw(SY, n), np.array([[E]]), np.array([sig_tr]))
        assert r.iterations <= 3
        assert abs(r.A[0] - n * SY) < 1e-9 and abs(r.z[0] - (sig_tr - n * SY) / E) < 1e-15


def test_input_validation():
    law = DruckerPragerLaw(KC, AF, AG)
    with pytest.raises(ValueError):
        solve_step(law, np.diag([K, -1.0]), np.array([1.0, 30.0]))       # not SPD
    with pytest.raises(ValueError):
        solve_step(law, np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([1.0, 30.0]))   # not symmetric
    with pytest.raises(ValueError):
        solve_step(law, np.eye(3), np.array([1.0, 30.0]))                # shape mismatch
    with pytest.raises(ValueError):
        solve_step(law, np.diag([K, G]), np.array([1.0, 30.0]), relax=0.0)
    with pytest.raises(ValueError):
        solve_step(law, np.diag([K, G]), np.array([1.0, 30.0]), inner="bogus")
    with pytest.raises(ValueError):
        DruckerPragerLaw(KC, 0.2, 0.5)                                    # a_g > a_f
    with pytest.raises(ValueError):
        ArmstrongFrederickLaw(-1.0, 1.0, 1.0)


def test_nonconvergence_is_reported_never_returned_silently():
    law = DruckerPragerLaw(KC, AF, AG); M = np.diag([K, G]); A = np.array([2.0, 30.0])
    with pytest.raises(BipotentialSolverError):
        solve_step(law, M, A, maxit=1, tol=1e-15)
    r = solve_step(law, M, A, maxit=1, tol=1e-15, strict=False)
    assert r.converged is False


# ----------------------------------------------------------------------------------- Armstrong-Frederick
def test_af_general_matches_independent_return_map():
    """500 random plastic AF steps (both loading signs, overshoot from 1e-6 to O(1) of the yield stress)."""
    worst = 0.0
    for af, eps, X in af_states(500, 1, tiny=True):
        sig, dp, Xn = af._return_map(eps)
        n = np.sign(E * (eps - af.ep) - X)
        r = solve_step(ArmstrongFrederickLaw(A_, G_, SY, n), np.diag([E, A_]), np.array([E * (eps - af.ep), -X]))
        assert r.converged and r.mode == "plastic"
        assert np.sign(r.z[0]) == n
        worst = max(worst, abs(r.A[0] - sig) / SY, abs(-r.A[1] - Xn) / (A_ / G_), abs(abs(r.z[0]) - dp) / dp)
    assert worst < 1e-7


def test_regression_wrong_kkt_point_at_the_barrier():
    """Bug found while writing the solver: for a state with large back stress the active-set enumeration accepted
    z = 0 (the barrier n e = 0) using the meaningless clipped gradient, returning dp ~ 3e-10 instead of 3.3e-4."""
    X = 235.66706530634823; sig_tr = -(SY + 35.66987224421263) + X
    r = solve_step(ArmstrongFrederickLaw(A_, G_, SY, -1), np.diag([E, A_]), np.array([sig_tr, -X]))
    af = ArmstrongFrederick(E, A_, G_, SY); af.chi = X / A_
    sig, dp, Xn = af._return_map(sig_tr / E)
    assert abs(abs(r.z[0]) - dp) / dp < 1e-7 and dp > 3e-4


def test_af_inner_solvers_agree():
    """Active-set enumeration ('kkt') and SLSQP + Newton polish are independent inner solvers."""
    for af, eps, X in af_states(60, 2):
        n = np.sign(E * (eps - af.ep) - X)
        args = (ArmstrongFrederickLaw(A_, G_, SY, n), np.diag([E, A_]), np.array([E * (eps - af.ep), -X]))
        a = solve_step(*args, inner="kkt"); b = solve_step(*args, inner="slsqp")
        assert np.allclose(a.A, b.A, rtol=1e-6, atol=1e-6) and np.allclose(a.z, b.z, rtol=1e-5, atol=1e-12)


def test_af_cyclic_history_general_equals_closed_form():
    """A +-2% strain cycle (400 steps): stress, back stress and cumulative dissipation of the general solver equal the
    closed-form integrator; every increment is non-negative."""
    eps = np.concatenate([np.linspace(0, .02, 100), np.linspace(.02, -.02, 200), np.linspace(-.02, .02, 200)])
    a = ArmstrongFrederick(E, A_, G_, SY); b = ArmstrongFrederick(E, A_, G_, SY)
    s1, X1 = a.simulate(eps); s2, X2 = b.simulate(eps, method="general")
    assert np.abs(s1 - s2).max() < 1e-7 and np.abs(X1 - X2).max() < 1e-7
    assert abs(a.Dcum - b.Dcum) < 1e-9 * a.Dcum
    assert b.min_D_inc >= -1e-12
    assert np.abs(X2).max() < A_ / G_                                     # back stress stays below saturation


def test_af_general_method_rejects_unknown_option():
    with pytest.raises(ValueError):
        ArmstrongFrederick().step_strain(0.01, method="nope")


# ----------------------------------------------------------------------------------- Drucker-Prager (reduced)
@pytest.mark.parametrize("ag", [0.0, 0.1, 0.2, 0.35, 0.5])
def test_dp_general_matches_closed_form_including_apex(ag):
    law = DruckerPragerLaw(KC, AF, ag); M = np.diag([K, G]); rng = np.random.default_rng(int(ag * 100) + 7)
    seen = {"smooth": 0, "apex": 0}; worst = 0.0
    for _ in range(400):
        p_tr, tau_tr = rng.uniform(-30, 60), rng.uniform(0, 40)
        p, tau, mode = dp_closed(p_tr, tau_tr, ag=ag)
        if mode == "elastic":
            continue
        r = solve_step(law, M, np.array([p_tr, tau_tr])); seen[mode] += 1
        assert r.converged
        worst = max(worst, abs(r.A[0] - p) / (1 + abs(p)), abs(r.A[1] - tau) / (1 + tau))
    assert seen["smooth"] > 50 and seen["apex"] > 20
    assert worst < 1e-9


def test_dp_inner_solvers_agree_and_nelder_mead_fallback_on_1d():
    law = DruckerPragerLaw(KC, AF, AG); M = np.diag([K, G])
    for A in ([12.0, 25.0], [-15.0, 30.0], [40.0, 8.0]):
        a = solve_step(law, M, np.array(A), inner="kkt"); b = solve_step(law, M, np.array(A), inner="slsqp")
        assert np.allclose(a.A, b.A, rtol=1e-8, atol=1e-8)
    r = solve_step(SeparableLaw(SY, 1), np.array([[E]]), np.array([300.0]), inner="nelder-mead")
    assert abs(r.A[0] - SY) < 1e-5


def test_custom_inner_callable_is_used():
    calls = []
    def inner(law, M, A_tr, A_k, z0):
        calls.append(1); return bs._inner_kkt(law, M, A_tr, A_k, z0, 0.2, 1.0)[0]
    law = DruckerPragerLaw(KC, AF, AG); M = np.diag([K, G])
    r = solve_step(law, M, np.array([12.0, 25.0]), inner=inner)
    ref = solve_step(law, M, np.array([12.0, 25.0]))
    assert r.inner == "callable" and len(calls) >= 1 and np.allclose(r.A, ref.A, atol=1e-8)


def test_result_is_extremal_admissible_dissipative_and_optimal():
    """The verified quantities of StepResult, and the optimality screen of the inner solution."""
    cases = [(DruckerPragerLaw(KC, AF, AG), np.diag([K, G]), np.array([12.0, 25.0])),
             (DruckerPragerLaw(KC, AF, AG), np.diag([K, G]), np.array([40.0, 8.0])),        # apex
             (ArmstrongFrederickLaw(A_, G_, SY, 1), np.diag([E, A_]), np.array([420.0, -60.0])),
             (ArmstrongFrederickLaw(A_, G_, SY, -1), np.diag([E, A_]), np.array([-350.0, 30.0]))]
    for law, M, A_tr in cases:
        r = solve_step(law, M, A_tr, certify=True)
        scale = np.abs(A_tr).max() * np.abs(r.z).max()
        assert r.converged and r.force_ok and abs(r.gap) < 1e-8 * scale and r.dissipation > 0
        assert r.certificate > -1e-8                                       # no random feasible perturbation lowers phi
        assert law.force_ok(A_tr - M @ r.z, 1e-8 * np.abs(A_tr).max())


def test_optimality_screen_detects_a_wrong_point():
    law = DruckerPragerLaw(KC, AF, AG); M = np.diag([K, G]); A_tr = np.array([12.0, 25.0])
    r = solve_step(law, M, A_tr)
    A_fp = r.A                                                             # the frozen force at the fixed point is A itself
    good = optimality_gap(law, M, A_tr, A_fp, r.z)
    bad = optimality_gap(law, M, A_tr, A_fp, r.z * np.array([1.0, 0.7]) + np.array([0.0, 0.02]))
    assert good > -1e-8 and bad < -1e-6


# ----------------------------------------------------------------------------------- theory: contraction factor
def test_dp_contraction_factor_matches_measured_convergence_rate():
    """paper1/si2: on the smooth branch the undamped frozen-force map is linear with slope rho = K a_g (a_f - a_g)/(G + K a_g^2);
    the measured ratio of successive residuals equals rho."""
    for Kk, Gg, af, ag in ((10.0, 6.0, 0.5, 0.2), (10.0, 6.0, 0.8, 0.3), (5.0, 1.0, 0.6, 0.15)):
        law = DruckerPragerLaw(KC, af, ag); rho = law.contraction_factor(Kk, Gg); assert 0.02 < rho < 1
        r = solve_step(law, np.diag([Kk, Gg]), np.array([-4.0, 40.0]), accelerate=False, tol=1e-14)
        p, tau, mode = dp_closed(-4.0, 40.0, Kk, Gg, KC, af, ag); assert mode == "smooth"
        # the map has slope -rho, so the residual mixes a sign-alternating component and the one-step ratio
        # alternates; the two-step ratio is exactly rho^2
        two = [r.history[i + 2] / r.history[i] for i in range(1, 5)]
        assert np.allclose(two, rho ** 2, rtol=0.03), (two, rho ** 2)
        assert np.allclose([r.A[0], r.A[1]], [p, tau], rtol=1e-10, atol=1e-10)


def test_divergent_undamped_map_is_rescued_by_adaptive_damping():
    """rho > 1 (K/G large and steep friction): the plain iteration diverges, the damped iteration converges to the
    closed-form step."""
    Kk, Gg, af, ag = 100.0, 1.0, 1.0, 0.25
    law = DruckerPragerLaw(KC, af, ag); rho = law.contraction_factor(Kk, Gg); assert rho > 2
    A = np.array([-2.0, 30.0]); p, tau, mode = dp_closed(A[0], A[1], Kk, Gg, KC, af, ag); assert mode == "smooth"
    r = solve_step(law, np.diag([Kk, Gg]), A, accelerate=False, maxit=800)
    assert r.converged and r.omega < 1.0
    assert np.allclose(r.A, [p, tau], rtol=1e-8, atol=1e-8)


def test_anderson_acceleration_preserves_the_answer_and_helps_on_slow_states():
    """The extrapolation never changes the fixed point (the stopping test is the raw map residual). It is not a uniform
    win: on generic states it is neutral, on slowly contracting near-yield states (overshoot down to 1e-6 of the
    yield stress) it removes about a third of the passes."""
    for tiny, gain in ((False, None), (True, 0.85)):
        plain, fast = [], []
        for af, eps, X in af_states(80, 1, tiny=tiny):
            n = np.sign(E * (eps - af.ep) - X)
            args = (ArmstrongFrederickLaw(A_, G_, SY, n), np.diag([E, A_]), np.array([E * (eps - af.ep), -X]))
            a = solve_step(*args, accelerate=False); b = solve_step(*args, accelerate=True)
            assert np.allclose(a.A, b.A, rtol=1e-8, atol=1e-7) and np.allclose(a.z, b.z, rtol=1e-6, atol=1e-13)
            plain.append(a.iterations); fast.append(b.iterations)
        if gain:
            assert np.mean(fast) < gain * np.mean(plain)
        else:
            assert np.mean(fast) < 1.15 * np.mean(plain)


def test_solution_is_independent_of_the_starting_force():
    law = DruckerPragerLaw(KC, AF, AG); M = np.diag([K, G]); A = np.array([12.0, 25.0])
    ref = solve_step(law, M, A)
    for A0 in ([0.0, 0.0], [15.0, 1.0], [-30.0, 40.0]):
        r = solve_step(law, M, A, A0=np.array(A0))
        assert np.allclose(r.A, ref.A, atol=1e-9)


# ----------------------------------------------------------------------------------- defence in depth
def test_a_wrong_inner_solver_cannot_produce_a_converged_result():
    """An inner solver that returns z = 0 (leaving A = A_tr outside the elastic domain) must not look converged: the
    stopping test uses the UNPROJECTED map residual (a fixed point of the projected map need not solve the step) and the
    final verification checks admissibility, the Fenchel-Young gap and the dissipation."""
    law = DruckerPragerLaw(KC, AF, AG); M = np.diag([K, G]); A = np.array([12.0, 25.0])
    zero = lambda law_, M_, A_tr, A_k, z0: np.zeros(2)                      # noqa: E731
    r = solve_step(law, M, A, inner=zero, strict=False, maxit=25, accelerate=False)
    assert r.converged is False and r.iterations == 25 and r.residual > 1e-3
    assert not r.force_ok
    with pytest.raises(BipotentialSolverError):
        solve_step(law, M, A, inner=zero, maxit=25)


def test_unguarded_barrier_law_is_still_solved_because_the_interior_set_is_tried_first():
    """Even if a law does not declare its singular constraint strict, the enumeration tries the unconstrained
    (interior) minimiser first and finds the closed-form return map (documents the order of the enumeration)."""
    class Unguarded(ArmstrongFrederickLaw):
        def strict_constraints(self):
            return ()
    X = 235.66706530634823; sig_tr = -(SY + 35.66987224421263) + X
    r = solve_step(Unguarded(A_, G_, SY, -1), np.diag([E, A_]), np.array([sig_tr, -X]))
    af = ArmstrongFrederick(E, A_, G_, SY); af.chi = X / A_
    sig, dp, Xn = af._return_map(sig_tr / E)
    assert r.converged and abs(abs(r.z[0]) - dp) / dp < 1e-6


def test_undamped_iteration_converges_for_every_dilatancy_iff_K_af2_below_8G():
    """paper1/si2: rho = K a_g (a_f - a_g)/(G + K a_g^2) < 1 for every dilatancy 0 <= a_g <= a_f if and only if K a_f^2 < 8 G.
    (rho < 1 is equivalent to h(a_g) = (K/G) a_g (a_f - 2 a_g) < 1, and h is largest at a_g = a_f/4 with value (K/G) a_f^2/8.)"""
    rng = np.random.default_rng(12)
    for _ in range(300):
        af = rng.uniform(0.05, 2.0); Gg = rng.uniform(0.5, 5.0)
        ags = np.linspace(0, af, 4001)
        rho_max = lambda Kk: max(DruckerPragerLaw(1.0, af, a).contraction_factor(Kk, Gg) for a in ags)  # noqa: E731
        Kc = 8 * Gg / af ** 2
        assert rho_max(0.99 * Kc) < 1.0 and rho_max(1.01 * Kc) > 1.0
        rho = np.array([DruckerPragerLaw(1.0, af, a).contraction_factor(1.01 * Kc, Gg) for a in ags])
        assert abs(ags[rho > 1][0] - af / 4) < 0.1 * af and (rho > 1).sum() > 0     # first violation is near a_f/4
