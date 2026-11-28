"""
Test certifies: the nonlinear dislocation creep/anelasticity model (Breithaupt et al. 2023;
                Hein et al. 2025) reproduces the papers' own results.
Pattern:         T4 (benchmark recovery against published experiments/models).
Pass criteria:   (1) transient stress-reduction creep matches Breithaupt Fig 2 in SENSE and
                 MAGNITUDE (forward creep for small reductions; reverse/Bauschinger strain ~1e-3 for
                 large reductions); (2) forced-oscillation attenuation is amplitude-INDEPENDENT at
                 small stress amplitude (linear viscoelastic) and increases at large amplitude
                 (Hein's amplitude-dependent attenuation); Q^-1 > 0.
Reference:       Breithaupt et al. 2023 PNAS (10.1073/pnas.2203448120) Fig 2 + Table S1;
                 Hein et al. 2025 JGR (10.1029/2025JB031674).
"""
import numpy as np
from gsmq.dislocation import DislocationCreep


def _transient_model():
    from gsmq.dislocation import breithaupt_stress_dip_model
    return breithaupt_stress_dip_model()


def test_transient_creep_bauschinger_sense_and_magnitude():
    m, sig0, sr0 = _transient_model()
    def ep_end(red, tmax):
        t = np.linspace(0, tmax, 3000)
        _, ep = m.transient(t, lambda tt: sig0 * (1 - red / 100), sr0)
        return ep
    # small reduction -> forward creep of order 1e-3
    ep5 = ep_end(5, 100)
    assert ep5[-1] > 1e-3 and ep5.min() >= -1e-5
    # large reductions -> net reverse (Bauschinger) strain, magnitude ~1e-3
    ep69 = ep_end(69, 1000); ep79 = ep_end(79, 1000)
    assert ep69.min() < -5e-4 and ep79[-1] < -1e-3
    assert ep79[-1] < ep69[-1]            # larger reduction -> more reverse strain


def test_forced_oscillation_fixed_bias_both_branches():
    """Audit P1-A: at FIXED bias, Q^-1 is nearly amplitude-independent for sigma_A << sigma_ref
    (~84 MPa at 1473 K) in BOTH branches; the strong 'amplitude dependence' in v1 came from scaling
    the bias with the amplitude. Q^-1 depends strongly on the bias (through the steady Taylor stress)."""
    for lg in (True, False):
        m = DislocationCreep(T=1473.0, d=1e-3, large_grain=lg)
        r = [m.forced_oscillation_full(1e-3, sa, 20e6, ncyc=30, ppc=300) for sa in (0.5e6, 5e6, 15e6)]
        q = np.array([x["Qinv"] for x in r])
        assert np.all(q > 0)
        assert np.max(np.abs(q / q[0] - 1)) < 0.05             # flat at fixed bias
        assert r[-1]["THD"] > r[0]["THD"]                         # nonlinearity shows in harmonics
        assert abs(r[1]["Qinv_loop"] / r[1]["Qinv"] - 1) < 0.02  # loop area == tan(delta_1)
    m = DislocationCreep(T=1473.0, d=1e-3, large_grain=True)
    q_lo = m.forced_oscillation_full(1e-3, 1e6, 5e6)["Qinv"]
    q_hi = m.forced_oscillation_full(1e-3, 1e6, 50e6)["Qinv"]
    assert q_hi > 5 * q_lo                                        # bias (sigma_rho) controls Q


def test_af_term_in_dissipation_nonnegative():
    m = DislocationCreep(T=1473.0, d=1e-3, large_grain=False)
    rng = np.random.default_rng(0)
    for s, r in zip(rng.uniform(-200e6, 200e6, 200), rng.uniform(1e6, 300e6, 200)):
        assert m.dissipation(s, r) >= -1e-9


def test_rates_are_potential_gradients():
    # every flux must equal the analytic gradient of a convex potential (GSM structure)
    m = DislocationCreep(T=1473.0, d=1e-3)
    sigma, sr = 80e6, 40e6
    ed_fd = m.eps_dot(sigma, sr)
    ed_an = m.Aprime * sr ** 2 * np.sinh((sigma - sr - m.sig_d) / m.sig_ref)
    assert abs(ed_fd - ed_an) / abs(ed_an) < 1e-5
    rf_fd = m.recovery_flux(sr)
    rf_an = m.Rpipe * sr ** 5 + m.Rgb * sr ** 3 * m.sig_d
    assert abs(rf_fd - rf_an) / abs(rf_an) < 1e-5
    # second law: dissipation >= 0 for arbitrary states
    for s, r in [(80e6, 40e6), (10e6, 90e6), (-50e6, 30e6)]:
        assert m.dissipation(s, r) >= -1e-6


def test_steady_state_consistency():
    # at steady state sigma_rho_dot = 0 and eps_dot = recovery rate
    m = DislocationCreep(T=1523.0, large_grain=True)
    sr = m.steady_state_sig_rho(150e6)
    assert abs(m.sig_rho_dot(150e6, sr)) < 1e-6 * m.M * m.eps_dot(150e6, sr) + 1e-12


def test_small_amplitude_limit_is_backstress_sls_at_sigma_p_equal_bias():
    """The nonlinear model's small-amplitude Q^-1 equals its tangent linearisation: a uniaxial SLS
    with the SAME unrelaxed modulus E_U and Hein's E_R, eta evaluated at sigma_p = bias (the steady
    Taylor stress) -- to <2% from 1e-5 to 1e-2 Hz, i.e. on both flanks of the peak. (Review round 2:
    the earlier comparison against the SHEAR BackstressModel mixed E_U with 3 G_U.) VBRc's
    sigma_p = 0.8 bias lowers Delta ~ sigma_p^2 by exactly (0.8)^2: a linearisation-point convention."""
    import gsmq
    m = DislocationCreep(T=1473.0, d=1e-3, large_grain=True)
    bias = 5e6
    sls = m.tangent_sls(bias)                                                  # sigma_p = bias
    for f in (1e-5, 1e-4, 1e-3, 1e-2):
        q_nl = m.forced_oscillation_full(f, 0.05 * bias, bias, ncyc=30, ppc=300)["Qinv"]
        assert abs(q_nl / sls.Qinv(2 * np.pi * np.array([f]))[0] - 1) < 0.02
    w = 2 * np.pi * np.array([1e-3])
    r = (gsmq.BackstressModel(T=1473.0, sig_MPa=bias / 1e6 / 0.8, d=1e-3).Qinv(w)[0]
         / gsmq.BackstressModel(T=1473.0, sig_MPa=bias / 1e6, d=1e-3).Qinv(w)[0])
    assert abs(r - 1 / 0.8 ** 2) < 0.02                         # high-f flank: Q^-1 ~ Delta


def test_exact_tangent_is_burgers_and_matches_nonlinear_model():
    """The exact small-amplitude linearisation (from the model's own rate equations) is a Burgers GSM
    -- back-stress SLS + the linearised steady-creep dashpot -- and reproduces the nonlinear
    forced-oscillation Q^-1 on both flanks and at both biases (<0.2% large-grain, <1.5% full
    polycrystal). Hein's SLS omits the dashpot and misses by ~20% at 1e-5 Hz, 20 MPa."""
    for lg, tol in ((True, 2e-3), (False, 1.5e-2)):
        m = DislocationCreep(T=1473.0, d=1e-3, large_grain=lg)
        for b in (5e6, 20e6):
            tg = m.tangent_gsm(b)
            assert np.isfinite(tg.eta_ss) and tg.C_relax == 0.0             # fluid: steady creep
            for f in (1e-5, 1e-3):
                q = m.forced_oscillation_full(f, 0.02 * b, b, ncyc=40, ppc=400)["Qinv"]
                assert abs(q / tg.Qinv(2 * np.pi * np.array([f]))[0] - 1) < tol
    m = DislocationCreep(T=1473.0, d=1e-3, large_grain=True)
    q = m.forced_oscillation_full(1e-5, 0.4e6, 20e6, ncyc=40, ppc=400)["Qinv"]
    assert q / m.tangent_sls(20e6).Qinv(2 * np.pi * np.array([1e-5]))[0] > 1.15


def test_analytic_tangent_exact_at_low_bias():
    """The analytic tangent partials agree with finite differences of the model's rate equations, and
    the dashpot equals the inverse slope of steady creep, down to 1 MPa bias (effective stress ~1 Pa),
    on both branches. Before the 2026-09-26 fix (1 Pa steady-state tolerance, cosh-1 cancellation,
    finite-difference dashpot) the dashpot was wrong by 1-30 % below 5 MPa."""
    for lg in (True, False):
        m = DislocationCreep(T=1473.0, d=1e-3, large_grain=lg)
        for b in (1e6, 5e6, 20e6, 100e6):
            pa, pf = m.tangent_partials(b), m.tangent_fd_partials(b)
            for k in ("a", "b", "c", "lam"):
                assert abs(pa[k] / pf[k] - 1) < 1e-6
            h = 1e-3 * b
            slope = (m.tangent_partials(b + h)["eps_dot_ss"] - m.tangent_partials(b - h)["eps_dot_ss"]) / (2 * h)
            assert abs(m.tangent_gsm(b).eta_ss * slope - 1) < 1e-5


def test_optional_lattice_recovery_term():
    """Breithaupt et al. (2023) SI eq. [25] lattice-diffusion recovery -R'_lat sigma_rho^3 (default off):
    it is the gradient of the convex term R'_lat sigma_rho^4/4, lowers the steady Taylor stress, and the
    analytic tangent stays exact with it switched on."""
    m0 = DislocationCreep(T=1473.0, d=1e-3, large_grain=True)
    sr0 = m0.steady_state_sig_rho(5e6)
    Rlat = m0.Rpipe * sr0 ** 2                      # comparable to pipe recovery at 5 MPa
    m = DislocationCreep(T=1473.0, d=1e-3, large_grain=True, Rlat=Rlat)
    x = 0.8 * sr0
    assert abs(m.recovery_flux(x) / (m.Rpipe * x ** 5 + Rlat * x ** 3) - 1) < 1e-6
    assert m.steady_state_sig_rho(5e6) < sr0
    pa, pf = m.tangent_partials(5e6), m.tangent_fd_partials(5e6)
    for k in ("a", "b", "c", "lam"):
        assert abs(pa[k] / pf[k] - 1) < 1e-6
    h = 5e3
    slope = (m.tangent_partials(5e6 + h)["eps_dot_ss"] - m.tangent_partials(5e6 - h)["eps_dot_ss"]) / (2 * h)
    assert abs(m.tangent_gsm(5e6).eta_ss * slope - 1) < 1e-5
