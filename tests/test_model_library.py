"""Rheological model library (gsmq.rheology_library + read-outs in gsmq.models): every published linear model
as a GSM. For each model: the GSM route reproduces the published closed form (where that form is an exact
Kramers-Kronig pair) to <= 1e-8, the sum rule holds, Q^-1 >= 0 (passivity), causality (KK), and the limits.
Also certifies the Cole finding (T25 eq. 14 overstates the peak loss by ~23% relative to its own spectrum)."""
import warnings
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from gsmq.models import MaxwellModel, StandardLinearSolid, BurgersModel
from gsmq import rheology_library as rl
from gsmq import vbr_bridge as vb

G_SIL, ETA_SIL = 70e9, 1e20            # T25 Fig. 3 silicates
W_BROAD = np.logspace(-9, 3, 49)       # rad/s: GIA/tidal -> seismic


def rel(a, b):
    return np.max(np.abs(np.asarray(a) / np.asarray(b) - 1))


def sum_rule_rel(m):
    bkb = float(m.B @ np.linalg.solve(m.K, m.B))
    return abs(m.Delta_n.sum() - bkb) / bkb


# ------------------------------------------------------------------ classical finite GSMs
def test_maxwell_all_readouts_match_T25():
    m = MaxwellModel(G_SIL, ETA_SIL)
    w = np.logspace(-14, -6, 17)
    t = np.logspace(5, 12, 15)
    assert rel(m.complex_modulus(w), m.modulus_analytical(w)) < 1e-12        # T25 eq. 18
    assert rel(m.compliance(w), m.compliance_analytical(w)) < 1e-12
    assert rel(m.creep_function(t), m.creep_analytical(t)) < 1e-12
    assert rel(m.relaxation_function(t), m.relaxation_analytical(t)) < 1e-12
    assert rel(m.Qinv(w), m.Qinv_analytical(w)) < 1e-12
    # T25 Fig. 4 'optimal viscosity': Im M at fixed w peaks at w eta/G = 1 with value G/2
    w0 = 2 * np.pi / (3.55 * 86400)
    etas = np.logspace(12, 20, 4001)
    im = [MaxwellModel(G_SIL, e).M_double_prime(np.array([w0]))[0] for e in etas[::40]]
    k = int(np.argmax(im))
    assert abs(np.log10(etas[::40][k] * w0 / G_SIL)) < 0.05 and abs(im[k] / (G_SIL / 2) - 1) < 1e-3


def test_sls_readouts_and_sum_rule():
    m = StandardLinearSolid(40e9, 20e9, 1e15)
    w, t = np.logspace(-9, -2, 15), np.logspace(2, 8, 13)
    assert rel(m.compliance(w), m.compliance_analytical(w)) < 1e-12
    assert rel(m.creep_function(t), m.creep_analytical(t)) < 1e-12
    assert rel(m.relaxation_function(t), m.relaxation_analytical(t)) < 1e-12
    assert sum_rule_rel(m) < 1e-12 and m.C_relax > 0
    # tau_ret/tau_rel = C_u/C_relax
    tr, _, _ = m.retardation_spectrum()
    assert abs(tr[0] / m.tau_n[0] - m.C_u / m.C_relax) < 1e-10 * m.C_u / m.C_relax


def test_burgers_closed_form_gep_and_readouts():
    m = BurgersModel(k_M=60e9, k_K=30e9, eta_M=1e18, eta_K=1e16)
    tau, D = m.relaxation_spectrum_analytical()
    assert rel(m.tau_n, tau) < 1e-10 and rel(m.Delta_n, D) < 1e-10
    assert abs(D.sum() / m.k_M - 1) < 1e-12 and m.C_relax == 0.0
    t = np.logspace(2, 11, 19)
    assert rel(m.creep_function(t), m.creep_analytical(t)) < 1e-9
    t = np.logspace(2, 9, 15)                                  # G(t) underflows to 0 beyond ~1e10 s
    assert rel(m.relaxation_function(t), m.relaxation_analytical(t)) < 1e-9
    assert rel(m.compliance(W_BROAD * 1e-3), m.compliance_analytical(W_BROAD * 1e-3)) < 1e-10


def test_kelvin_voigt_is_the_sls_limit():
    kv = rl.KelvinVoigtModel(30e9, 1e15)
    w = np.logspace(-3, 3, 25) / kv.tau_KV
    assert rel(kv.compliance(w), kv.compliance_analytical(w)) < 1e-8
    t = np.logspace(-2, 2, 9) * kv.tau_KV
    assert np.max(np.abs(kv.creep_function(t) - kv.creep_analytical(t))) * kv.G < 1e-8
    assert rel(kv.Qinv(w), kv.Qinv_analytical(w)) < 1e-5       # error (w tau)^2/ratio
    # convergence: error of J* ~ 1/stiffness_ratio
    errs = [rel(rl.KelvinVoigtModel(30e9, 1e15, r).compliance(w), kv.compliance_analytical(w)) for r in (1e3, 1e6)]
    assert errs[0] / errs[1] > 5e2


# ------------------------------------------------------------------ Andrade
@pytest.mark.parametrize("alpha", [0.2, 0.3, 1 / 3])
def test_andrade_chain_reproduces_closed_form(alpha):
    m = rl.AndradeCreepModel.from_tobie(G_SIL, ETA_SIL, alpha)
    assert rel(m.compliance(W_BROAD), m.compliance_analytical(W_BROAD)) < 1e-8
    t = np.logspace(-6, 11, 35)
    assert rel(m.creep_function(t), m.creep_analytical(t)) < 1e-8
    assert sum_rule_rel(m) < 1e-8 and m.C_relax == 0.0
    assert np.all(m.Qinv(np.logspace(-14, 6, 81)) > 0)


def test_andrade_tail_summation_matters():
    beta = 1.0 / (G_SIL * (ETA_SIL / G_SIL) ** 0.3)
    w = np.logspace(-6, 0, 13)
    kw = dict(tau_min=1e-8, tau_max=1e10)
    ref = rl.AndradeCreepModel(G_SIL, beta, 0.3, eta=ETA_SIL, **kw).compliance_analytical(w)
    e_t = rel(rl.AndradeCreepModel(G_SIL, beta, 0.3, eta=ETA_SIL, tails=True, **kw).compliance(w), ref)
    e_n = rel(rl.AndradeCreepModel(G_SIL, beta, 0.3, eta=ETA_SIL, tails=False, **kw).compliance(w), ref)
    assert e_t < 1e-8 and e_n > 1e-5 and e_n > 1e3 * e_t


def test_efroimsky_mapping_and_rudge_identity():
    alpha, zeta = 0.3, 2.5
    m = rl.AndradeCreepModel.from_efroimsky(G_SIL, ETA_SIL, alpha, zeta)
    tau_M = ETA_SIL / G_SIL
    assert abs(m.beta * G_SIL * tau_M ** alpha - zeta ** (-alpha)) < 1e-12
    assert abs(rl.AndradeCreepModel.zeta_from_beta(m.beta, G_SIL, ETA_SIL, alpha) / zeta - 1) < 1e-12
    J_r = vb.rudge_diffusion_Jstar(W_BROAD, G_SIL, tau_M, alpha, zeta * tau_M)
    assert rel(m.compliance(W_BROAD), J_r) < 1e-8
    t25 = rl.AndradeCreepModel.from_tobie(G_SIL, ETA_SIL, alpha, beta_norm=1.0)
    assert abs(t25.zeta - 1) < 1e-12


def test_pure_andrade_relaxation_is_mittag_leffler():
    beta = 1.0 / (G_SIL * 1e5 ** 0.3)
    m = rl.AndradeCreepModel(G_SIL, beta, 0.3)
    t = np.logspace(-4, 8, 13)
    assert rel(m.relaxation_function(t), rl.andrade_relaxation_function(t, G_SIL, beta, 0.3)) < 1e-8


def test_andrade_closed_form_is_kk_pair():
    beta = 1.0 / (G_SIL * 1e5 ** 0.3)
    m = rl.AndradeCreepModel(G_SIL, beta, 0.3)
    w = np.logspace(-6, -2, 5)
    J1 = rl.kk_storage_from_loss(lambda x: -np.imag(m.compliance_analytical(x)), w, 1 / G_SIL)
    assert rel(J1, m.compliance_analytical(w).real) < 1e-7


def test_pseudo_andrade_matches_one_frequency_only():
    a = rl.AndradeCreepModel.from_tobie(G_SIL, ETA_SIL, 0.3)
    w0 = 2 * np.pi / (12.42 * 3600)                                     # M2
    pm = rl.pseudo_andrade_maxwell(a, w0)
    assert abs(pm.M_double_prime(np.array([w0]))[0] / a.M_double_prime(np.array([w0]))[0] - 1) < 1e-10
    assert pm.eta > pm.k / w0                                            # cold branch
    w10 = np.array([10 * w0, 0.1 * w0])
    assert np.all(np.abs(pm.M_double_prime(w10) / a.M_double_prime(w10) - 1) > 0.3)
    # always solvable: any GSM has M'' = sum Delta_n w tau_n/(1 + w^2 tau_n^2) <= sum Delta_n/2 <= C_u/2
    assert a.M_double_prime(W_BROAD).max() <= a.C_u / 2
    hot = rl.pseudo_andrade_maxwell(a, w0, branch="low")
    assert hot.eta < hot.k / w0 and abs(hot.eta * pm.eta - (a.C_u / w0) ** 2) < 1e-9 * pm.eta * hot.eta


# ------------------------------------------------------------------ Sundberg-Cooper
def test_sundberg_cooper_closed_form_and_composition():
    beta = 1.0 / (G_SIL * (ETA_SIL / G_SIL) ** 0.3)
    sc = rl.SundbergCooperModel(G_SIL, ETA_SIL, G_SIL, 7e16, 0.3, beta)
    assert rel(sc.compliance(W_BROAD), sc.compliance_analytical(W_BROAD)) < 1e-8
    t = np.logspace(-3, 11, 29)
    assert rel(sc.creep_function(t), sc.creep_analytical(t)) < 1e-8
    a = rl.AndradeCreepModel(G_SIL, beta, 0.3, eta=ETA_SIL)
    kv = 1.0 / (G_SIL + 1j * W_BROAD * 7e16)
    assert np.max(np.abs(sc.compliance(W_BROAD) - a.compliance(W_BROAD) - kv) / np.abs(sc.compliance(W_BROAD))) < 1e-8
    assert sum_rule_rel(sc) < 1e-8 and np.all(sc.Qinv(W_BROAD) > 0)
    # beta -> 0 limit: Burgers
    tiny = rl.SundbergCooperModel(G_SIL, ETA_SIL, G_SIL, 7e16, 0.3, beta * 1e-9)
    bu = BurgersModel(G_SIL, G_SIL, ETA_SIL, 7e16)
    w = np.logspace(-12, -3, 19)
    assert rel(tiny.compliance(w), bu.compliance_analytical(w)) < 1e-6


# ------------------------------------------------------------------ Cole
def _cole_quad(Xfun, w, tau_d, dD, G):
    x0 = np.log(w * tau_d)
    re = quad(lambda u: Xfun(u) / (1 + np.exp(2 * (u + x0))), -80, 80, limit=800, points=[-x0],
              epsabs=0, epsrel=1e-13)[0]
    im = quad(lambda u: Xfun(u) * np.exp(u + x0) / (1 + np.exp(2 * (u + x0))), -80, 80, limit=800, points=[-x0],
              epsabs=0, epsrel=1e-13)[0]
    return 1 / G + dD * (re - 1j * im)


@pytest.mark.parametrize("mode,dens", [("exact", rl.cole_X), ("fk", rl.fuoss_kirkwood_density)])
def test_cole_chains_equal_independent_quadrature(mode, dens):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = rl.ColeModel(mode=mode)
    for x in (1e-3, 0.3, 1.0, 10.0, 1e3):
        w = x / c.tau_d
        J = c.compliance(np.array([w]))[0] - 1 / (1j * w * c.eta)
        assert abs(J / _cole_quad(lambda u: dens(u, c.alpha_g), w, c.tau_d, c.dD, c.G) - 1) < 1e-8
    assert sum_rule_rel(c) < 1e-8 and np.all(c.Qinv(np.logspace(-12, 2, 57)) > 0)


def test_cole_published_peak_loss_overstated_23_percent():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex, fk = rl.ColeModel(mode="exact"), rl.ColeModel(mode="fk")
    pub, gsm = ex.loss_peak()
    assert abs(pub - 0.265) < 1e-12 and abs(gsm - 0.2160) < 5e-4
    assert 0.22 < pub / gsm - 1 < 0.24                                    # ~23%
    # FK reading: the printed J2 is exact ...
    w = np.logspace(-4, 4, 17) / ex.tau_d          # beyond ~1e4 the e^{-alpha_g|u|} tail truncation shows (>1e-8)
    J2_fk = -np.imag(fk.compliance(w) - 1 / (1j * w * fk.eta))
    J2_pub = -np.imag(fk.compliance_published(w) - 1 / (1j * w * fk.eta))
    assert rel(J2_fk, J2_pub) < 1e-8
    # ... while the printed J1 is the narrow-kernel integral of X: within 0.016 dD of the exact-X J1
    d1 = np.abs(ex.compliance(w).real - ex.compliance_published(w).real) / ex.dD
    assert d1.max() < 0.016


def test_cole_published_pair_violates_kk_gsm_does_not():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = rl.ColeModel(mode="exact")
    w = np.logspace(-3, 3, 7) / c.tau_d
    kk_pub = rl.kk_storage_from_loss(lambda x: -np.imag(rl.cole_published_Jstar(x, c.G, np.inf)), w, 1 / c.G)
    viol = np.max(np.abs(kk_pub - rl.cole_published_Jstar(w, c.G, np.inf).real)) / c.dD
    assert viol > 0.02
    anel = lambda x: c.compliance(x) - 1 / (1j * x * c.eta)             # noqa: E731
    kk_gsm = rl.kk_storage_from_loss(lambda x: -np.imag(anel(x)), w, 1 / c.G)
    assert rel(kk_gsm, anel(w).real) < 1e-8


def test_cole_calibrated_is_admissible_closest_fit():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = rl.ColeModel(mode="calibrated")
    assert np.all(c.dJ_ret > 0) and np.all(c.Qinv(np.logspace(-12, 2, 57)) > 0)
    assert c.calib_misfit < 0.10
    pub, gsm = c.loss_peak()
    assert gsm < pub                                                     # cannot reach the non-KK printed peak


# ------------------------------------------------------------------ Yamauchi-Takei 2016/2024
def test_yt24_defaults_reproduce_yt16_and_melt_terms():
    w = 2 * np.pi * np.logspace(-3, 1, 5)
    old = vb.premelt_Jstar(w, 60e9, 1e9, 0.97)
    assert np.array_equal(old, vb.premelt_Jstar(w, 60e9, 1e9, 0.97, beta_B=0.0, Delta_poro=0.0))
    phi, Tn = 0.01, 1.02
    J = vb.premelt_Jstar(w, 60e9, 1e9, Tn, phi=phi, beta_B=6.94, Delta_poro=0.04, Beta_p=1.38)
    p = 1 / (w * 1e9); Ju = 1 / 60e9
    AB, Ap, sp = 0.664 + 6.94 * phi, 0.03 + 1.38 * phi, 7.0
    from scipy.special import erf
    ln = np.log(6e-5 / p)
    J1 = Ju * (1 + 0.04 + AB * p ** 0.38 / 0.38 + np.sqrt(2 * np.pi) / 2 * Ap * sp * (1 - erf(ln / (np.sqrt(2) * sp))))
    J2 = Ju * np.pi / 2 * (AB * p ** 0.38 + Ap * np.exp(-ln ** 2 / (2 * sp ** 2))) + Ju * p
    assert rel(J.real, J1) < 1e-13 and rel(-J.imag, J2) < 1e-13


def test_yt24_exact_gsm_equals_quadrature_and_is_admissible():
    phi, Tn, Gu, tm = 0.01, 1.02, 60e9, 1e9
    m = vb.premelt_yt24_gsm(Gu, tm, Tn, phi, mode="exact")
    X = lambda t: vb.premelt_X(t, Tn, phi, beta_B=6.94, Beta_p=1.38)   # noqa: E731
    for f in (1e-3, 1.0):
        w = 2 * np.pi * f
        pts = [np.log(6e-5), np.log(1 / (w * tm))]
        re = quad(lambda x: X(np.exp(x)) / (1 + (w * tm * np.exp(x)) ** 2), np.log(1e-24), np.log(1e3), limit=500, points=pts)[0]
        im = quad(lambda x: X(np.exp(x)) * w * tm * np.exp(x) / (1 + (w * tm * np.exp(x)) ** 2), np.log(1e-24), np.log(1e3),
                  limit=500, points=pts)[0]
        J = (1 + 4.0 * phi + re - 1j * im) / Gu + 1 / (1j * w * tm * Gu)
        assert abs(m.compliance(np.array([w]))[0] / J - 1) < 1e-6
    cal = vb.premelt_yt24_gsm(Gu, tm, Tn, phi)
    assert np.all(cal.dJ_ret > 0) and cal.calib_misfit < 0.12
    # melt raises Q^-1 at fixed tau_M
    w = 2 * np.pi * np.array([0.01, 1.0])
    assert np.all(m.Qinv(w) > vb.premelt_gsm(Gu, tm, Tn, phi=phi, mode="exact").Qinv(w))


def test_premelt_viscosity_factor():
    A = vb.premelt_viscosity_factor(np.array([0.90, 0.94, 0.999999, 1.0, 1.0]), np.array([0, 0, 0, 0, 0.01]))
    assert A[0] == 1.0 and abs(A[1] - 1) < 1e-12
    assert abs(A[2] - 0.2) < 1e-5 and abs(A[3] - 0.2) < 1e-15                 # continuous at T' = 1 (B = 1)
    assert abs(A[4] / A[3] - np.exp(-0.3)) < 1e-12                            # exp(-lambda phi), lambda = 30
    eta = vb.premelt_viscosity(1473.0, 1473.0 / 0.9, 1.5e9, 4e-3)
    assert abs(eta[0] / 6.22e21 - 1) < 1e-12                                  # reference state


# ------------------------------------------------------------------ bulk + isotropic
def test_bulk_maxwell_eq19_and_fluid_limit():
    bm = rl.bulk_maxwell(100e9, 1e18)
    w = np.logspace(-12, -4, 17)
    assert rel(bm.complex_modulus(w), bm.modulus_analytical(w)) < 1e-12
    assert bm.C_relax == 0.0 and bm.M_prime(np.array([1e-14]))[0] / 100e9 < 1e-6
    bs = rl.bulk_sls(130e9, 100e9, 1e3)
    assert abs(bs.C_relax / 100e9 - 1) < 1e-12 and abs(bs.tau_n[0] / 1e3 - 1) < 1e-12
    assert rel(bs.complex_modulus(w * 1e8), 130e9 - 30e9 / (1 + 1j * w * 1e8 * 1e3)) < 1e-12


def test_isotropic_eq20_equals_time_averaged_dissipation_potential():
    iso = rl.IsotropicGSM(rl.AndradeCreepModel.from_tobie(G_SIL, ETA_SIL, 0.3, tau_min=1e-4, tau_max=1e14),
                          rl.bulk_sls(130e9, 100e9, 1e3))
    eps = np.array([[1, 0.3j, 0], [0.3j, -0.2, 0.1], [0, 0.1, 0.5 + 0.2j]]) * 1e-6
    for w in (1e-5, 1e-3, 1.0):
        h20, hpot = iso.dissipation_rate(w, eps), iso.dissipation_from_potentials(w, eps)
        assert h20 > 0 and abs(h20 / hpot - 1) < 1e-9
    q = iso.Qinv(np.logspace(-6, 0, 7))
    assert all(np.all(v > 0) for v in q.values())
    # Q_P^-1 is the modulus-weighted mix of the channel losses
    w = np.array([1e-3]); Gm, Km = iso.G(w), iso.K(w)
    P = Km + 4 / 3 * Gm
    assert abs(iso.Qinv(w)["P"][0] / ((Km.imag + 4 / 3 * Gm.imag)[0] / P.real[0]) - 1) < 1e-12


# ------------------------------------------------------------------ power-law tangent
def test_powerlaw_dissipation_hessian_is_tangent_viscosity():
    A, n, s0 = 2e-17, 3.5, 1e6
    m = rl.powerlaw_tangent_maxwell(3.3e9, A, n, s0)
    e0 = A * s0 ** n
    D, dD, d2D = rl.powerlaw_dissipation_potential(np.array([e0 * 0.999, e0, e0 * 1.001]), A, n)
    assert abs(dD[1] / s0 - 1) < 1e-12
    assert abs(d2D[1] / m.eta - 1) < 1e-12 and abs(m.eta_sec / m.eta - n) < 1e-12
    assert abs((dD[2] - dD[0]) / (0.002 * e0) / m.eta - 1) < 1e-5
    c = rl.composite_tangent_maxwell(3.3e9, 1e15, A, n, s0)
    assert abs(1 / c.eta - (1e-15 + n * A * s0 ** (n - 1))) < 1e-12 / c.eta


def test_powerlaw_small_amplitude_response_is_tangent_maxwell():
    """Integrate the NONLINEAR Maxwell body sdot = G(edot - A s^n) under edot = edot0 + d w cos(w t) about the
    bias s0 and compare the steady harmonic stress to the tangent Maxwell modulus."""
    Gm, A, n, s0 = 1.0, 1.0, 3.0, 1.0
    tm = rl.powerlaw_tangent_maxwell(Gm, A, n, s0)
    w, d = 3.0, 1e-6
    rhs = lambda t, s: [Gm * d * w * np.cos(w * t) - Gm * A * ((s0 + s[0]) ** n - s0 ** n)]   # noqa: E731
    T = 2 * np.pi / w
    t = np.linspace(40 * T, 50 * T, 2001)
    sol = solve_ivp(rhs, (0, t[-1]), [0.0], t_eval=t, rtol=1e-12, atol=1e-18, method="DOP853")
    X = np.column_stack([np.sin(w * t), np.cos(w * t)])
    cs, cc = np.linalg.lstsq(X, sol.y[0], rcond=None)[0]
    M_num = (cs + 1j * cc) / d                     # strain d sin(w t) -> stress d [M' sin(w t) + M'' cos(w t)]
    assert abs(M_num / tm.complex_modulus(np.array([w]))[0] - 1) < 1e-4


# ------------------------------------------------------------------ Tobie et al. (2025) Fig. 3 (silicates) as GSMs

def test_tobie_zoo_silicates_at_earth_tidal_periods():
    """docs/models/tobie_family.md: the numbers quoted for T25 Fig. 3 (silicates; G = 70 GPa, eta = 1e20 Pa s,
    beta = 1/(G tau_M^alpha), G_B = G_SC = 70 GPa, eta_B = eta_SC = 7e16 Pa s) at the Earth tidal periods of the
    T25 caption (12.42 h, 13.66 d, 27.5 d). Im G of the Maxwell body at 12.42 h lies ~700x below 70 GPa/Q (Q = 295);
    Maxwell-Andrade (alpha = 0.3) lies within a factor 2-4 above it at all three periods; the Burgers body has two
    normal modes of equal strength (35 GPa each, sum = G) and its Im G peaks near a 36-day period."""
    a3 = rl.AndradeCreepModel.from_tobie(G_SIL, ETA_SIL, 0.3)
    mx = MaxwellModel(G_SIL, ETA_SIL)
    bu = BurgersModel(G_SIL, G_SIL, ETA_SIL, 7e16)
    P = np.array([12.42 / 24, 13.66, 27.5]) * 86400.0
    w = 2 * np.pi / P
    obs = 70e9 / np.array([295.0, 115.0, 85.0])
    r_mx = obs[0] / mx.M_double_prime(w[:1])[0]
    assert 600 < r_mx < 800
    r_a = a3.M_double_prime(w) / obs
    assert np.all((r_a > 2.0) & (r_a < 4.0))
    tau, D = bu.relaxation_spectrum_analytical()
    assert abs(D.sum() / G_SIL - 1) < 1e-12 and abs(D[0] / D[1] - 1) < 1e-3
    Pp = np.logspace(5.5, 7.5, 4001)
    imG = bu.M_double_prime(2 * np.pi / Pp)
    assert 35.0 < Pp[np.argmax(imG)] / 86400.0 < 38.0


# ------------------------------------------------------------------ dislocation back stress: exact tangent vs Hein's SLS

@pytest.mark.parametrize("bias", [5e6, 20e6, 50e6])
def test_dislocation_tangent_kelvin_element_is_hein_sls(bias):
    """docs/models/dislocation_backstress.md: the exact tangent of the large-grain Breithaupt/Hein model is a
    Burgers element whose Kelvin part equals Hein et al.'s (2025, eqs. 16-17) linearised back-stress SLS evaluated at
    the model's own steady Taylor stress, dJ = 1/E_R and tau = eta_1/E_R, up to O(rho) with rho = eta_1/eta_sec
    (leading terms dJ E_R = 1 - 8 rho, tau E_R/eta_1 = 1 - 3 rho); its Maxwell dashpot is the linearised steady creep,
    eta_tan = eta_sec/5 (the pipe-diffusion recovery exponent)."""
    from gsmq.dislocation import DislocationCreep
    m = DislocationCreep(T=1473.0, d=1e-3, large_grain=True)
    p = m.tangent_gsm(bias).tangent_parts
    lam = p["lam"]
    dJ, tau = -p["b"] * p["c"] / lam ** 2, 1.0 / lam
    eta = lam / (p["a"] * lam + p["b"] * p["c"])
    sr = p["sig_rho_ss"]
    eta_sec = bias / m.eps_dot(bias, sr)
    eta1 = m.sig_ref / (m.Aprime * sr ** 2)                 # Hein eq. 16
    E_R = m.M * (sr + m.sig_d) / sr                          # Hein eq. 17 (sig_d = 0 in the large-grain limit)
    rho = eta1 / eta_sec
    assert abs(dJ * E_R - (1 - 8 * rho)) < 2 * rho ** 1.5 + 3e-4   # 3e-4: finite-difference floor of tangent_gsm
    assert abs(tau * E_R / eta1 - (1 - 3 * rho)) < 2 * rho ** 1.5 + 3e-4   # 3e-4: finite-difference floor of tangent_gsm
    assert abs(eta_sec / eta / 5.0 - 1) < 1e-2


def test_extended_burgers_sum_rule_and_passivity():
    """ExtendedBurgersModel (two Andrade-type bands): strengths sum to C_u - C_relax, Q^-1 >= 0."""
    import numpy as np
    from gsmq.models import ExtendedBurgersModel
    m = ExtendedBurgersModel(C_u=70e9, C_relax=40e9, alpha_AB=0.3, alpha_HTB=0.3,
                             tau_min_AB=1e-2, tau_max_AB=1e6, tau_min_HTB=1e6, tau_max_HTB=1e10)
    assert abs(m.Delta_n.sum() - 30e9) / 30e9 < 1e-8
    w = np.logspace(-12, 4, 200)
    assert np.all(m.Qinv(w) >= 0)


def test_grainsize_shift_power_law_and_curvature():
    """tau(d)/tau(d_ref) = (d/d_ref)^m, times 10^(-alpha_quad (log10 d/d_ref)^2) when alpha_quad > 0."""
    from gsmq.scaling import grainsize_shift
    assert grainsize_shift(3.1e-3) == 1.0
    assert abs(grainsize_shift(31e-3, m=1.19) - 10 ** 1.19) < 1e-9
    assert abs(grainsize_shift(31e-3, m=1.19, alpha_quad=0.1) - 10 ** (1.19 - 0.1)) < 1e-9
