"""gsmq.inversion (Paper-1 spectrum and (T, d) grid inversion, moved out of repro/paper1 on 2026-09-26),
thermometry.invert_temperature (now built on inversion.grid_posterior) and
rheology_library.powerlaw_integrated_modulus (moved out of the Paper-1 SI scripts)."""
import numpy as np
import pytest

import gsmq
from gsmq import inversion as inv, thermometry as th, rheology_library as rl


def _sls():
    return gsmq.GSMModel.from_spectrum([10.0], [0.3], C_u=1.0)


# ------------------------------------------------------------------ read-outs
def test_normalised_readouts_sls_closed_form():
    m = _sls()
    f = np.array([1e-4, 1 / (2 * np.pi * 10.0), 10.0]); t = np.array([0.0, 10.0, 1e5])
    q, G, J = inv.normalised_readouts(m, f, t)
    wt = 2 * np.pi * f * 10.0
    M = 1.0 - 0.3 / (1 + 1j * wt)
    assert np.allclose(q, M.imag / M.real, rtol=1e-12)
    assert np.allclose(G, 0.7 + 0.3 * np.exp(-t / 10.0), rtol=1e-12)
    # creep: J(0) C_u = 1, J(inf) C_u = C_u/C_r; retardation time tau C_u/C_r
    Jex = 1 + (1 / 0.7 - 1) * (1 - np.exp(-t / (10.0 / 0.7)))
    assert np.allclose(J, Jex, rtol=1e-10)
    assert inv.sumrule_error(m) < 1e-12
    # scale invariance: read-outs do not depend on C_u
    m2 = gsmq.GSMModel.from_spectrum([10.0], [0.3e9], C_u=1e9)
    for a, b in zip(inv.normalised_readouts(m2, f, t), (q, G, J)):
        assert np.allclose(a, b, rtol=1e-10)


def test_sumrule_error_fluid_is_zero():
    assert inv.sumrule_error(gsmq.MaxwellModel(1.0, 1.0)) == 0.0


def test_fit_admissible_pruned_fits_and_prunes():
    truth = gsmq.GSMModel.from_spectrum([1.0, 30.0], [0.1, 0.2], C_u=1.0)
    f = np.logspace(-3, 0, 12); w = 2 * np.pi * f
    q = truth.Qinv(w)
    m, keep = inv.fit_admissible_pruned(w, q, tau_min=1e-2, tau_max=1e4, n_modes=25, smooth=1e-3, seed=0)
    assert keep.shape == (25,) and keep.sum() == m.tau_n.size
    assert np.all(m.Delta_n > 1e-10 * m.Delta_n.sum())
    assert np.max(np.abs(np.log(m.Qinv(w) / q))) < 0.05
    m_all, keep_all = inv.fit_admissible_pruned(w, q, tau_min=1e-2, tau_max=1e4, n_modes=25, smooth=1e-3, seed=0,
                                                prune=0.0)
    assert keep_all.sum() >= keep.sum()


def test_lognormal_data_and_loglik():
    q = np.array([0.01, 0.02]); xi = np.array([1.0, -2.0])
    d = inv.lognormal_data(q, 0.1, xi)
    assert np.allclose(np.log(d / q), 0.1 * xi)
    Q = np.stack([q, d])[:, None, :]                   # (d=2, T=1, f=2)
    ll = inv.lnQ_loglik(Q, d, 0.1)
    assert ll[1, 0] == 0.0 and ll[0, 0] == pytest.approx(-0.5 * np.sum(xi ** 2))


# ------------------------------------------------------------------ grid posterior on an analytic ridge
TG = np.arange(1300.0, 1800.01, 1.0)
DG = np.logspace(-4, -1, 121)
SLOPE, T0, D0, SIG = 60.0, 1550.0, 3e-3, 8.0


def _ridge_ll():
    Tr = T0 + SLOPE * np.log(DG / D0)
    return -0.5 * ((TG[None, :] - Tr[:, None]) / SIG) ** 2


def test_grid_posterior_normalisations_agree():
    ll = _ridge_ll()
    prior = (1e-3, 1e-2)
    gj = inv.grid_posterior(ll, TG, DG, prior, "joint")
    gm = inv.grid_posterior(ll, TG, DG, prior, "marginal")
    assert gj["p"].sum() == pytest.approx(1.0) and gm["p"].max() == pytest.approx(1.0)
    for k in ("T_mean", "T_sd", "lnd_mean", "lnd_sd"):
        assert gj[k] == pytest.approx(gm[k], rel=1e-12)
    assert np.allclose(gj["pT"], gm["pT"], rtol=1e-12) and gj["cdf"][-1] == pytest.approx(1.0)
    # prior mask: nothing outside the d prior
    out = ~inv.prior_mask(DG, prior)
    assert np.all(gj["p"][out] == 0.0)
    # T mean at the ridge centre of the log-uniform prior; sd = sqrt(prior-limited^2 + sigma^2)
    lc = np.log(np.sqrt(prior[0] * prior[1]) / D0)
    assert gj["T_mean"] == pytest.approx(T0 + SLOPE * lc, abs=1.0)
    assert gj["T_sd"] == pytest.approx(np.hypot(inv.prior_limited_sd(SLOPE, prior), SIG), rel=0.03)
    assert gj["lnd_sd"] == pytest.approx(np.log(10) / np.sqrt(12), rel=0.05)
    with pytest.raises(ValueError):
        inv.grid_posterior(ll, TG, DG, prior, "other")


def test_grid_posterior_without_prior_and_invert_temperature_agree():
    """thermometry.invert_temperature is grid_posterior(normalize='marginal', no prior) on its own log-likelihood."""
    mat = lambda T, P, d: gsmq.MaxwellModel(60e9, 1e18 * np.exp(3e4 / T) * (d / 1e-3) ** 2 * 1e-10)  # noqa: E731
    Tg = np.arange(1300.0, 1601.0, 50.0); dg = np.logspace(-3, -2, 4)
    r = th.invert_temperature(0.01, 3e9, Qinv_obs=0.01, sig_lnQ=0.2, T_grid=Tg, d_grid=dg, material=mat)
    g = inv.grid_posterior(r["loglik"], Tg, dg, None, "marginal")
    assert np.array_equal(r["pT"], g["pT"]) and r["T_mean"] == g["T_mean"] and r["T_sd"] == g["T_sd"]


def test_credible_interval_ridge_and_prior_limited():
    cdf = np.linspace(0, 1, 101); T = np.linspace(1000, 2000, 101)
    lo, hi = inv.credible_interval(cdf, T, 0.9)
    assert lo == pytest.approx(1050.0) and hi == pytest.approx(1950.0)
    ridge, slope = inv.ridge_line(_ridge_ll(), TG, DG)
    assert slope == pytest.approx(SLOPE, rel=0.01)
    sel = inv.prior_mask(DG, (1e-3, 1e-2))
    assert inv.ridge_line(_ridge_ll(), TG, DG, sel)[1] == pytest.approx(SLOPE, rel=0.01)
    assert inv.prior_limited_sd(-SLOPE, (1e-3, 1e-2)) == pytest.approx(SLOPE * np.log(10) / np.sqrt(12))


def test_refine_log_interp_exact_for_power_law_in_d():
    dg = np.logspace(-3, -1, 9)
    Q = (dg[:, None, None] / 1e-3) ** -0.3 * np.array([1.0, 2.0])[None, :, None] * np.ones((1, 1, 3))
    df, Qf = inv.refine_log_interp(dg, Q, 50)
    assert df[0] == pytest.approx(dg[0]) and df[-1] == pytest.approx(dg[-1]) and Qf.shape == (50, 2, 3)
    assert np.allclose(Qf, (df[:, None, None] / 1e-3) ** -0.3 * np.array([1.0, 2.0])[None, :, None], rtol=1e-12)


def test_state_stats_on_a_pure_ridge():
    """ln Q^-1 = (T - T_r(d))/100 at every frequency: T and ln d trade off exactly along the ridge. The recovered
    ridge slope is exact, the truth is covered, and the across-ridge width scales with the noise."""
    Tg = np.arange(1300.0, 1800.01, 2.0); dg = np.logspace(-4, -1, 61)
    fb = np.array([0.0, 0.3, -0.2, 0.1])
    Tr = 1550.0 + 60.0 * np.log(dg / 3e-3)
    Q = np.exp((Tg[None, :, None] - Tr[:, None, None]) / 100.0 + fb[None, None, :]) * 0.01
    q_true = np.exp((1550.0 - 1550.0) / 100.0 + fb) * 0.01
    xi = np.random.default_rng(2).standard_normal((6, fb.size))
    st, ridge, slope, pl = inv.state_stats(Tg, dg, Q, q_true, [0.01, 0.1], xi, d_prior=(1e-3, 1e-2), cred=0.9,
                                           T_true=1550.0)
    assert slope == pytest.approx(60.0, rel=0.02)
    assert pl == pytest.approx(60.0 * np.log(10) / np.sqrt(12), rel=0.02)
    assert st[0.01]["coverage"] == 1.0
    assert st[0.1]["across_ridge_sd_median"] > 5 * st[0.01]["across_ridge_sd_median"]
    assert st[0.01]["T_sd_median"] == pytest.approx(pl, rel=0.1)


# ------------------------------------------------------------------ power-law integrated modulus
def test_powerlaw_integrated_modulus_matches_tangent_maxwell():
    G, A, n, s0 = 3.5e9, 2.4e-24, 3.0, 1e5
    tan = rl.powerlaw_tangent_maxwell(G, A, n, s0)
    taut = tan.eta_tan / G
    for x in (0.3, 3.0):
        M = rl.powerlaw_integrated_modulus(x / taut, G, A, n, s0, taut)
        Mt = tan.complex_modulus(np.array([x / taut]))[0]
        assert abs(M / Mt - 1) < 1e-4


def test_hpd_levels_enclose_the_stated_mass_of_a_gaussian():
    """HPD contour levels of a 2-D Gaussian: the regions {p >= level} enclose 68/95 % of the mass, and the levels
    equal the analytic chi^2(2 dof) values p/pmax = exp(-q/2), q = -2 ln(1 - c) (NOT exp(-1.15), exp(-3))."""
    x = np.linspace(-6, 6, 601)
    X, Y = np.meshgrid(x, x)
    p = np.exp(-0.5 * (X ** 2 + Y ** 2))
    lv = inv.hpd_levels(p, (0.68, 0.95))
    for c, l in zip((0.68, 0.95), lv):
        assert abs(p[p >= l].sum() / p.sum() - c) < 2e-3
        assert abs(l - (1 - c)) < 3e-3            # exp(-q/2) = 1 - c for 2 dof
    # non-uniform cell measure: a density on a grid with cells of unequal size
    w = np.where(X > 0, 2.0, 1.0)
    l68 = inv.hpd_levels(p, (0.68,), weights=w)[0]
    assert abs((p * w)[p >= l68].sum() / (p * w).sum() - 0.68) < 2e-3
    levels, probs = inv.hpd_contour_levels(p)
    assert levels[0] < levels[1] and probs == [0.95, 0.68]
