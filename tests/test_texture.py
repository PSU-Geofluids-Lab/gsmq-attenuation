"""Melt texture (contiguity, pocket compliance, aspect ratio) and its entry into the GSM (Paper 2)."""
import numpy as np
import pytest
from gsmq import texture as tx


def test_whm12_contiguity_published_behaviour():
    """Wimert & Hier-Majumder (2012) fit: psi(0) = 1, monotone on the fitted range 0.05-0.25, disaggregation
    close to their 0.26 (0.24 with the rounded published coefficients), ~0.45 at 5% melt."""
    assert tx.contiguity(0.0) == 1.0
    f = np.linspace(0.05, 0.23, 50); psi = tx.contiguity(f)
    assert np.all(np.diff(psi) < 0)
    assert 0.22 < tx._whm12_disaggregation() < 0.27
    assert abs(float(tx.contiguity(0.05)) - 0.448) < 5e-3
    assert tx.contiguity(0.3) == 0.0


@pytest.mark.parametrize("law", ["equilibrium", "sqrt", "power"])
def test_limits_ordering_and_dry_limit(law):
    L0 = tx.melt_limits(0.0, 130e9, 80e9, 15e9, law=law)
    assert L0["K_R"] == 130e9 and L0["G_U"] == 80e9
    for ff in (0.0, 0.2):
        L = tx.melt_limits(0.02, 130e9, 80e9, 15e9, film_fraction=ff, law=law)
        assert L["K_U"] >= L["K_R"] * (1 - 1e-12) and L["G_U"] >= L["G_R"]
        assert L["G_U"] < 80e9 and L["K_U"] < 130e9


def test_identical_pockets_give_shear_only_squirt():
    """Identical pockets (sigma = 0, one shape): isolated-pocket bulk modulus = Gassmann, so no bulk squirt."""
    for f, a in ((0.0, 0.1), (1.0, 0.1)):
        L = tx.melt_limits(0.02, 130e9, 80e9, 15e9, aspect_median=a, sigma_ln_aspect=0.0, film_fraction=f, aspect_film=a)
        assert abs(L["K_U"] / L["K_R"] - 1) < 1e-12 and L["G_U"] > L["G_R"]
    gK, gG, _ = tx.melt_squirt_gsm(0.02, 130e9, 80e9, 15e9, 100.0, 1e-3, 0.0)
    w = 2 * np.pi * np.logspace(-6, 8, 300)
    assert np.max(gK.Qinv(w)) < 1e-12 and np.max(gG.Qinv(w)) > 1e-4


def test_shape_spread_gives_bulk_squirt_and_KU_ge_KR():
    """Superadditivity of x y/(x + y): K_U >= K_R for any pocket mix; a spread of shape makes it strict."""
    for sg in (0.3, 1.0):
        for f in (0.0, 0.3, 1.0):
            L = tx.melt_limits(0.02, 130e9, 80e9, 15e9, aspect_median=0.1, sigma_ln_aspect=sg, film_fraction=f)
            assert L["K_U"] > L["K_R"] and abs(L["d_bulk"].sum() - (1 / L["K_R"] - 1 / L["K_U"])) < 1e-9 / L["K_R"]


def test_limits_continuous_in_film_fraction():
    """Review C1: the limits must not jump at f -> 0 or f -> 1."""
    def dK(f):
        L = tx.melt_limits(0.02, 130e9, 80e9, 15e9, aspect_median=0.1, sigma_ln_aspect=0.0, film_fraction=f)
        return L["K_U"] - L["K_R"], L["G_U"] - L["G_R"]
    for a, b in ((0.0, 1e-7), (1.0, 1 - 1e-7)):
        (k0, g0), (k1, g1) = dK(a), dK(b)
        assert abs(k1 - k0) < 1e6 and abs(g1 - g0) < 1e6          # < 1 MPa


def test_films_bring_bulk_squirt_and_aspect_sets_band():
    w = 2 * np.pi * np.logspace(-5, 8, 400)
    gK, gG, _ = tx.melt_squirt_gsm(0.02, 130e9, 80e9, 15e9, 100.0, 0.1, 1.0, film_fraction=0.3)
    assert np.max(gK.Qinv(w)) > 1e-4 and np.all(gK.Delta_n >= 0) and np.all(gG.Delta_n >= 0)
    fpk = lambda g: w[np.argmax(g.Qinv(w))] / (2 * np.pi)  # noqa: E731
    _, g_tub, _ = tx.melt_squirt_gsm(0.02, 130e9, 80e9, 15e9, 100.0, 0.1, 1.0)
    _, g_film, _ = tx.melt_squirt_gsm(0.02, 130e9, 80e9, 15e9, 100.0, 1e-3, 1.0)
    assert fpk(g_tub) > 1e3 and 1e-3 < fpk(g_film) < 10.0      # tubules out of band, films in band


@pytest.mark.parametrize("law", ["equilibrium", "sqrt", "power"])
def test_calibrated_closure_matches_takei_small_melt_softening(law):
    """The default skeleton closure reproduces Delta G/G = 4 phi at 1% melt for any contiguity law (consistency
    with Paper 1's c_mu = 4); an uncalibrated n = 1.5 on the equilibrium law overstates the softening several-fold."""
    G1 = float(tx.skeleton_moduli(130e9, 80e9, 0.01, law=law)[1]) / 80e9
    assert abs(G1 - 0.96) < 1e-9
    G2 = float(tx.skeleton_moduli(130e9, 80e9, 0.02, law=law)[1]) / 80e9
    assert abs(G2 - (1 - 4 * 0.02)) < 0.03
    if law == "equilibrium":
        bad = float(tx.skeleton_moduli(130e9, 80e9, 0.02, law=law, n_G=1.5)[1]) / 80e9
        assert (1 - bad) > 4 * (1 - G2)
