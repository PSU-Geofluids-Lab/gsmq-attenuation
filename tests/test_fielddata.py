"""gsmq.fielddata and the Paper-2 physics helpers moved out of repro/paper2 (2026-09-26 refactor):
observation.bulk_shear_ratio / qs_over_qp_from_ratio / shear_weight_from_vpvs, texture.melt_squirt_Qinv,
poro.johnson_patchy_saturation / johnson_params_from_layering, cracks.crack_density_from_porosity / crack_porosity,
bulk_mechanisms.phase_change_bulk(fraction=...)."""
import math
import pathlib

import numpy as np
import pytest

from gsmq import fielddata as fd, observation as ob, texture, poro, cracks
from gsmq.bulk_mechanisms import phase_change_bulk

ROOT = pathlib.Path(__file__).resolve().parents[1]
NZ = ROOT / "data" / "external" / "nz_wide_2p3"
BUTLER_CSV = ROOT / "data" / "butler2025_fig4_digitized.csv"


# ------------------------------------------------------------------ partition, ratio form
def test_ratio_form_round_trip_and_fixed_points():
    q = np.array([0.4, 0.9, 1.0, 1.7, 3.0])
    for v in (1.6, 1.75, 2.1):
        r = ob.bulk_shear_ratio(q, v)
        assert np.allclose(ob.qs_over_qp_from_ratio(r, v), q, rtol=1e-14)
        assert ob.bulk_shear_ratio(1.0, v) == pytest.approx(1.0)             # Q_S = Q_P -> equal loss
        ls = ob.shear_weight_from_vpvs(v)
        assert ls == pytest.approx(4.0 / 3.0 / v ** 2)
        assert ob.bulk_shear_ratio(ls, v) == pytest.approx(0.0, abs=1e-15)  # threshold: no bulk loss


def test_ratio_form_matches_complex_moduli():
    """Low loss: (Q_S/Q_P - L_S)/L_K from the observables recovers Q_K^-1/Q_S^-1 of the input moduli."""
    for qk, qs in ((50.0, 200.0), (300.0, 100.0)):
        o = ob.observables(40e9 * (1 + 1j / qk), 25e9 * (1 + 1j / qs), rho=2700.0)
        r = ob.bulk_shear_ratio(o["Qinv_P"] / o["Qinv_S"], float(o["VpVs"]))
        assert abs(float(r) / (qs / qk) - 1) < 5e-3


# ------------------------------------------------------------------ geometry and permutation test
def test_flat_distance_and_column_key():
    assert fd.flat_distance_km(-38.0, 176.0, -39.0, 176.0) == pytest.approx(111.0)
    assert fd.flat_distance_km(0.0, 1.0, 0.0, 0.0) == pytest.approx(111.0)
    k = fd.column_key(np.array([-38.12341, -38.12339]), np.array([176.00001, 176.0]))
    assert k[0] == k[1]                                           # rounding to 1e-3 deg merges the two nodes


def _columns(shift, n_in=8, n_out=60, per_col=4, seed=0):
    rng = np.random.default_rng(seed)
    keys = np.repeat(np.arange(n_in + n_out), per_col).astype(float)
    inm = keys < n_in
    vals = rng.standard_normal(keys.size) + shift * inm
    return vals, keys, inm


def test_permutation_test_detects_a_shift_and_not_noise():
    v, k, m = _columns(2.0)
    r = fd.column_permutation_test(v, k, m, 2000, 1)
    assert r["col_in"].size == 8 and r["col_out"].size == 60 and r["null"].size == 2000
    assert r["p"] < 0.01 and r["median_in"] > r["null_p95"]
    v0, k0, m0 = _columns(0.0)
    r0 = fd.column_permutation_test(v0, k0, m0, 2000, 1)
    assert r0["p"] > 0.05
    assert r0["null_p5"] <= r0["null_p50"] <= r0["null_p95"]
    # column medians are medians over each column's nodes
    assert r0["col_in"][0] == pytest.approx(np.median(v0[k0 == 0]))
    # deterministic for a given seed
    assert fd.column_permutation_test(v0, k0, m0, 200, 7)["p"] == fd.column_permutation_test(v0, k0, m0, 200, 7)["p"]


@pytest.mark.skipif(not (NZ / "Qpnzw2p3xyzltln.tbl.txt").exists(), reason="NZ-wide data not present")
def test_load_nzwide_grids_and_spread_convention():
    P, S, V = fd.load_nzwide(NZ)
    assert P["Q"].size == S["Q"].size == V["VpVs"].size
    assert np.all(P["Q"] > 0) and np.all(S["Q"] > 0)
    # SF = 6 is the unconstrained default and the most common value; small SF is the resolved minority
    vals, counts = np.unique(P["SF"], return_counts=True)
    assert vals[np.argmax(counts)] == pytest.approx(6.0)
    assert 0 < np.mean(P["SF"] < 4) < 0.5
    assert 1.4 < np.median(V["VpVs"]) < 2.2


# ------------------------------------------------------------------ Butler (2025) data and the fit machinery
@pytest.mark.skipif(not BUTLER_CSV.exists(), reason="digitized CSV not present")
def test_load_butler_csv():
    d = fd.load_butler2025_fig4(BUTLER_CSV)
    assert set(d) == {("MaunaLoa", "Q_K"), ("MaunaLoa", "Q_mu"), ("Kilauea", "Q_K"), ("Kilauea", "Q_mu")}
    for f, Q in d.values():
        assert f.shape == Q.shape and np.all(np.diff(f) > 0)
    assert "Q_per_px" in fd.load_butler2025_meta(BUTLER_CSV)


def test_load_butler_csv_roundtrip(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text('# meta: {"a": 1}\nvolcano,quantity,f_Hz,Q\n# comment\nV,Q_K,1.0,10\nV,Q_K,2.0,20\nV,Q_mu,1.0,5\n')
    d = fd.load_butler2025_fig4(p)
    assert np.allclose(d[("V", "Q_K")][1], [10, 20]) and d[("V", "Q_mu")][0].tolist() == [1.0]
    assert fd.load_butler2025_meta(p) == {"a": 1}
    (tmp_path / "y.csv").write_text("volcano,quantity,f_Hz,Q\n")
    assert fd.load_butler2025_meta(tmp_path / "y.csv") == {}


def test_neg2lnL_gauss_value():
    r = np.array([0.1, -0.2]); d2 = np.array([0.01, 0.04]); s0 = 0.1
    v = s0 ** 2 + d2
    assert fd.neg2lnL_gauss(r, d2, s0) == pytest.approx(np.sum(r ** 2 / v + np.log(2 * np.pi * v)))


def _plaw(ff, p):
    return p[0] - p[1] * np.log(ff / 10.0)


def test_fit_lnQ_recovers_power_law_and_scatter():
    f = np.arange(3.0, 40.01, 0.1)
    rng = np.random.default_rng(3)
    y = np.log(0.03) - 0.8 * np.log(f / 10.0) + 0.1 * rng.standard_normal(f.size)
    r = fd.fit_lnQ(_plaw, [-3.0, 0.0], [-20, -10], [5, 10], f, y, np.full(f.size, 1e-6))
    assert abs(r["p"][1] - 0.8) < 0.03 and abs(r["s0"] - 0.1) < 0.015
    assert r["r"].shape == f.shape and not any(r["at_bound"])
    # a grid start gives the same optimum
    g = fd.fit_lnQ(_plaw, [0.0, 5.0], [-20, -10], [5, 10], f, y, np.full(f.size, 1e-6),
                   grid=[(a, b) for a in (-5.0, -3.0) for b in (0.0, 1.0)])
    assert g["p"] == pytest.approx(r["p"], abs=1e-4)


def test_fit_lnQ_uses_censored_points():
    """Points above a detection floor are censored: using them as bounds pulls the slope toward the truth
    compared with discarding them (which biases the fit only if they carry information; here they fix the
    low-frequency end)."""
    f = np.arange(2.0, 20.01, 0.25)
    rng = np.random.default_rng(5)
    y = np.log(0.2) - 1.0 * np.log(f / 10.0) + 0.05 * rng.standard_normal(f.size)
    yb = np.log(0.3)                                  # true ln Q^-1 above yb is only known to exceed it
    cens = y > yb
    C = (f[cens], yb, 1e-4)
    rc = fd.fit_lnQ(_plaw, [-2.0, 0.5], [-20, -10], [5, 10], f[~cens], y[~cens], np.full((~cens).sum(), 1e-4), cens=C)
    assert cens.sum() >= 3
    assert abs(rc["p"][1] - 1.0) < 0.15
    # the censored terms are part of the likelihood: every censored point is predicted above the bound
    assert np.all(_plaw(f[cens], rc["p"]) > yb - 0.1)


def test_acf_length():
    f = np.arange(0.0, 50.0, 0.25)
    rng = np.random.default_rng(0)
    assert fd.acf_length(f, rng.standard_normal(f.size)) <= 0.5          # white noise: one or two steps
    smooth = np.convolve(rng.standard_normal(f.size + 40), np.ones(41) / 41, mode="valid")
    assert fd.acf_length(f, smooth) > 2.0                                   # 10 Hz boxcar: several Hz


def test_information_criteria():
    ic = fd.information_criteria(100.0, 3, 50, 50)
    assert ic["AIC"] == pytest.approx(106.0) and ic["BIC"] == pytest.approx(100.0 + 3 * math.log(50))
    ic2 = fd.information_criteria(100.0, 3, 50, 10)
    assert ic2["m2lnL_eff"] == pytest.approx(20.0) and ic2["AIC"] == pytest.approx(26.0)


# ------------------------------------------------------------------ moved physics
MELT = dict(K_s=120e9, G_s=70e9, K_m=15e9, eta_m=10.0, aspect_median=0.2, sigma_ln_aspect=0.5, film_fraction=0.2)


@pytest.mark.parametrize("phi,af", [(0.05, 1e-3), (0.2, 1e-4)])
def test_melt_squirt_Qinv_matches_gsm(phi, af):
    f = np.array([3.0, 10.0, 25.0])
    kw = dict(MELT); K_s, G_s, K_m, eta = kw.pop("K_s"), kw.pop("G_s"), kw.pop("K_m"), kw.pop("eta_m")
    gK, gG, _ = texture.melt_squirt_gsm(phi, K_s, G_s, K_m, eta, kw["aspect_median"], kw["sigma_ln_aspect"],
                                        film_fraction=kw["film_fraction"], aspect_film=af, n_modes=30)
    qK, qS = texture.melt_squirt_Qinv(f, phi, K_s, G_s, K_m, eta, kw["aspect_median"], kw["sigma_ln_aspect"],
                                      film_fraction=kw["film_fraction"], aspect_film=af, n_modes=30)
    w = 2 * np.pi * f
    assert np.max(np.abs(qK / gK.Qinv(w) - 1)) < 1e-6 and np.max(np.abs(qS / gG.Qinv(w) - 1)) < 1e-6


def test_melt_squirt_Qinv_no_bulk_squirt_for_identical_pockets():
    qK, qS = texture.melt_squirt_Qinv([1.0, 10.0], 0.02, 120e9, 70e9, 15e9, 10.0, 0.1, sigma_ln_aspect=0.0,
                                      film_fraction=0.0)
    assert np.all(qK == 0.0) and np.all(qS > 0.0)
    assert texture.plane_strain_modulus(120e9, 70e9) == texture._plane_strain_modulus(120e9, 70e9)


def test_johnson_patchy_saturation_limits():
    a = dict(K_dry=10e9, G_dry=9e9, K_s=37e9, phi=0.2, S_w=0.6, K_w=2.25e9, K_g=0.1e9)
    Kgw = poro.gassmann_wood(a["K_dry"], a["K_s"], a["phi"], a["S_w"], a["K_w"], a["K_g"])
    Kgh = poro.gassmann_hill(a["K_dry"], a["K_s"], a["phi"], a["S_w"], a["K_w"], a["K_g"], a["G_dry"])
    K = poro.johnson_patchy_saturation(np.array([1e-12, 1e14]), *a.values(), tau=1.0, zeta=0.5)
    assert K[0].real == pytest.approx(Kgw, rel=1e-6) and K[1].real == pytest.approx(Kgh, rel=1e-3)
    assert np.all(K.imag >= 0)


def test_johnson_params_from_layering_reproduce_layered_loss():
    K_dry, G_dry, K_s, phi, kap = 12e9, 10e9, 37e9, 0.25, 1e-13
    for sw in (0.3, 0.7):
        Lw = poro.PoroLayer.from_moduli(K_dry, G_dry, K_s, 2.25e9, phi, kap, 1e-3)
        Lg = poro.PoroLayer.from_moduli(K_dry, G_dry, K_s, 0.05e9, phi, kap, 5e-5)
        Kgw = poro.gassmann_wood(K_dry, K_s, phi, sw, 2.25e9, 0.05e9)
        Kgh = poro.gassmann_hill(K_dry, K_s, phi, sw, 2.25e9, 0.05e9, G_dry)
        tau, zeta = poro.johnson_params_from_layering(0.2, sw, Lw, Lg, Kgw, Kgh)
        assert tau > 0 and zeta > 0
        w = 2 * np.pi * np.logspace(-3, 5, 300)
        Ke = poro.layered_wiff_modulus(w, 0.2, sw, Lw, Lg) - 4 / 3 * G_dry
        Kj = poro.johnson_patchy_modulus(w, Kgw, Kgh, tau, zeta)
        qe, qj = Ke.imag / Ke.real, Kj.imag / Kj.real
        # asymptotes are matched exactly; around the peak Johnson's two-parameter form is within ~20 per cent
        assert qj[0] / qe[0] == pytest.approx(1.0, rel=0.02)
        m = qe > 0.1 * qe.max()
        assert np.max(np.abs(qj[m] / qe[m] - 1)) < 0.25


def test_crack_density_porosity_round_trip():
    for a in (1e-3, 0.05):
        eps = cracks.crack_density_from_porosity(0.01, a)
        assert eps == pytest.approx(3 * 0.01 / (4 * np.pi * a))
        assert cracks.crack_porosity(eps, a) == pytest.approx(0.01)


def test_phase_change_fraction_scales_strength():
    args = (130e9, 0.1, 5e-3, 1.2e-7, 100.0)
    m1 = phase_change_bulk(*args)
    mx = phase_change_bulk(*args, fraction=0.1)
    w = np.array([2 * np.pi / 100.0])
    assert mx.solidus_fraction == 0.1 and mx.dJ_phase == m1.dJ_phase
    # the relaxed extra compliance scales with x
    assert (1 / mx.C_relax - 1 / mx.C_u) == pytest.approx(0.1 * (1 / m1.C_relax - 1 / m1.C_u), rel=1e-10)
    assert mx.Qinv(w)[0] < m1.Qinv(w)[0]
    with pytest.raises(ValueError):
        phase_change_bulk(*args, fraction=-0.1)


def test_in_polygon_square_and_concave():
    from gsmq.fielddata import in_polygon
    sq_la, sq_lo = np.array([0, 0, 1, 1.0]), np.array([0, 1, 1, 0.0])
    assert list(in_polygon(np.array([0.5, 1.5, -0.1]), np.array([0.5, 0.5, 0.5]), sq_la, sq_lo)) == [True, False, False]
    # L-shaped (concave) polygon: the notch is outside
    la = np.array([0, 0, 1, 1, 2, 2.0]); lo = np.array([0, 2, 2, 1, 1, 0.0])
    assert list(in_polygon(np.array([0.5, 1.5, 1.5]), np.array([1.5, 1.5, 0.5]), la, lo)) == [True, False, True]


def test_spatial_nulls_detect_a_planted_anomaly_and_not_a_null():
    """A planted high around the 'field' centres is detected by all three spatial tests; with no anomaly the
    p values are not small."""
    from gsmq.fielddata import translation_test, random_centre_test, region_translation_test
    rng = np.random.default_rng(0)
    g = np.linspace(-1.5, 1.5, 31)
    LA, LO = [a.ravel() for a in np.meshgrid(g, g, indexing="ij")]
    base = rng.normal(1.0, 0.1, LA.size)
    centres = np.array([[0.0, 0.0], [0.2, 0.2]])
    hot = base + 2.0 * (np.hypot(LA * 111, LO * 111) < 25)
    inside = lambda la, lo: (np.abs(la) < 1.4) & (np.abs(lo) < 1.4)                     # noqa: E731
    assert translation_test(LA, LO, hot, centres, 20.0, inside, 200, 1, max_shift_deg=1.0)["p"] < 0.05
    assert random_centre_test(LA, LO, hot, centres, 20.0, 200, 1)["p"] < 0.05
    assert random_centre_test(LA, LO, base, centres, 20.0, 200, 1)["p"] > 0.05
    poly_la, poly_lo = np.array([-0.3, -0.3, 0.3, 0.3]), np.array([-0.3, 0.3, 0.3, -0.3])
    r = region_translation_test(LA, LO, hot, poly_la, poly_lo, 200, 1, dlat=(-1.0, 1.0), dlon=(-1.0, 1.0), min_offset_deg=0.6)
    assert r["p"] < 0.05 and r["median_in"] > r["median_out"]
