"""Butler (2025) Fig. 4 digitization and the Hawaiian Q_K(f) fit (repro/paper2/digitize_butler_fig4.py,
repro/paper2/hawaii_fit.py; Paper 2 Section 6.1, Fig. 5b c-d, Table 3).

1. The digitized medians reproduce the 10 Hz values quoted in Butler's text within the digitizing uncertainty plus the
   roughness of the median curve over 10 +- 0.5 Hz, except Mauna Loa Q_K, whose plotted curve lies above the quoted
   ~25 by more than that uncertainty (a documented discrepancy between Butler's figure and text; the test pins it).
2. The digitized reference lines (drawn by Butler at Q_mu = 650, and at 500 and 300) read back within 2.5 px (the cyan line is 2.2 px, ~6 in Q, below 650).
3. The fit machinery runs, film_fast reproduces gsmq.texture.melt_squirt_gsm, a synthetic power law is recovered,
   and the fitted models behave as expected on the real data (constant Q disfavoured at Mauna Loa)."""
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repro")); sys.path.insert(0, str(ROOT / "repro" / "paper2"))
import hawaii_fit as HF  # noqa: E402

BUTLER_10HZ = {("Kilauea", "Q_mu"): 400.0, ("MaunaLoa", "Q_mu"): 115.0, ("Kilauea", "Q_K"): 425.0,
               ("MaunaLoa", "Q_K"): 25.0}


@pytest.fixture(scope="module")
def data():
    return HF.load_digitized()


def test_csv_has_four_curves_on_quarter_hertz_grid(data):
    assert set(data) == set(BUTLER_10HZ)
    for (v, q), (f, Q) in data.items():
        assert np.all(np.diff(f) > 0) and np.allclose(np.round(f / 0.25) * 0.25, f)
        assert np.all((Q > 0) & (Q < 1000)), (v, q)
    # extents seen on the figure
    assert data[("MaunaLoa", "Q_K")][0].max() <= 25.25 and data[("MaunaLoa", "Q_K")][0].min() <= 4.0
    assert data[("Kilauea", "Q_mu")][0].max() >= 38.0


@pytest.mark.parametrize("key", [k for k in BUTLER_10HZ if k != ("MaunaLoa", "Q_K")])
def test_digitized_reproduces_butler_10Hz(data, key):
    f, Q = data[key]
    near = Q[np.abs(f - 10.0) <= 0.5]
    dq = HF.HF["dQ_dig"]["Q_mu" if key[1] == "Q_mu" else "Q_K"]
    assert near.min() - dq <= BUTLER_10HZ[key] <= near.max() + dq, (key, near.min(), near.max())
    assert abs(near.mean() / BUTLER_10HZ[key] - 1) < 0.1          # the curve mean is within 10 per cent


def test_mauna_loa_QK_discrepancy_is_documented(data):
    """Butler's text quotes Q_K ~ 25 at 10 Hz for Mauna Loa; his plotted median is ~35-45 there."""
    f, Q = data[("MaunaLoa", "Q_K")]
    near = Q[np.abs(f - 10.0) <= 0.5]
    assert near.min() - HF.HF["dQ_dig"]["Q_K"] > 25.0
    assert 30.0 < near.mean() < 50.0


def test_reference_lines_read_back():
    meta = HF.load_meta()
    ch = meta["checks"]; qpp = meta["Q_per_px"]
    assert abs(ch["cyan_line_A"] - 650) < 2.5 * qpp["A"]
    assert abs(ch["red_line_A"] - 500) < 2.5 * qpp["A"]
    assert abs(ch["red_line_B"] - 300) < 2.5 * qpp["B"]
    assert meta["rms_linear_px"]["A"] < 3 and meta["rms_linear_px"]["B"] < 3       # axes are linear in Q
    assert meta["rms_sqrt_px"]["A"] > 10 and meta["rms_sqrt_px"]["B"] > 10         # not sqrt(Q)


def test_config_digitizing_error_matches_digitizer():
    meta = HF.load_meta()
    for q, p in (("Q_mu", "A"), ("Q_K", "B")):
        est = math.hypot(meta["pix_err"] * meta["Q_per_px"][p], meta["rms_linear_px"][p] * meta["Q_per_px"][p])
        assert abs(HF.HF["dQ_dig"][q] - est) < 1.5, (q, est)


def test_film_fast_matches_gsm():
    _, F = HF.mechanisms()
    assert HF.check_film_fast(F) < 1e-6


def test_power_law_recovered_from_synthetic():
    f = np.arange(3.0, 17.01, 0.25)
    y = np.log(0.03) - 0.8 * np.log(f / 10.0)
    rng = np.random.default_rng(1)
    yn = y + 0.05 * rng.standard_normal(f.size)
    r = HF.fit_model(lambda ff, p: p[0] - p[1] * np.log(ff / 10.0), [-3.0, 0.0], [-20, -10], [5, 10], f, yn,
                     np.full(f.size, 1e-4))
    assert abs(r["p"][1] - 0.8) < 0.05 and abs(math.exp(r["p"][0]) - 0.03) < 0.002


def test_fit_runs_and_ranks(data):
    mech, F = HF.mechanisms()
    HF.PEAK = F.peak
    sub = {k: mech[k] for k in ("melting-freezing", "patchy gas")}
    res = HF.fit_band(data, sub, HF.HF["band_fit"], HF.HF["corr_Hz"])
    ml = res["MaunaLoa"]["models"]
    assert ml["constant"]["dAIC"] > 10                            # Q_K^-1 of Mauna Loa depends on frequency
    assert ml["power law"]["p"][1] > 0.3                           # and falls with frequency
    assert ml["melting-freezing"]["dAIC"] < ml["constant"]["dAIC"]
    for vol in HF.VOLC:
        assert res[vol]["n_eff"] < res[vol]["n"] / 3               # correlation accounted for
        for r in res[vol]["models"].values():
            assert np.isfinite(r["AIC"]) and r["s0"] > 0
