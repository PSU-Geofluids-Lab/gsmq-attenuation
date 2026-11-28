"""Paper 2 geothermal application: the ratio form of the exact partition, and the published-model analysis."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

from gsmq import observation as ob

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gp", ROOT / "repro" / "paper2" / "geothermal_partition.py")
gp = importlib.util.module_from_spec(spec); spec.loader.exec_module(gp)


def test_ratio_form_matches_exact_partition():
    """(Q_S/Q_P - L_S)/L_K recovers Q_K^-1/Q_S^-1 from complex moduli (low-loss limit, real-part weights)."""
    K0, G0 = 40e9, 25e9
    for qk, qs in ((50.0, 200.0), (300.0, 100.0), (120.0, 120.0)):
        o = ob.observables(K0 * (1 + 1j / qk), G0 * (1 + 1j / qs), rho=2700.0)
        vpvs = float(o["VpVs"])
        r = gp.bulk_ratio(o["Qinv_P"] / o["Qinv_S"], vpvs)            # Q_P^-1/Q_S^-1 = Q_S/Q_P
        assert abs(r / (qs / qk) - 1) < 5e-3


def test_equal_q_means_equal_loss_for_any_vpvs():
    for v in (1.6, 1.73, 1.9):
        assert gp.bulk_ratio(1.0, v) == pytest.approx(1.0)


def test_published_tvz_outline_contains_the_fields():
    from gsmq.fielddata import load_polygon, in_polygon
    la, lo = load_polygon(ROOT / gp.CF["tvz_polygon"])
    c = np.array(list(gp.CF["fields"].values()))
    assert in_polygon(c[:, 0], c[:, 1], la, lo).all()
    assert not in_polygon(np.array([-40.0, -41.3]), np.array([175.0, 174.8]), la, lo).any()   # Manawatu, Wellington


@pytest.mark.skipif(not (ROOT / "data/external/nz_wide_2p3/Qpnzw2p3xyzltln.tbl.txt").exists(), reason="NZ-wide data not present")
def test_analysis_runs_and_reports_the_revised_result():
    """Revised analysis (published TVZ outline, spatial nulls): the depth window selects the node depths 1, 3, 5, 8 km;
    the TVZ leans bulk-dominated relative to the rest of the North Island; the producing fields are NOT separable
    from the rest of the rift under the spatial nulls (the first draft's box result was an artefact)."""
    o = gp.main()
    assert o["node_depths_km"] == [1.0, 3.0, 5.0, 8.0]
    assert o["tvz"]["r_median"] > 1.0 > o["rest"]["r_median"]
    assert o["region_test"]["p_col"] < 0.01
    ft = o["field_test"]
    assert ft["p_trans"] > 0.05 and ft["p_col"] > 0.05
    assert o["field_columns"]["Rotokawa"]["shared_with"] == ["Wairakei"]
    assert (ROOT / "build" / "numbers_p2_geothermal.tex").exists()
