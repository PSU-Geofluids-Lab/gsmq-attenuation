"""SI2 (bipotential theory): the identities and screens quoted in paper1/si2/SI2_main.tex, recomputed
by repro/paper1/si2_bipotential.py. The claims tested are the ones the text makes."""
import json, math, pathlib, subprocess, sys
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def R():
    subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "repro/paper1/si2_bipotential.py")],
                   check=True, capture_output=True, cwd=ROOT)
    return json.loads((ROOT / "build/p1_si2_bipotential.json").read_text())


def test_dp_identities_and_inclusions(R):
    assert R["dp_2d_vs_tensor"] < 1e-10 and R["dp_gap_identity"] < 1e-10
    assert R["dp_incl_flux_viol"] == 0 and R["dp_incl_force_viol"] == 0 and R["dp_incl_n"] > 10000
    assert abs(R["dp_flow_ratio_from_inclusion"]) < 1e-12


def test_af_gap_identity_and_branch_bipotential(R):
    assert R["af_gap_identity"] < 1e-10 and R["af_extremal"] < 1e-10
    p = R["af_plus"]
    assert p["tested"] > 1000 and p["fails_convex_flux"] == p["fails_convex_force"] == p["fails_FY"] == p["fails_graph"] == 0
    b = R["af_both"]
    assert b["fails_convex_flux"] > 0.05 * b["tested"] and b["fails_convex_force"] == 0 and b["fails_FY"] == 0
    assert not R["af_kink_midpoint"]["on_flow_rule"]


def test_no_potential_two_point_test(R):
    assert R["mono_dp_example"] < 0 and R["mono_af_example"] < 0
    assert abs(R["mono_dp_assoc"]) < 1e-10          # associated limit: monotone (zero to rounding)


def test_af_closed_form_return_map(R):
    assert R["af_closed_form"] < 1e-9 and R["af_closed_form_n"] > 1000
    assert R["af_min_increment"] > 0


def test_general_route_cost_is_quoted_as_an_order_of_magnitude(R):
    """SI2 Section 7 says the general route is about 10^k times slower than the closed form; k is the rounded
    log10 of a best-of-n timing ratio, so the sentence needs the route to be slower and k to match the ratio."""
    c = R["slv_af_cycle"]
    assert c["ratio"] > 3 and c["ratio_log10_rounded"] >= 1
    assert abs(math.log10(c["ratio"]) - c["ratio_log10_rounded"]) <= 0.5
