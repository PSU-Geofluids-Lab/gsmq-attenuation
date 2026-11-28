"""Drift guard: every Paper-1 number is regenerated from config/params.toml and compared with the
committed snapshot repro/expected_numbers_paper1.json. A failure means a code or config change moved
a number that the manuscript quotes -- re-run repro/paper_numbers.py, review the diff, and update the
snapshot deliberately (python repro/paper_numbers.py --snapshot)."""
import json, pathlib, runpy, math
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _same(a, b):
    """Equal to 1e-6 relative, with NaN equal to NaN (a macro may legitimately be 'none', stored as NaN)."""
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-15)


def test_paper1_numbers_match_snapshot():
    need = ["thermometry_joint.json", "inversion_identifiability.json", "inversion_ql6_prem.json"]
    missing = [n for n in need if not (ROOT / "build" / n).exists()]
    if missing:
        pytest.skip(f"worked-example outputs missing ({missing}); run `make examples`")
    ns = runpy.run_path(str(ROOT / "repro" / "paper_numbers.py"), run_name="not_main")
    got = ns["NUMS"]
    exp = json.loads((ROOT / "repro" / "expected_numbers_paper1.json").read_text())
    assert set(got) == set(exp), f"macro set changed: +{set(got)-set(exp)} -{set(exp)-set(got)}"
    bad = [k for k in exp if not _same(got[k]["value"], exp[k]["value"])]
    assert not bad, "numbers drifted: " + ", ".join(f"{k}: {exp[k]['value']} -> {got[k]['value']}" for k in bad)


def test_paper2_numbers_match_snapshot():
    """Same guard for Paper 2 (repro/paper2_numbers.py, snapshot repro/expected_numbers_paper2.json). The macros
    read the figure JSON, so the figures must have been generated (`make paper2-figures`)."""
    missing = [n for n in ("p2_fig01_mechanisms.json", "p2_fig08_texture.json") if not (ROOT / "build" / n).exists()]
    if missing:
        pytest.skip(f"Paper-2 figure outputs missing ({missing}); run `make paper2-figures`")
    ns = runpy.run_path(str(ROOT / "repro" / "paper2_numbers.py"), run_name="not_main")
    got = ns["NUMS"]
    exp = json.loads((ROOT / "repro" / "expected_numbers_paper2.json").read_text())
    assert set(got) == set(exp), f"macro set changed: +{set(got)-set(exp)} -{set(exp)-set(got)}"
    bad = [k for k in exp if not _same(got[k]["value"], exp[k]["value"])]
    assert not bad, "numbers drifted: " + ", ".join(f"{k}: {exp[k]['value']} -> {got[k]['value']}" for k in bad)
