"""Smoke tests for demos 26-42: each runs as a subprocess from the repository root, exits 0 and writes its figure."""
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEMOS = [
    "26_readouts_one_potential",
    "27_linearise_your_model",
    "28_bulk_partition",
    "29_wiff_patchy_saturation",
    "30_squirt_and_cracks",
    "31_phase_change_and_thermoelastic",
    "32_melt_texture",
    "33_anisotropy_layering",
    "34_tidal_love_icy_moon",
    "35_synthetic_inversion_quick",
    "36_arrhenius_and_scaling",
    "37_mixing_and_homogenisation",
    "38_seismic_thermometry",
    "39_virtual_forced_oscillation",
    "40_druckerprager_and_solver",
    "41_fit_stress_strain_record",
    "42_fit_Q_spectrum",
]


@pytest.mark.parametrize("name", DEMOS)
def test_demo_runs_and_writes_figure(name):
    fig = ROOT / "demos" / "figs" / f"{name}.png"
    if fig.exists():
        fig.unlink()
    proc = subprocess.run([sys.executable, str(ROOT / "demos" / f"{name}.py")], cwd=ROOT,
                          capture_output=True, text=True, timeout=300,
                          env={**__import__("os").environ, "MPLBACKEND": "Agg", "GSMQ_DEMO_DOC_FIGS": "0"})
    assert proc.returncode == 0, f"{name} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    assert fig.exists(), f"{name} did not write {fig}"
    assert fig.stat().st_size > 10_000
