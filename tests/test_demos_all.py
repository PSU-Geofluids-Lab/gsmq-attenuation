"""Every demo runs cleanly: demos 01-25 here (26-42 also check their figures in test_demos_new.py). Each runs as a
subprocess from the repository root, must exit 0 and must print no warning. GSMQ_DEMO_DOC_FIGS=0 keeps demos 15-24
from rewriting the tracked documentation figures."""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEMOS = sorted(p.stem for p in (ROOT / "demos").glob("[0-9][0-9]_*.py") if int(p.stem[:2]) <= 25)


def test_demo_list_is_complete():
    assert len(DEMOS) == 25


@pytest.mark.parametrize("name", DEMOS)
def test_demo_runs_cleanly(name):
    env = {**os.environ, "MPLBACKEND": "Agg", "GSMQ_DEMO_DOC_FIGS": "0", "PYTHONWARNINGS": "default",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    proc = subprocess.run([sys.executable, str(ROOT / "demos" / f"{name}.py")], cwd=ROOT, capture_output=True,
                          text=True, timeout=600, env=env)
    assert proc.returncode == 0, f"{name} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    assert "warning" not in proc.stderr.lower(), proc.stderr[-2000:]
