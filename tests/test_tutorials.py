"""The student tutorials must build and execute without error against the current gsmq."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_tutorials_execute(tmp_path):
    import nbformat
    r = subprocess.run([sys.executable, str(ROOT / "tutorials" / "build_tutorials.py")], cwd=ROOT,
                       capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stderr[-2000:]
    nbs = sorted((ROOT / "tutorials").glob("0*.ipynb"))
    assert len(nbs) == 6
    for p in nbs:
        nb = nbformat.read(p, 4)
        errs = [o for c in nb.cells for o in c.get("outputs", []) if o.output_type == "error"]
        assert not errs, f"{p.name}: {errs[0].ename}: {errs[0].evalue}"
