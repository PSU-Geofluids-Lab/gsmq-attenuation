"""Regenerate every figure used by docs/models/*.md (run from v2/: python docs/make_model_figs.py).

The model-library demos (15-24) write docs/figs/models/<page>.png themselves. Figures REUSED from the older
demos (02, 06, 08, 09) are copied here from demos/figs/ (the demo is run first if its figure is missing)."""
from __future__ import annotations
import pathlib, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figs" / "models"
OUT.mkdir(parents=True, exist_ok=True)
NEW = sorted((ROOT / "demos").glob("1[5-9]_*.py")) + sorted((ROOT / "demos").glob("2[0-4]_*.py"))
REUSE = {"02_olivine_mush.py": ("02_olivine.png", "olivine_mush_demo02.png"),
         "06_premelt_water.py": ("06_premelt_water.png", "premelt_water_demo06.png"),
         "08_learned_potential.py": ("08_learned_potential.png", "learned_demo08.png"),
         "09_learned_trained.py": ("09_learned_trained.png", "learned_demo09.png")}

if __name__ == "__main__":
    only_copy = "--copy-only" in sys.argv
    if not only_copy:
        for p in NEW:
            print("==", p.name); subprocess.run([sys.executable, str(p)], cwd=ROOT, check=True, capture_output=True)
    for demo, (src, dst) in REUSE.items():
        s = ROOT / "demos" / "figs" / src
        if not s.exists():
            subprocess.run([sys.executable, str(ROOT / "demos" / demo)], cwd=ROOT, check=True, capture_output=True)
        shutil.copy(s, OUT / dst); print(f"copied demos/figs/{src} -> docs/figs/models/{dst}")
