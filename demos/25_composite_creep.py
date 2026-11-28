"""
Demo 25 -- Composite olivine creep with grain-size evolution as ONE nonlinear GSM (gsmq.composite).

Run (from the repository root):  python demos/25_composite_creep.py          (about 15 s)
Model: Psi = 1/2 E_U (eps - eps_v)^2 + sigma_rho^2/(2M) + c_gb gamma/d; series creep mechanisms add their dual
potentials (HK03 diffusion + Breithaupt/Hein glide with back stress + Hansen 2011 disGBS); dislocation density evolves
as in Breithaupt/Hein with sigma_d = beta mu b/d on the EVOLVING grain size; grains grow by the gradient of a convex
growth potential and shrink by the Austin-Evans (2007) wattmeter (non-associative, charged to the dissipation).
Shows: (a) Q_mu^-1(f), 1e-9-10 Hz, of the hybrid GSM (JF10 anelastic band at the steady grain size, in series with
the exact creep tangent) at three tectonic biases; (b) which mechanism carries the loss at each frequency;
(c) deformation-mechanism map with the wattmeter steady grain size; (d) the tangent time scales against bias.
The figure is the same as the Paper 1 SI figure (repro/paper1/si_composite.py, whose `figure` is reused here).
"""
import os, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro")); sys.path.insert(0, str(ROOT / "repro" / "paper1"))
import si_composite as sc                                                  # noqa: E402

res = sc.compute(fast=True)
out = [ROOT / "demos" / "figs" / "25_composite_creep.png"]
if os.environ.get("GSMQ_DEMO_DOC_FIGS", "1") != "0":                     # the tests set 0: leave the docs figure alone
    out.append(ROOT / "docs" / "figs" / "models" / "composite_creep.png")
for p in out:
    p.parent.mkdir(parents=True, exist_ok=True)
sc.figure(res, out)
m = res["model"]
w = 2 * np.pi * np.array([1.0, 1 / sc.P_M2, 1 / sc.YR])
for b, hb in zip(res["biases"], res["hyb"]):
    h = hb["h"]; st = h.steady
    P = m.loss_partition(h, w)
    dom = [max(P, key=lambda k: P[k][i]) for i in range(len(w))]
    print(f"bias {b/1e6:4.1f} MPa: d_ss = {st['d']*1e3:6.2f} mm, steady rate {st['f']:.2e} 1/s "
          f"(disGBS {100*st['f_gbs']/st['f']:.0f}%), Q^-1(1 Hz, M2, 1 yr) = {np.round(h.Qinv(w), 4)}, "
          f"dominant: {dom}")
print("saved", *[str(p.relative_to(ROOT)) for p in out])
