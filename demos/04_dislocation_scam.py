"""
Demo 04 -- Microphysical nonlinear models: dislocation back stress (Breithaupt 2023; Hein 2025) and
brittle damage (SCAM, Petit 2024).

Run (from the repository root):  python demos/04_dislocation_scam.py
Shows: (a) at FIXED bias, Q^-1 = tan(delta_1) is flat in amplitude while the harmonic distortion grows
with it; Q^-1 is set by the bias. The small-amplitude limit is the exact tangent GSM -- a Burgers element
(back-stress SLS + the linearised steady-creep dashpot); Hein's SLS is its high-frequency limit.
(b) SCAM peak strength and brittle creep times to failure.
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gsmq
FIGS = ROOT / "demos" / "figs"; FIGS.mkdir(parents=True, exist_ok=True)
W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731

m = gsmq.DislocationCreep(T=1473.0, d=1e-3, large_grain=True)
print("DISLOCATION, 1 mHz, fixed bias 20 MPa:")
for sa in (0.5e6, 5e6, 15e6):
    r = m.forced_oscillation_full(1e-3, sa, 20e6, ncyc=30, ppc=300)
    print(f"  sigma_A = {sa/1e6:4.1f} MPa:  Q^-1 = {r['Qinv']:.4f},  THD = {r['THD']:.2e}")
print("small-amplitude Q^-1 vs the exact tangent GSM and Hein's SLS (bias 20 MPa):")
tg, sls = m.tangent_gsm(20e6), m.tangent_sls(20e6)
for f in (1e-5, 1e-3):
    q = m.forced_oscillation_full(f, 0.4e6, 20e6, ncyc=40, ppc=400)["Qinv"]
    print(f"  f = {f:.0e} Hz:  nonlinear {q:.4f}  |  tangent Burgers {tg.Qinv(W([f]))[0]:.4f}  |  SLS {sls.Qinv(W([f]))[0]:.4f}")

print("\nSCAM (Westerly granite), 1e-5 /s, p_c = 150 MPa:")
s = gsmq.SCAMModel()
e, dsig, D = s.constant_strain_rate(rate=1e-5, pc=150e6)
ip = int(np.argmax(dsig))
print(f"  peak {dsig[ip]:.0f} MPa at {e[ip]:.2f}% strain (damage {D[ip]:.2f})")
for fr in (0.80, 0.85, 0.90):
    r = s.brittle_creep(hold_fraction=fr, pc=150e6)
    print(f"  hold {fr*100:.0f}% of peak: time to failure {r['t_failure']:.2e} s")
