"""
Demo 05. Beyond the associative case: bipotentials and the second law.

Run (from the repository root):  python demos/05_nonassociative.py
Shows: Armstrong-Frederick kinematic hardening (dissipation >= 0 every step; back stress saturates at
a/gamma); the separately convex Drucker-Prager bipotential certified numerically (convexity, Fenchel-Young,
equality on the non-associated flow rule); SCAM and the full-polycrystal dislocation model with dissipation D >= 0.
Note: the AF dissipation function here is NOT a separately convex bipotential as written (see
gsmq.bipotential.af_bipotential); only D >= 0 is claimed for it.
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gsmq
FIGS = ROOT / "demos" / "figs"; FIGS.mkdir(parents=True, exist_ok=True)
W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731

from gsmq.bipotential import dp_bipotential, check_bipotential

af = gsmq.ArmstrongFrederick(E=70e3, a=20e3, gamma=80.0, sigma_y=200.0)
eps = np.concatenate([np.linspace(0, 0.02, 400), np.linspace(0.02, -0.02, 800), np.linspace(-0.02, 0.02, 800)])
sig, X = af.simulate(eps)
print(f"ARMSTRONG-FREDERICK: min dD = {af.min_D_inc:.2e} (>= 0), |sigma_b|max = {np.abs(X).max():.0f} MPa "
      f"(a/gamma = {af.X_saturation:.0f}), cumulative D = {af.Dcum:.2f}")

k, a_f, a_g = 10.0, 0.5, 0.2
def dev(rng):
    A = rng.normal(size=(3, 3)); A = 0.5 * (A + A.T); return A - np.trace(A) / 3 * np.eye(3)
eeq = lambda e: np.sqrt(2 * np.tensordot(e, e))  # noqa: E731
def force(rng):
    p = rng.uniform(-30, k / a_f); s0 = dev(rng); t0 = np.sqrt(0.5 * np.tensordot(s0, s0))
    return s0 * (k - a_f * p) * rng.uniform(0, 1) / t0 + p * np.eye(3)
def flux(rng):
    e = dev(rng) * rng.uniform(0.1, 3); return e + (a_g * eeq(e) + rng.exponential(1.0)) / 3 * np.eye(3)
def graph(rng):
    p = rng.uniform(-20, k / a_f - 1); s0 = dev(rng); t0 = np.sqrt(0.5 * np.tensordot(s0, s0))
    e = rng.uniform(0.1, 2) * s0 / t0 / 2; return e + a_g * eeq(e) / 3 * np.eye(3), s0 * (k - a_f * p) / t0 + p * np.eye(3)
r = check_bipotential(lambda x, s: dp_bipotential(x, s, k, a_f, a_g), flux, force, n=2000, graph_sampler=graph)
print(f"DRUCKER-PRAGER bipotential (af={a_f}, ag={a_g}): {r}")

e, dsig, D, minD = gsmq.run_scam_bipotential(rate=1e-5, pc=150e6)
print(f"SCAM: peak {np.max(dsig):.0f} MPa, min damage dissipation {minD:.2e} (>= 0)")
q, E = gsmq.run_dislocation_bipotential(f=1e-3, sigA=5e6, sig_dc=20e6)
print(f"Dislocation (full polycrystal, AF recovery): Q^-1 = {q:.3f} >= 0 (cyclic dissipation non-negative)")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.plot(eps * 100, sig)
    ax.set(xlabel="strain (%)", ylabel="stress (MPa)", title="Armstrong-Frederick hysteresis")
    fig.tight_layout(); fig.savefig(FIGS / "05_af_hysteresis.png", dpi=120); print("saved demos/figs/05_af_hysteresis.png")
except ImportError:
    pass
