"""
Demo 24. Non-associative laws as bipotentials (de Saxce & Feng 1991): Armstrong-Frederick and Drucker-Prager.

Run (from the repository root):  python demos/24_bipotentials.py
Shows: (a) Armstrong-Frederick kinematic hardening: stress and back stress, which saturates at a/gamma; (b) the
cumulative dissipation is non-decreasing (every return-map increment D >= 0); (c) the separately convex
Drucker-Prager bipotential: the Fenchel-Young gap b(x, X^d) - <X^d, x> (flux x, force X^d) is >= 0 over random admissible pairs and = 0
on the non-associated flow rule (check_bipotential). Complements demo 05 (printed checks).
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq.bipotential import dp_bipotential, check_bipotential
from _plotstyle import save, plt, PAL, INK2

af = gsmq.ArmstrongFrederick(E=70e3, a=20e3, gamma=80.0, sigma_y=200.0)
eps = np.concatenate([np.linspace(0, 0.02, 400), np.linspace(0.02, -0.02, 800), np.linspace(-0.02, 0.02, 800)])
Dc = []
out = []
for e in eps:
    out.append(af.step_strain(e)); Dc.append(af.Dcum)
sig, X = np.array([o[0] for o in out]), np.array([o[1] for o in out])
print(f"Armstrong-Frederick: min dissipation increment {af.min_D_inc:.2e} (>= 0); |sigma_b|max = {np.abs(X).max():.0f} MPa "
      f"(a/gamma = {af.X_saturation:.0f})")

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
b = lambda x, s: dp_bipotential(x, s, k, a_f, a_g)                # noqa: E731
res = check_bipotential(b, flux, force, n=2000, graph_sampler=graph)
print(f"Drucker-Prager bipotential (af={a_f}, ag={a_g}): {res}")
rng = np.random.default_rng(1)
gap_r, gap_g = [], []
for _ in range(3000):
    x, A = flux(rng), force(rng)
    v = b(x, A)
    if np.isfinite(v):
        gap_r.append((v - np.sum(A * x)) / (1 + abs(v)))
for _ in range(400):
    x, A = graph(rng)
    v = b(x, A); gap_g.append((v - np.sum(A * x)) / (1 + abs(v)))

fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
ax[0].plot(eps * 100, sig, color=PAL[0], label=r"stress $\sigma$")
ax[0].plot(eps * 100, X, color=PAL[1], label=r"back stress $\sigma_b$")
ax[0].axhline(af.X_saturation, color=INK2, lw=0.7, ls=":"); ax[0].axhline(-af.X_saturation, color=INK2, lw=0.7, ls=":")
ax[0].set(xlabel="strain (%)", ylabel="MPa", title="(a) Armstrong-Frederick cycle ($\\pm a/\\gamma$ dotted)")
ax[0].legend(loc="upper left")
ax[1].plot(np.arange(eps.size), Dc, color=PAL[0])
ax[1].set(xlabel="strain step", ylabel=r"cumulative dissipation (MPa)", title="(b) second law: non-decreasing")
ax[2].hist(np.log10(np.maximum(gap_r, 1e-16)), bins=40, color=PAL[0], alpha=0.85, label="random admissible pairs")
ax[2].hist(np.log10(np.maximum(np.abs(gap_g), 1e-16)), bins=10, color=PAL[1], alpha=0.85, label="on the flow rule (|gap|)")
ax[2].set(xlabel=r"$\log_{10}$ relative gap $[b - \langle \mathbf{X}^{d}, x\rangle]/(1+|b|)$", ylabel="count",
          title=f"(c) DP bipotential: FY fails = {res['fails_FY']}, convexity fails = "
                f"{res['fails_convex_flux'] + res['fails_convex_force']}")
ax[2].legend(loc="upper left", fontsize=6.8)
fig.tight_layout()
save(fig, "24_bipotentials", "bipotentials")
