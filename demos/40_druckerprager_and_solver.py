"""
Demo 40 -- The non-associated Drucker-Prager integrator and the general bipotential solver.

Run (from the repository root):  python demos/40_druckerprager_and_solver.py
Shows: (a) drained triaxial compression of a dilatant material: the deviator stress saturates at the analytic strength
q = (k - a_f sigma_c)/(1/sqrt(3) - a_f/3); (b) plastic volumetric strain against plastic shear strain: slope a_g (the
dilatancy), where normality (associated flow) would give a_f; (c) the same Armstrong-Frederick cycle integrated by the
closed-form return map and by the general frozen-force solver, which agree to solver tolerance.
Uses gsmq.DruckerPrager (closed-form step, consistent tangent), gsmq.bipotential_solver.solve_step (any bipotential law).
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from _plotstyle import save, plt, PAL, INK2

K, G, k, a_f, a_g = 1000.0, 600.0, 10.0, 0.5, 0.2
sc = -5.0
res = {}
for label, ag in (("non-associated ($a_g=0.2$)", a_g), ("associated ($a_g=a_f$)", a_f)):
    m = gsmq.DruckerPrager(K, G, k, a_f, ag)
    res[label] = m.drained_triaxial(sc, -np.linspace(0, 0.08, 400))
q_th = (k - a_f * sc) / (1 / np.sqrt(3) - a_f / 3)
ea, el, sa, q, p, trp, eeq = res["non-associated ($a_g=0.2$)"]
print(f"triaxial strength: {abs(q[-1]):.6f} MPa (analytic {q_th:.6f}); tr(eps_p)/eps_eq = {trp[-1] / eeq[-1]:.6f} (a_g = {a_g})")

af1 = gsmq.ArmstrongFrederick(70e3, 20e3, 80.0, 200.0); af2 = gsmq.ArmstrongFrederick(70e3, 20e3, 80.0, 200.0)
eps = np.concatenate([np.linspace(0, .02, 100), np.linspace(.02, -.02, 200), np.linspace(-.02, .02, 200)])
s1, X1 = af1.simulate(eps); s2, X2 = af2.simulate(eps, method="general")
print(f"AF cycle: closed form vs general solver: max |d sigma| = {np.abs(s1 - s2).max():.2e} MPa; "
      f"cumulative dissipation {af1.Dcum:.6f} vs {af2.Dcum:.6f}")

fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
for (label, r), col, ls in zip(res.items(), PAL, ("-", "--")):
    ax[0].plot(-r[0] * 100, np.abs(r[3]), color=col, ls=ls, label=label)
ax[0].axhline(q_th, color=INK2, ls=":", lw=0.8)
ax[0].set(xlabel="axial strain (%)", ylabel="|q| (deviator stress)", title="(a) drained triaxial: analytic strength dotted")
ax[0].legend(loc="lower right")
for (label, r), col, ls in zip(res.items(), PAL, ("-", "--")):
    ax[1].plot(r[6], r[5], color=col, ls=ls, label=label)
ax[1].set(xlabel=r"plastic shear strain $\varepsilon^p_{eq}$", ylabel=r"plastic volumetric strain tr $\varepsilon_p$",
          title="(b) dilatancy: slope $a_g$ vs $a_f$")
ax[1].legend(loc="upper left")
ax[2].plot(eps * 100, s1, color=PAL[0], label="closed-form return map")
ax[2].plot(eps * 100, s2, color=PAL[1], ls="--", label="general solver")
ax[2].set(xlabel="strain (%)", ylabel="stress (MPa)", title=f"(c) AF cycle: max difference {np.abs(s1 - s2).max():.0e} MPa")
ax[2].legend(loc="upper left")
fig.tight_layout()
save(fig, "40_druckerprager_and_solver", "druckerprager")
