"""
Demo 22 -- SCAM brittle damage (Petit et al. 2024) as a damage GSM.

Run (from the repository root):  python demos/22_scam_damage.py
Shows: the Sub-Critically Altered Maxwell law for Westerly granite (Petit Table 1): (a) constant strain-rate
tests at three confining pressures (peak strength and post-peak softening); (b) damage D; (c) three-phase
brittle creep (decelerating -> secondary -> accelerating) at three hold stresses, time to failure falling with
stress; (d) the damage-degraded modulus G0 f(D); the damage dissipation is >= 0 along the loading path (second law,
gsmq.bipotential.run_scam_bipotential, printed). SCAM is a Maxwell GSM whose modulus G0 f(D) is degraded by damage.
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from _plotstyle import save, plt, PAL, INK2

s = gsmq.SCAMModel()
fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.0))
for k, pc in enumerate((50e6, 100e6, 150e6)):
    e, dsig, D = s.constant_strain_rate(rate=1e-5, pc=pc)
    ip = int(np.argmax(dsig))
    ax[0, 0].plot(e, dsig, color=PAL[k], label=f"$p_c$ = {pc/1e6:.0f} MPa")
    ax[0, 1].plot(e, D, color=PAL[k], label=f"$p_c$ = {pc/1e6:.0f} MPa")
    ax[1, 1].plot(e, s.f(D), color=PAL[k], label=f"$p_c$ = {pc/1e6:.0f} MPa")
    print(f"p_c = {pc/1e6:.0f} MPa: peak {dsig[ip]:.0f} MPa at {e[ip]:.2f}% strain (D = {D[ip]:.3f})")
ax[0, 0].set(xlabel="axial strain (%)", ylabel="differential stress (MPa)", title=r"(a) constant strain rate $10^{-5}$ s$^{-1}$")
ax[0, 1].set(xlabel="axial strain (%)", ylabel="damage D", title="(b) damage growth")
ax[0, 0].legend(loc="lower right")
for k, fr in enumerate((0.80, 0.85, 0.90)):
    r = s.brittle_creep(hold_fraction=fr, pc=150e6)
    ax[1, 0].loglog(r["t"] / r["t_failure"], r["strain_rate"], color=PAL[k],
                    label=f"hold {fr:.0%} of peak: $t_f$ = {r['t_failure']:.1e} s")
    print(f"hold {fr:.0%} of peak ({r['hold_MPa']:.0f} MPa): time to failure {r['t_failure']:.2e} s")
ax[1, 0].set(xlabel=r"$t/t_{failure}$", ylabel=r"strain rate (s$^{-1}$)", title="(c) brittle creep, $p_c$ = 150 MPa")
ax[1, 0].legend(loc="upper left", fontsize=6.8)
e, dsig, D, minD = gsmq.run_scam_bipotential(rate=1e-5, pc=150e6)
print(f"SCAM through the bipotential runner: min damage dissipation {minD:.2e} (>= 0)")
ax[1, 1].set(xlabel="axial strain (%)", ylabel=r"$G/G_0 = f(D)$", title="(d) damage-degraded modulus (the GSM stiffness)")
fig.suptitle("SCAM brittle damage (Petit et al. 2024), Westerly granite; second law: min damage dissipation "
             f"increment = {minD:.1e} (>= 0)", fontsize=10)
fig.tight_layout()
save(fig, "22_scam_damage", "scam")
