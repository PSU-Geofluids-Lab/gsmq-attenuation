"""
Demo 37 -- Combining mechanisms and phases: series and parallel mechanisms, Voigt/Reuss/Hashin-Shtrikman.

Run (from the repository root):  python demos/37_mixing_and_homogenisation.py
Physics: (1) Co-active mechanisms in one volume. Under a COMMON STRAIN on a shared elastic backbone (parallel,
gsmq.parallel_mechanisms) the dissipation potentials add, the internal-variable spaces form a direct sum, and the
loss MODULI add exactly: M''_tot = sum_k M''_k (gsmq.loss_decomposition). Under a COMMON STRESS (series,
gsmq.series_mechanisms, the usual case for creep mechanisms in one grain) strain rates add, so the loss COMPLIANCES
add, J''_tot = sum_k J''_k, and the result is one generalized Burgers chain (admissible for any admissible inputs).
(2) Two phases in an aggregate. By the correspondence principle the elastic mixing formulas apply to complex moduli:
Voigt (iso-strain) and Reuss (iso-stress) bound the storage modulus; Hashin-Shtrikman-Walpole gives tighter
two-point estimates (for complex moduli they are estimates, not strict bounds). Example: anelastic olivine
(OlivineJF10, 1600 K) mixed with an elastic, stiffer garnet-like phase.
Related: Paper 1 Section on co-active mechanisms and mixing; docs/mechanisms_catalog.md; demo 07; API gsmq.mixing.
Figure: demos/figs/37_mixing_and_homogenisation.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from _plotstyle import save, plt, PAL, INK2

f = np.logspace(-6, 2, 300); w = 2 * np.pi * f

# ---------------------------------------------------------------- (1a) parallel: shared strain, loss moduli add
G = 70e9


def debye(frac, tau):
    """SLS with unrelaxed modulus G, relaxation strength Delta = frac * G and relaxation time tau."""
    k2 = G * (1 - frac) / frac                       # Delta = k1^2/(k1 + k2) = frac G  with k1 = G
    return gsmq.StandardLinearSolid(k1=G, k2=k2, eta=tau * (G + k2))


bg, peak = debye(0.05, 100.0), debye(0.02, 0.1)      # two Debye mechanisms: 5% at 100 s, 2% at 0.1 s
par = gsmq.parallel_mechanisms([bg, peak])
per, tot = gsmq.loss_decomposition([bg, peak], w)
print(f"parallel (common strain): C_u = {par.C_u/1e9:.2f} GPa; max |M''_tot - (M''_1 + M''_2)| / max M''_tot = "
      f"{np.max(np.abs(par.M_double_prime(w) - tot)) / tot.max():.1e}; {par.summary()}")

# ---------------------------------------------------------------- (1b) series: shared stress, loss compliances add
backbone = gsmq.MaxwellModel(G, 1e19)                  # elastic + steady viscous flow
ser = gsmq.series_mechanisms(backbone, [bg, peak])
Jloss = lambda m: -np.imag(m.compliance(w))            # noqa: E731  (J'' > 0 with J* = J' - i J'')
Jsum = Jloss(backbone) + Jloss(bg) + Jloss(peak)
print(f"series (common stress): {ser.n_dof} internal variables, eta_ss = {ser.eta_ss:.2e} Pa s; "
      f"max |J''_tot - sum J''_k| / max J''_tot = {np.max(np.abs(Jloss(ser) - Jsum)) / Jsum.max():.1e}")
print(f"  Q^-1 at 1 Hz: series {ser.Qinv(np.array([2*np.pi]))[0]:.4f}, parallel {par.Qinv(np.array([2*np.pi]))[0]:.4f}")

# ---------------------------------------------------------------- (2) two-phase aggregate
ol = gsmq.OlivineJF10(T=1600.0, P=3e9, d=5e-3)
G_gt, K_ol, K_gt = 90e9, 130e9, 170e9
gt = lambda om: np.full(np.shape(om), G_gt + 0j)       # noqa: E731  elastic garnet-like phase (Q^-1 = 0)
f0 = 0.05; w0 = np.array([2 * np.pi * f0])
x = np.linspace(0, 1, 51)                              # garnet volume fraction
est = {"Voigt": [], "Reuss": [], "HS upper": [], "HS lower": []}
for xi in x:
    fr = [1 - xi, xi]
    est["Voigt"].append(gsmq.voigt([ol, gt], fr, w0)[0])
    est["Reuss"].append(gsmq.reuss([ol, gt], fr, w0)[0])
    est["HS upper"].append(gsmq.hashin_shtrikman([ol, gt], [K_ol, K_gt], fr, w0, bound="upper")[0])
    est["HS lower"].append(gsmq.hashin_shtrikman([ol, gt], [K_ol, K_gt], fr, w0, bound="lower")[0])
est = {k: np.array(v) for k, v in est.items()}
i3 = np.argmin(abs(x - 0.3))
print(f"olivine (1600 K) + 30% elastic garnet at {f0} Hz: " + ", ".join(
    f"{k}: G' = {v[i3].real/1e9:.1f} GPa, Q^-1 = {gsmq.Qinv_of(v[i3]):.4f}" for k, v in est.items()))
print(f"  pure olivine at {f0} Hz: G' = {ol.M_prime(w0)[0]/1e9:.1f} GPa, Q^-1 = {ol.Qinv(w0)[0]:.4f}")
fr3 = [0.7, 0.3]
spec = {"Voigt": gsmq.voigt([ol, gt], fr3, w), "Reuss": gsmq.reuss([ol, gt], fr3, w),
        "HS upper": gsmq.hashin_shtrikman([ol, gt], [K_ol, K_gt], fr3, w, bound="upper"),
        "HS lower": gsmq.hashin_shtrikman([ol, gt], [K_ol, K_gt], fr3, w, bound="lower")}

# ================================================================ figure
fig, ax = plt.subplots(2, 2, figsize=(9.8, 7.0))
a = ax[0, 0]
a.loglog(f, per[0] / 1e9, color=PAL[0], ls="--", label=r"mechanism 1 (Debye, $\tau$ = 100 s, 5%)")
a.loglog(f, per[1] / 1e9, color=PAL[1], ls="--", label=r"mechanism 2 (Debye, $\tau$ = 0.1 s, 2%)")
a.loglog(f, par.M_double_prime(w) / 1e9, color="k", lw=2.4, alpha=0.4, label="parallel combination")
a.loglog(f, tot / 1e9, color=PAL[2], ls=":", label=r"sum $M''_1+M''_2$")
a.set(xlabel="frequency f (Hz)", ylabel=r"loss modulus $M''$ (GPa)", title="(a) common strain: loss moduli add",
      ylim=(1e-3, 300))
a.legend(loc="upper left", fontsize=7)

a = ax[0, 1]
a.loglog(f, Jloss(backbone) * G, color=PAL[3], ls="--", label=r"Maxwell backbone ($\eta$ = 1e19 Pa s)")
a.loglog(f, Jloss(bg) * G, color=PAL[0], ls="--", label="mechanism 1")
a.loglog(f, Jloss(peak) * G, color=PAL[1], ls="--", label="mechanism 2")
a.loglog(f, Jloss(ser) * G, color="k", lw=2.4, alpha=0.4, label="series combination (one Burgers chain)")
a.loglog(f, Jsum * G, color=PAL[2], ls=":", label=r"sum of $J''_k$")
a.set(xlabel="frequency f (Hz)", ylabel=r"loss compliance $J''\,G$", title="(b) common stress: loss compliances add",
      ylim=(1e-4, 1e3))
a.legend(loc="upper right", fontsize=7)

a = ax[1, 0]
for k, (lab, v) in enumerate(est.items()):
    a.plot(x * 100, v.real / 1e9, color=PAL[k], ls=("-", "-", "--", "--")[k], label=lab)
a.set(xlabel="volume fraction of the elastic phase (%)", ylabel=r"storage shear modulus $G'$ (GPa)",
      title=f"(c) olivine + elastic garnet-like phase, {f0} Hz")
a.legend(loc="upper left", fontsize=7)
b = a.inset_axes([0.58, 0.1, 0.38, 0.38])
for k, (lab, v) in enumerate(est.items()):
    b.plot(x * 100, gsmq.Qinv_of(v), color=PAL[k], ls=("-", "-", "--", "--")[k], lw=1.2)
b.set_xlabel("fraction (%)", fontsize=7); b.set_ylabel(r"$Q^{-1}$", fontsize=7); b.tick_params(labelsize=6)

a = ax[1, 1]
for k, (lab, v) in enumerate(spec.items()):
    a.loglog(f, gsmq.Qinv_of(v), color=PAL[k], ls=("-", "-", "--", "--")[k], label=lab)
a.loglog(f, ol.Qinv(w), color=INK2, lw=0.9, ls=":", label="pure olivine")
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$", title="(d) 30% elastic phase: aggregate $Q^{-1}(f)$")
a.legend(loc="upper right", fontsize=7)
fig.suptitle("Mixing mechanisms and phases with complex moduli (gsmq.mixing)", fontsize=10)
fig.tight_layout()
save(fig, "37_mixing_and_homogenisation")
