"""
Demo 15 -- The classical finite GSMs: Maxwell, Kelvin-Voigt, standard linear solid, Burgers.

Run (from the repository root):  python demos/15_classical_models.py
Shows, for each model, the four read-outs of ONE pair of potentials (creep J(t), relaxation G(t), Q^-1(f),
storage M'(f)), computed by the GSM route (normal modes of K v = lambda H v, Gibbs dual for creep) and
compared with the published closed forms (Tobie et al. 2025, Fig. 2; Nowick & Berry 1972) as open
markers. Kelvin-Voigt has no instantaneous elasticity: it is built as the k1 -> infinity limit of the SLS.
The Burgers panel also shows its two normal modes and the second (transient) dissipation peak in viscosity
space that Tobie et al. (2025, p. 15) discuss. Figures: demos/figs/15_*.png, docs/figs/models/*.png.
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from _plotstyle import readout_figure, save, plt, PAL, INK2

t = np.logspace(3, 11, 160)
f = np.logspace(-11, -3, 160)
w = 2 * np.pi * f

mx = gsmq.MaxwellModel(60e9, 1e18)
kv = gsmq.KelvinVoigtModel(30e9, 1e16)
sls = gsmq.StandardLinearSolid(60e9, 30e9, 1e16)
bu = gsmq.BurgersModel(k_M=60e9, k_K=30e9, eta_M=1e18, eta_K=1e16)

def maxdev(a, b):
    return float(np.max(np.abs(np.asarray(a) / np.asarray(b) - 1)))

print("GSM route vs published closed form (max relative deviation over the plotted range):")
print(f"  Maxwell   J*: {maxdev(mx.compliance(w), mx.compliance_analytical(w)):.1e}  J(t): "
      f"{maxdev(mx.creep_function(t), mx.creep_analytical(t)):.1e}  (T25 eq. 18 M*: "
      f"{maxdev(mx.complex_modulus(w), mx.modulus_analytical(w)):.1e})")
print(f"  KV (SLS limit, k1 = 1e12 G) J*: {maxdev(kv.compliance(w), kv.compliance_analytical(w)):.1e}  "
      f"J(t): {maxdev(kv.creep_function(t), kv.creep_analytical(t)):.1e}")
print(f"  SLS       J*: {maxdev(sls.compliance(w), sls.compliance_analytical(w)):.1e}  G(t): "
      f"{maxdev(sls.relaxation_function(t), sls.relaxation_analytical(t)):.1e}; true peak Q^-1 = "
      f"{sls.Qinv_peak_analytical():.4f} (at w tau = 1: {sls.Qinv_at_omega_tau_unity():.4f})")
tau, D = bu.relaxation_spectrum_analytical()
print(f"  Burgers   J*: {maxdev(bu.compliance(w), bu.compliance_analytical(w)):.1e}  J(t): "
      f"{maxdev(bu.creep_function(t), bu.creep_analytical(t)):.1e}; modes tau = {tau[0]:.3e}, {tau[1]:.3e} s, "
      f"Delta = {D[0]/1e9:.2f}, {D[1]/1e9:.2f} GPa (sum = k_M = {D.sum()/1e9:.1f} GPa)")

cases = [
    ("maxwell", "Maxwell (G = 60 GPa, $\\eta$ = 1e18 Pa s)", mx, None),
    ("kelvin_voigt", "Kelvin-Voigt (G = 30 GPa, $\\eta$ = 1e16 Pa s), GSM = SLS limit $k_1=10^{12}G$", kv, 30e9),
    ("sls", "Standard linear solid ($k_1$ = 60, $k_2$ = 30 GPa, $\\eta$ = 1e16 Pa s)", sls, None),
    ("burgers", "Burgers ($k_M$ = 60, $k_K$ = 30 GPa, $\\eta_M$ = 1e18, $\\eta_K$ = 1e16 Pa s)", bu, None),
]
for key, title, m, GU in cases:
    s = dict(label=key.replace("_", "-"), model=m, pub_J=m.creep_analytical, pub_Jw=m.compliance_analytical)
    if hasattr(m, "relaxation_analytical") and key != "kelvin_voigt":
        s["pub_G"] = m.relaxation_analytical
    if GU:
        s["GU"] = GU
    fig, ax = readout_figure([s], t, f, title, every=8)
    save(fig, f"15_{key}", key)

# Burgers: spectrum + secondary dissipation peak in viscosity space (T25 Fig. 4 style)
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.3))
tr, dJ, eta = bu.retardation_spectrum()
ax[0].vlines(bu.tau_n, 0, bu.Delta_n / 1e9, color=PAL[0], lw=4, label=r"relaxation $\Delta_n$ (GPa)")
ax[0].vlines(tr * 1.12, 0, dJ * 60e9, color=PAL[1], lw=4, label=r"retardation $\delta J_n\,G_U$")
ax[0].set_xscale("log"); ax[0].set(xlabel=r"time constant $\tau$ (s)", ylabel="strength",
                                  title="(a) Burgers normal modes (2 relaxation, 1 retardation + flow)")
ax[0].legend(loc="upper right")
w0 = 2 * np.pi / (3.55 * 86400.0)
etas = np.logspace(12, 22, 300)
imG = [gsmq.BurgersModel(3.3e9, 3.3e9, e, 1e-3 * e).M_double_prime(np.array([w0]))[0] for e in etas]
imM = [gsmq.MaxwellModel(3.3e9, e).M_double_prime(np.array([w0]))[0] for e in etas]
ax[1].loglog(etas, np.array(imM) / 1e9, color=PAL[0], label="Maxwell")
ax[1].loglog(etas, np.array(imG) / 1e9, color=PAL[1], label=r"Burgers, $\eta_K = 10^{-3}\eta_M$ (illustrative)")
ax[1].set(xlabel=r"Maxwell viscosity $\eta_M$ (Pa s)", ylabel=r"$\mathrm{Im}\,G$ (GPa) at 3.55 d",
          title="(b) second peak = fast mode at $\\omega\\tau_{fast}\\approx1$", ylim=(1e-4, 5))
ax[1].legend(loc="lower center")
fig.tight_layout()
save(fig, "15_burgers_modes", "burgers_modes")
