"""
forward_from_inverted.py — what you CAN and CANNOT forward-model from a form-inverted spectrum.

The form inversion returns {tau_n, Delta_n, C_u} = a complete LINEAR GSM at ONE (unknown) state.
This script shows, concretely:
  (1) it is a full GSM potential (SPD K, H, B, C_u) -> any LINEAR forward calc at that state:
      complex modulus, Q^-1, creep, stress relaxation, and ARBITRARY STRAIN HISTORIES (time domain).
  (2) STRAIN forcing: yes -- drive it with a step (relaxation) and a cycle (hysteresis).
  (3) TEMPERATURE forcing: NOT contained in a single inversion. The spectrum is at one T; to move
      in T you must SUPPLY an Arrhenius E_a (assumption) or form-invert at several T and fit the
      shift. We show the assumed-E_a slide and label it as an assumption.
  (4) STATE EVOLUTION / nonlinearity: NOT in the linear object (Q^-1 is amplitude-
      independent by construction). That is the nonlinear/bipotential branch; the inverted linear
      spectrum is its small-strain limit.

Run (from the repository root):  python demos/11_forward_from_inverted.py
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gsmq as gsm
from gsmq import vbr_reference as vr
from gsmq.scaling import arrhenius_shift

# ---- form inversion: a real olivine loss curve -> a full GSM potential at one state ----
f = np.logspace(-3, 1, 40); w = 2 * np.pi * f
Cu = float(vr.eburgers_vbrc(np.array([1.0]), 1473.0, fit="bg_only")["Gu"])
Qdat = vr.eburgers_vbrc(f, 1473.0, fit="bg_only")["Qinv"]
m = gsm.fit_admissible_spectrum(w, Qdat, tau_min=1e-3, tau_max=1e3, n_modes=20, C_u=Cu, smooth=1e-2)

print("(1) Recovered object IS a full linear GSM potential (K, H, B, C_u):")
print(f"    K, H SPD: {gsm.is_spd(m.K)}, {gsm.is_spd(m.H)} | C_u {m.C_u/1e9:.1f} GPa  C_relax {m.C_relax/1e9:.1f} GPa")
print(f"    sum-rule  sum(Delta_n) = {m.Delta_n.sum()/1e9:.2f} GPa = C_u - C_relax = {(m.C_u-m.C_relax)/1e9:.2f} GPa")

# ---- (2) STRAIN forcing: arbitrary strain history through the time-domain ODE ----
eps0 = 1e-5
# (a) stress relaxation: step strain held constant -> sigma decays C_u*eps0 -> C_relax*eps0
tr = np.linspace(0.0, 5e3, 400)
sig_relax, _ = m.time_domain_response(tr, lambda t: eps0)     # full GSM time-domain ODE -> (sigma, alpha)
print("\n(2a) STRAIN forcing — stress relaxation (step strain):")
print(f"     sigma(0+)/eps0 = {sig_relax[1]/eps0/1e9:5.1f} GPa (->C_u {m.C_u/1e9:.0f});  "
      f"sigma(inf)/eps0 = {sig_relax[-1]/eps0/1e9:5.1f} GPa (->C_relax {m.C_relax/1e9:.0f})  ==> YES, full creep/relax response")
# (b) steady cyclic strain -> hysteresis loop; loop area per cycle = pi M'' eps0^2 = dissipation
w0 = 2 * np.pi * 0.1
Mp = float(m.M_prime(np.array([w0]))[0]); Mpp = float(m.M_double_prime(np.array([w0]))[0])
th = np.linspace(0, 2 * np.pi, 200); eps = eps0 * np.sin(th); sig = eps0 * (Mp * np.sin(th) + Mpp * np.cos(th))
loop_area = np.pi * Mpp * eps0 ** 2
print(f"(2b) STRAIN forcing — cyclic hysteresis at 0.1 Hz: loop area = {loop_area:.3e} J/m^3 "
      f"= pi M'' eps0^2; Q^-1 = M''/M' = {Mpp/Mp:.4f}  (amplitude-INDEPENDENT: linear)")

# ---- (3) TEMPERATURE forcing: requires an assumed Arrhenius E_a (NOT in the inversion) ----
Ea_R = 303e3 / 8.314        # ASSUMED activation energy (JF10); the inversion does not provide this
print("\n(3) TEMPERATURE forcing needs an ASSUMED scaling (E_a not recoverable from one curve):")
for T in (1373.0, 1473.0, 1573.0):
    s = arrhenius_shift(T, 1473.0, Ea_R)                      # slide the recovered band by Arrhenius
    q1 = float(m.Qinv(np.array([2 * np.pi * 1.0]), tau_scale=s)[0])
    print(f"     T={T:.0f} K (assumed E_a=303 kJ/mol): Q^-1(1 Hz) = {q1:.4f}")
print("     -- to get E_a FROM data instead of assuming it, form-invert at several T and fit the shift.")

# ---- (4) state evolution / nonlinearity is the NONLINEAR branch ----
# At FIXED bias the nonlinear dislocation model's Q^-1 barely depends on amplitude (the nonlinearity is in
# the harmonics); Q^-1 depends on the BIAS through the steady back stress. (The v1 statement 'Q^-1 grows
# with amplitude' raised the bias with the amplitude and is retracted.)
dm = gsm.DislocationCreep(T=1473.0, d=1e-3, large_grain=True)
r_lo = dm.forced_oscillation_full(1e-3, 0.5e6, 20e6, ncyc=30, ppc=300)
r_hi = dm.forced_oscillation_full(1e-3, 15e6, 20e6, ncyc=30, ppc=300)
q_b5 = dm.forced_oscillation_full(1e-3, 0.5e6, 5e6, ncyc=30, ppc=300)["Qinv"]
print("\n(4) state evolution = the NONLINEAR (bipotential) branch:")
print(f"     fixed bias 20 MPa: Q^-1 = {r_lo['Qinv']:.3e} (0.5 MPa) vs {r_hi['Qinv']:.3e} (15 MPa); "
      f"THD {r_lo['THD']:.1e} -> {r_hi['THD']:.1e}")
print(f"     bias 5 vs 20 MPa (0.5 MPa amplitude): Q^-1 = {q_b5:.3e} vs {r_lo['Qinv']:.3e}  (the back stress state sets Q)")
print("     A form-inverted LINEAR spectrum is one state's small-amplitude (tangent) limit; it cannot evolve.")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, os
    os.makedirs(pathlib.Path(__file__).resolve().parent / "figs", exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(tr, sig_relax / eps0 / 1e9, color="#1C7293", lw=2)
    ax[0].axhline(m.C_u / 1e9, ls=":", color="k"); ax[0].axhline(m.C_relax / 1e9, ls="--", color="#7a869a")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel(r"$\sigma/\varepsilon_0$ (GPa)")
    ax[0].set_title("(a) Strain forcing: stress relaxation"); ax[0].grid(alpha=.15)
    ax[1].plot(eps * 1e6, sig / 1e6, color="#E25C4B", lw=2)
    ax[1].set_xlabel(r"strain $\varepsilon$ ($\times10^{-6}$)"); ax[1].set_ylabel(r"stress $\sigma$ (MPa)")
    ax[1].set_title("(b) Strain forcing: hysteresis (0.1 Hz)"); ax[1].grid(alpha=.15)
    fw = np.logspace(-3, 1, 200)
    for T, c in zip((1373., 1473., 1573.), ("#10233f", "#1C7293", "#E25C4B")):
        ax[2].loglog(fw, m.Qinv(2 * np.pi * fw, tau_scale=arrhenius_shift(T, 1473., Ea_R)), color=c, lw=2, label=f"{T:.0f} K")
    ax[2].set_xlabel("frequency (Hz)"); ax[2].set_ylabel(r"$Q^{-1}$")
    ax[2].set_title("(c) T forcing (assumed $E_a$)"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.15, which="both")
    plt.tight_layout(); plt.savefig(pathlib.Path(__file__).resolve().parent / "figs" / "forward_from_inverted.png", dpi=120)
    print("\nsaved demos/figs/forward_from_inverted.png")
except Exception as e:
    print("(plot skipped:", e, ")")
