"""
Demo 06. Pre-melting peak and the effect of water: the last two VBRc-consistent spectral methods.

Run:  python demos/06_premelt_water.py (from the repository root)
Shows: (a) the Yamauchi-Takei (2016) near-solidus dissipation peak growing in amplitude toward the
solidus (T_n = T/T_solidus -> 1) through the GSM Gibbs dual, and (b) the effect of water (hydration),
which enters anelasticity through the diffusion-creep viscosity as a shift of the Maxwell time tau_m
that slides the whole spectrum in frequency without changing the peak height. The peak sits at the
normalised period p = 1/(omega tau_m) = tau_pp, i.e. f_pp = 1/(2 pi tau_pp tau_m); we evaluate Q^-1 there
so the anelastic peak is isolated from the low-frequency steady-flow (Maxwell) upturn.
Together with demo 03 these close the VBRc anelastic-method coverage (xfit_premelt + water).
"""
import numpy as np
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from gsmq import vbr_bridge as vb
from gsmq import water_shift, arrhenius_shift

Gu, tau_m, tau_pp = 66e9, 1.0e3, 6e-5            # unrelaxed modulus, Maxwell time, peak position
f_pp = 1.0 / (2 * np.pi * tau_pp * tau_m)        # pre-melting peak frequency at the reference state
f = np.logspace(-4, 2, 200); w = 2 * np.pi * f

# (a) Pre-melting peak (YT16 xfit_premelt): amplitude grows toward the solidus
print(f"PRE-MELTING (Yamauchi-Takei 2016): peak at f_pp = {f_pp:.2f} Hz grows as T_n -> 1")
for Tn in (0.85, 0.93, 0.97, 1.00):
    Ap, sp = vb.premelt_ApSigp(np.array([Tn]))
    Qpk = vb.Qinv_from_Jstar(vb.premelt_Jstar(np.array([2 * np.pi * f_pp]), Gu, tau_m, Tn))[0]
    print(f"  T_n={Tn:.2f}:  A_p={float(np.ravel(Ap)[0]):.3f}, sig_p={float(np.ravel(sp)[0]):.2f}"
          f"  ->  Q^-1(f_pp) = {Qpk:.4f}")
print("  (A_p saturates at 0.03 for T_n>=0.96; published-formula Q^-1>0 everywhere:",
      bool(np.all(vb.premelt_Jstar(w, Gu, tau_m, 1.0).imag <= 0)), ")")

# (a') The published formula is not an exact KK pair; the closest ADMISSIBLE GSM (causal, passive, with
# creep and relaxation) reproduces it at the peak to ~2% (vbr_bridge.premelt_gsm; SI of Paper 1).
for Tn in (0.93, 1.00):
    wpk = np.array([2 * np.pi * f_pp])
    q_pub = vb.Qinv_from_Jstar(vb.premelt_Jstar(wpk, Gu, tau_m, Tn))[0]
    q_gsm = vb.premelt_gsm(Gu, tau_m, Tn).Qinv(wpk)[0]
    print(f"  T_n={Tn:.2f}: admissible GSM Q^-1(f_pp) = {q_gsm:.4f} vs published {q_pub:.4f}")

# (b) Water: hydration lowers diffusion-creep viscosity -> shorter tau_m -> spectrum slides
print("\nWATER (T_n=0.95): tau_m(C_OH)=tau_m,ref*water_shift; water slides the peak in frequency")
for C_OH in (10.0, 50.0, 200.0, 1000.0):                 # ppm H/Si
    aW = water_shift(C_OH)                                 # (C_OH/C_OH_ref)^(-r), ref 50 ppm
    tm = tau_m * aW
    fpp = 1.0 / (2 * np.pi * tau_pp * tm)
    Qpk = vb.Qinv_from_Jstar(vb.premelt_Jstar(np.array([2 * np.pi * fpp]), Gu, tm, 0.95))[0]
    print(f"  C_OH={C_OH:6.0f} ppm:  a_W={aW:5.2f}  ->  peak at f = {fpp:8.3f} Hz,  Q^-1 = {Qpk:.4f}")
print("  (peak height ~constant, frequency shifts by the water factor: a factor-100 in C_OH -> "
      "factor-100 in f_pp, r=1)")

# (c) Temperature and water shifts compose multiplicatively on the same Maxwell time (time-temperature-water superposition)
aWT = water_shift(200.0) * arrhenius_shift(1473.0)
print(f"\nComposed shift a_W(200 ppm)*a_T(1473 K) = {aWT:.3f}  (the shifts multiply tau_m; VBRc-consistent)")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import os
    os.makedirs(pathlib.Path(__file__).resolve().parent / "figs", exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for Tn in (0.85, 0.93, 0.97, 1.00):
        ax[0].loglog(f, vb.Qinv_from_Jstar(vb.premelt_Jstar(w, Gu, tau_m, Tn)), lw=2, label=f"$T_n$={Tn:.2f}")
    ax[0].axvline(f_pp, ls=":", c="grey", lw=1); ax[0].set_ylim(1e-2, 2)
    ax[0].set_xlabel("frequency (Hz)"); ax[0].set_ylabel(r"$Q^{-1}$")
    ax[0].set_title("Pre-melting peak grows toward solidus"); ax[0].legend(fontsize=8)
    for C_OH in (10.0, 50.0, 200.0, 1000.0):
        tm = tau_m * water_shift(C_OH)
        ax[1].loglog(f, vb.Qinv_from_Jstar(vb.premelt_Jstar(w, Gu, tm, 0.95)), lw=2, label=f"{C_OH:.0f} ppm")
    ax[1].set_ylim(1e-2, 2); ax[1].set_xlabel("frequency (Hz)"); ax[1].set_ylabel(r"$Q^{-1}$")
    ax[1].set_title("Water slides the spectrum ($T_n$=0.95)"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(pathlib.Path(__file__).resolve().parent / "figs" / "06_premelt_water.png", dpi=120)
    print("\nsaved demos/figs/06_premelt_water.png")
except Exception as e:
    print("(plot skipped:", e, ")")
