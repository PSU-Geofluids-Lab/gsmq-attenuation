"""
Demo 08 — Learned (neural-network) GSM potentials: the data-driven alternative to analytic forms.

Run (from the repository root):  python demos/08_learned_potential.py
Shows: the GSM forward map does not require an analytic potential (Andrade, Burgers, ...). (a) a
relaxation spectrum LEARNED from data reproduces a target Q^-1(omega) curve to high accuracy while
remaining thermodynamically admissible by construction (Delta_n>=0, C_relax>0 => Q^-1>=0); and (b)
an input-convex neural network (ICNN) maps an external condition (T, melt, ...) to an admissible GSM
-- so a trained network can stand in for the analytic rheology, with admissibility guaranteed for
ANY weights. This realises the paper's data-driven-learning route (input-convex NNs preserve the
second law); the forward map stays analytic and differentiable in its parameters.
"""
import numpy as np
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gsmq as gsm

f = np.logspace(-3, 1, 60); w = 2 * np.pi * f

# (a) Learn a spectrum from a target Q^-1 curve (broadband olivine, JF10) -----------
ol = gsm.OlivineJF10(T=1400.0, P=3e9, d=5e-3)
target = ol.Qinv(w)
learned = gsm.fit_admissible_spectrum(w, target, tau_min=1e-3, tau_max=1e3, n_modes=40, C_u=ol.C_u)
q_learned = learned.Qinv(w)
print("LEARNED POTENTIAL fit to a broadband-olivine target Q^-1(omega):")
print(f"  RMS(ln Q^-1) misfit = {learned.fit_cost:.4f}; median rel error = "
      f"{np.median(np.abs(q_learned - target) / target) * 100:.2f}%")
print(f"  admissible by construction: all Delta_n >= 0 = {bool(np.all(learned.Delta_n >= 0))}, "
      f"C_relax = {learned.C_relax / 1e9:.1f} GPa (>0), all Q^-1 > 0 = {bool(np.all(q_learned > 0))}")
print(f"  recovered total relaxation strength sum Delta = {learned.Delta_n.sum()/1e9:.1f} GPa: only the "
      f"in-band part is constrained (outside the band the spectrum is the regulariser's; Paper 1, Fig. 3)")

# (b) An ICNN maps a condition -> an admissible GSM (the trained-network stand-in) --------------
net = gsm.ICNNSpectrum(n_cond=1, n_modes=32, C_u=8e10, seed=1)
print("\nICNN(condition) -> GSM: admissible for ANY weights / condition (the second law is built in):")
for xc in (0.0, 0.5, 1.0):
    g = net.build([xc]); q = net.Qinv([xc], w)
    print(f"  condition x={xc:.1f}:  C_relax={g.C_relax/1e9:.1f} GPa, sum Delta={g.Delta_n.sum()/1e9:.1f} GPa, "
          f"Q^-1>0 everywhere: {bool(np.all(q > 0))}")
print("  (Delta_n = C_u*sigmoid(.)*softmax(.) => Delta_n>=0 and sum<C_u, so M''>=0 and M'>0 always)")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import os
    os.makedirs(pathlib.Path(__file__).resolve().parent / "figs", exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].loglog(f, target, 'k-', lw=2.4, label="target (olivine, JF10)")
    ax[0].loglog(f, q_learned, '--', color="#E25C4B", lw=2, label="learned spectrum")
    ax[0].set_xlabel("frequency (Hz)"); ax[0].set_ylabel(r"$Q^{-1}$")
    ax[0].set_title("(a) Learned potential reproduces target"); ax[0].legend(fontsize=8)
    ax[1].semilogx(learned.tau_n, learned.Delta_n / 1e9, 'o-', ms=3, color="#1C7293")
    ax[1].set_xlabel(r"relaxation time $\tau_n$ (s)"); ax[1].set_ylabel(r"$\Delta_n$ (GPa)")
    ax[1].set_title("(b) Learned admissible spectrum ($\\Delta_n\\geq0$)")
    plt.tight_layout(); plt.savefig(pathlib.Path(__file__).resolve().parent / "figs" / "08_learned_potential.png", dpi=120)
    print("\nsaved demos/figs/08_learned_potential.png")
except Exception as e:
    print("(plot skipped:", e, ")")
