"""
Demo 09 — Learned GSM, for real: (a) TRAIN an input-convex network across temperature so it
generalises Q^-1(omega, T) to an unseen T; (b) FIT a GSM potential to sparse band-limited Q points.

Run (from the repository root):  python demos/09_learned_trained.py
Shows:
 (a) an ICNN trained on olivine Q^-1(omega) curves at T = 1200, 1300, 1400, 1500 K interpolates to a
     held-out T = 1350 K — the learned rheology generalises across conditions, and every prediction is
     thermodynamically admissible (Delta_n>=0, C_relax>0) by construction during and after training.
 (b) a GSM relaxation spectrum learned from sparse band-limited points -- here ILLUSTRATIVE values inside
     the PI-LAB box of Saikia et al. (2021) (Q_S^-1 ~ 0.008-0.015, 0.025-0.067 Hz), not their data --
     reproducing them while staying admissible. (Sparse band-limited data =>
     the recovered spectrum is regularised and non-unique outside the measured band; that is expected.)

This is the data-driven route made concrete: (a) trains the network; (b) fits sparse points.
"""
import numpy as np
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gsmq as gsm

# ---------------- (a) TRAIN an ICNN across temperature ----------------
f = np.logspace(-2.5, 0.5, 16); w = 2 * np.pi * f
Cu = gsm.OlivineJF10(T=1300.0, P=3e9, d=5e-3).C_u
T_train = [1200., 1300., 1400., 1500.]; T_hold = 1350.
norm = lambda T: [(T - 1350.) / 150.]                       # condition normalisation
conds = [norm(T) for T in T_train]
data = [gsm.OlivineJF10(T=T, P=3e9, d=5e-3).Qinv(w) for T in T_train]     # training "observations" (here olivine model)

def rms_logQ(net, T):
    q = net.Qinv(norm(T), w); t = gsm.OlivineJF10(T=T, P=3e9, d=5e-3).Qinv(w)
    return float(np.sqrt(np.mean((np.log10(q) - np.log10(t))**2)))

net = gsm.ICNNSpectrum(n_cond=1, n_modes=18, n_hidden=8, tau_min=1e-3, tau_max=1e3, C_u=Cu, seed=1)
ho_before = rms_logQ(net, T_hold)
net.train(conds, w, data, maxiter=400)
ho_after = rms_logQ(net, T_hold)
print("(a) ICNN TRAINED across T = 1200,1300,1400,1500 K (held-out 1350 K):")
print(f"    training log10 misfit (mean over train T) = {np.mean([rms_logQ(net,T) for T in T_train]):.3f}")
print(f"    held-out 1350 K log10 RMS:  {ho_before:.3f} (untrained)  ->  {ho_after:.3f} (trained)  "
      f"= generalises to an unseen T")
gh = net.build(norm(T_hold))
print(f"    held-out prediction admissible: Delta_n>=0 = {bool(np.all(gh.Delta_n>=0))}, "
      f"C_relax = {gh.C_relax/1e9:.1f} GPa (>0)")

# ---------------- (b) FIT a GSM potential to sparse band-limited points ----------------
# ILLUSTRATIVE points inside the PI-LAB box (Saikia et al. 2021 report Q_S^-1 ~ 0.008-0.015 over
# ~0.025-0.067 Hz). These are NOT the published values: a flat level at the box centre with 10% scatter,
# to show the fitting step. Replace with the published Q(f) before any scientific use.
f_obs = np.array([0.025, 0.033, 0.045, 0.067])
Qinv_obs = 0.0115 * np.array([0.93, 1.06, 0.97, 1.04])
fit = gsm.fit_admissible_spectrum(2*np.pi*f_obs, Qinv_obs, tau_min=1e-1, tau_max=1e3,
                                  n_modes=24, C_u=Cu, smooth=3e-2)
q_at_obs = fit.Qinv(2*np.pi*f_obs)
print("\n(b) GSM spectrum learned from ILLUSTRATIVE points in the PI-LAB box (Saikia et al. 2021 range; not their data):")
print("    fit vs observed Q_S^-1: " + ", ".join(f"{qf:.4f}/{qo:.4f}" for qf, qo in zip(q_at_obs, Qinv_obs)))
print(f"    median rel error = {np.median(np.abs(q_at_obs-Qinv_obs)/Qinv_obs)*100:.1f}%; "
      f"admissible: Delta_n>=0 = {bool(np.all(fit.Delta_n>=0))}, C_relax = {fit.C_relax/1e9:.1f} GPa")
print("    (sparse band-limited data => spectrum regularised, non-unique outside 0.025-0.067 Hz)")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import os
    os.makedirs(pathlib.Path(__file__).resolve().parent / "figs", exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    cols = ["#10233f", "#1C7293", "#2C7A4B", "#E25C4B"]
    for T, c in zip(T_train, cols):
        ax[0].loglog(f, gsm.OlivineJF10(T=T, P=3e9, d=5e-3).Qinv(w), '-', color=c, lw=1.6, alpha=0.5,
                     label=f"{T:.0f} K (training)")
        ax[0].loglog(f, net.Qinv(norm(T), w), '--', color=c, lw=1.4)
    ax[0].loglog(f, gsm.OlivineJF10(T=T_hold, P=3e9, d=5e-3).Qinv(w), 'k-', lw=2.4, label="1350 K held out: JF10")
    ax[0].loglog(f, net.Qinv(norm(T_hold), w), 'r:', lw=2.4, label="1350 K held out: ICNN")
    ax[0].plot([], [], 'k-', lw=1.6, alpha=0.5, label="solid: OlivineJF10 target")
    ax[0].plot([], [], 'k--', lw=1.4, label="dashed: trained ICNN")
    ax[0].set_xlabel("frequency (Hz)"); ax[0].set_ylabel(r"$Q_S^{-1}$")
    ax[0].set_title("(a) ICNN trained at 4 temperatures, tested at 1350 K"); ax[0].legend(fontsize=7, ncol=2,
                                                                                        loc="lower left")
    fw = np.logspace(-2, 0, 100)
    ax[1].semilogx(fw, fit.Qinv(2*np.pi*fw), '-', color="#1C7293", lw=2, label="learned admissible spectrum")
    ax[1].semilogx(f_obs, Qinv_obs, 'ko', ms=7, label="illustrative points (PI-LAB range, not data)")
    ax[1].set_xlabel("frequency (Hz)"); ax[1].set_ylabel(r"$Q_S^{-1}$")
    ax[1].set_title("(b) spectrum fitted to four band-limited points"); ax[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.savefig(pathlib.Path(__file__).resolve().parent / "figs" / "09_learned_trained.png", dpi=120)
    print("\nsaved demos/figs/09_learned_trained.png")
except Exception as e:
    print("(plot skipped:", e, ")")
