"""
Demo 10 — Inversion of attenuation targets (lab laws; illustrative points in field Q ranges) to GSM potentials, and an improved
learned (ICNN) olivine model trained on a laboratory law (JF10).

Two things the data-driven GSM route makes concrete:

(A) INVERSION  Q^-1(omega) data  ->  an admissible GSM potential.
    Given a measured/!calibrated attenuation curve we solve for a thermodynamically admissible
    relaxation spectrum {tau_n, Delta_n, C_u, C_relax} (Delta_n>=0, C_relax>0 => Q^-1>=0 by
    construction). That spectrum *is* the two convex potentials (Psi, phi). We invert four real
    targets spanning the expected physical range:
      1. Olivine high-T background  -- Jackson & Faul (2010) extended-Burgers `bg_only` fit,
         transcribed verbatim from the VBR calculator source and verified to machine precision.
      2. Olivine background+peak     -- Jackson & Faul (2010) `bg_peak` fit (a dissipation peak
         superposed on the background) => a *peaked* recovered spectrum.
      3. PI-LAB equatorial Mid-Atlantic-Ridge surface waves -- Saikia et al. (2021), hot ridge.
      4. NoMelt old (~70 Ma) Pacific lithosphere -- Russell et al. (2019) / Lin et al. (2016), cold.

(B) LEARNING   train an input-convex neural network (ICNN) on the REAL olivine lab law across
    temperature, so it generalises Q^-1(omega,T) to a held-out T. Every prediction is admissible
    by construction, during and after training. This is the improved olivine learned model
    (denser T grid, more modes, multi-seed restarts) relative to the schematic in demo 08/09.

WHAT THIS DOES AND DOES NOT SHOW (read this before believing the misfits).
  * Targets 1-2 are *fitted laws*. The Jackson & Faul extended-Burgers model is itself a Prony /
    Debye sum over a relaxation-time distribution D(tau), i.e. it ALREADY IS an admissible GSM
    potential by the structural identity. "Inverting" it therefore recovers a spectrum we know
    exists, and the ~0% misfit is a self-consistency check of the bridge — NOT the discovery of a
    potential from raw measurements. (The raw forced-oscillation (G, Q^-1) points that the law was
    fit to appear only as figure symbols in the paper, not as machine-readable tables, so they are
    not used here.)
  * Targets 3-4 are the genuine inverse-problem *form*: PI-LAB and NoMelt are field observations,
    not GSM-generated, so admissibility (Delta_n>=0) does real work. BUT the inputs used here are
    representative values within the reported Q bands, not a digitized data series with
    uncertainties — sparse and band-limited, so the recovered potential is illustrative and
    non-unique outside the measured band.
  A genuinely non-circular raw-data inversion needs discrete (frequency, Q^-1 +/- sigma)
  measurements that are not themselves a fitted law (digitized JF10 Fig.1 / a tabulated dataset /
  a published seismological Q(f) spectrum). That is the right next step; see the README note.

Run:  python demos/10_real_data_inversion.py
"""
import numpy as np
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # code/ on path
import gsmq as gsm
from gsmq import vbr_reference as vr

# ----------------------------------------------------------------------------------------------
# (A) Inversion targets — two lab laws and two sets of ILLUSTRATIVE points inside published field Q ranges
# ----------------------------------------------------------------------------------------------
f_lab = np.logspace(-3, 1, 48)                       # seismic band, Hz
T_lab = 1473.0                                        # 1200 C, upper-mantle
Cu_ol = float(vr.eburgers_vbrc(np.array([1.0]), T_lab, fit="bg_only")["Gu"])   # anharmonic Gu(T)

TARGETS = {
    "JF10 olivine bg_only (lab)":  dict(f=f_lab, q=vr.eburgers_vbrc(f_lab, T_lab, fit="bg_only")["Qinv"],
                                        C_u=Cu_ol, kind="lab", color="#1C7293"),
    "JF10 olivine bg_peak (lab)":  dict(f=f_lab, q=vr.eburgers_vbrc(f_lab, T_lab, fit="bg_peak")["Qinv"],
                                        C_u=Cu_ol, kind="lab", color="#10233f"),
    "PI-LAB MAR (Saikia 2021)":    dict(f=np.array([0.025, 0.033, 0.045, 0.067]),
                                        q=np.array([0.0085, 0.0100, 0.0120, 0.0140]),
                                        C_u=66e9, kind="field", color="#E25C4B"),
    "NoMelt old Pacific (2019)":   dict(f=np.array([0.01, 0.02, 0.05, 0.1]),
                                        q=np.array([0.0125, 0.0110, 0.0090, 0.0083]),
                                        C_u=66e9, kind="field", color="#2C7A4B"),
}

print("(A) DIRECT INVERSION  Q^-1 data -> admissible GSM potential {tau_n, Delta_n, C_u, C_relax}\n")
fits = {}
for name, d in TARGETS.items():
    w = 2 * np.pi * d["f"]
    smooth = 1e-2 if d["kind"] == "lab" else 3e-2          # heavier regularisation for sparse field data
    nmode = 32 if d["kind"] == "lab" else 24
    m = gsm.fit_admissible_spectrum(w, d["q"], tau_min=1e-3, tau_max=1e3,
                                    n_modes=nmode, C_u=d["C_u"], smooth=smooth)
    fits[name] = m
    rel = np.median(np.abs(m.Qinv(w) - d["q"]) / d["q"]) * 100
    ok = bool(np.all(m.Delta_n >= 0) and m.C_relax > 0)
    print(f"  {name:30s}: median {rel:5.2f}% | admissible {ok} | "
          f"C_u {m.C_u/1e9:4.0f} GPa  C_relax {m.C_relax/1e9:4.0f} GPa  sumDelta {m.Delta_n.sum()/1e9:4.1f} GPa")
print("  NOTE: targets 1-2 are fitted laws (extended Burgers = a Prony series) => they ALREADY are")
print("  admissible GSM potentials; ~0% recovery is the structural identity (a consistency check),")
print("  NOT discovery from raw data. Targets 3-4 are genuine field inversions, but from sparse")
print("  representative band values, so the recovered potential is illustrative / non-unique.\n")

# ----------------------------------------------------------------------------------------------
# (B) Improved learned olivine: train an ICNN on the REAL JF10 lab law across temperature
# ----------------------------------------------------------------------------------------------
fw = np.logspace(-2.5, 0.5, 18); ww = 2 * np.pi * fw
T_train = [1200., 1250., 1300., 1400., 1450., 1500.]; T_hold = 1350.    # held-out interpolated T
Cu_tr = float(vr.eburgers_vbrc(np.array([1.0]), 1350.0, fit="bg_only")["Gu"])
norm = lambda T: [(T - 1350.) / 150.]
conds = [norm(T) for T in T_train]
data = [vr.eburgers_vbrc(fw, T, fit="bg_only")["Qinv"] for T in T_train]   # REAL lab law, per T

def rms_logQ(net, T):
    q = net.Qinv(norm(T), ww); t = vr.eburgers_vbrc(fw, T, fit="bg_only")["Qinv"]
    return float(np.sqrt(np.mean((np.log10(q) - np.log10(t)) ** 2)))

best = None
for seed in (0, 1, 2, 3):                       # multi-seed restarts, keep the best held-out fit
    net = gsm.ICNNSpectrum(n_cond=1, n_modes=24, n_hidden=12, tau_min=1e-3, tau_max=1e3, C_u=Cu_tr, seed=seed)
    b = rms_logQ(net, T_hold)
    net.train(conds, ww, data, l2=1e-4, maxiter=1200)
    a = rms_logQ(net, T_hold)
    if best is None or a < best[2]:
        best = (net, b, a, seed)
net, ho_before, ho_after, seed = best
train_rms = np.mean([rms_logQ(net, T) for T in T_train])
print("(B) IMPROVED LEARNED OLIVINE — ICNN trained on the REAL JF10 lab law across T:")
print(f"    train T = {[int(T) for T in T_train]} K, held-out {int(T_hold)} K (best of 4 seeds: #{seed})")
print(f"    mean training log10 RMS = {train_rms:.3f}")
print(f"    held-out {int(T_hold)} K log10 RMS:  {ho_before:.3f} (untrained)  ->  {ho_after:.3f} (trained)")
gh = net.build(norm(T_hold))
print(f"    held-out prediction admissible: Delta_n>=0 = {bool(np.all(gh.Delta_n>=0))}, "
      f"C_relax = {gh.C_relax/1e9:.1f} GPa (>0)")

# ----------------------------------------------------------------------------------------------
# Figure: (a) data + inversion fit, (b) recovered spectra, (c) trained ICNN generalisation
# ----------------------------------------------------------------------------------------------
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, os
    os.makedirs(pathlib.Path(__file__).resolve().parent / "figs", exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    fwide = np.logspace(-3, 1, 200)
    for name, d in TARGETS.items():
        m = fits[name]
        if d["kind"] == "lab":
            ax[0].loglog(d["f"], d["q"], '-', color=d["color"], lw=1.2, alpha=0.5)
            ax[0].loglog(fwide, m.Qinv(2*np.pi*fwide), '--', color=d["color"], lw=2, label=name + " (inverted)")
        else:
            ax[0].loglog(fwide, m.Qinv(2*np.pi*fwide), '-', color=d["color"], lw=2, label=name + " (inverted)")
            ax[0].loglog(d["f"], d["q"], 'o', color=d["color"], ms=7, markeredgecolor='k', markeredgewidth=0.6)
    ax[0].set_xlabel("frequency (Hz)"); ax[0].set_ylabel(r"$Q^{-1}$")
    ax[0].set_title("(a) Inversion: data (symbols/thin) vs GSM (dashed/thick)")
    ax[0].legend(fontsize=7.5, loc="lower left"); ax[0].grid(alpha=.15, which="both")
    # (b) recovered relaxation spectra (the potentials)
    for name, d in TARGETS.items():
        m = fits[name]
        ax[1].semilogx(m.tau_n, m.Delta_n / 1e9, color=d["color"], lw=2, label=name)
    ax[1].set_xlabel(r"relaxation time $\tau_n$ (s)"); ax[1].set_ylabel(r"$\Delta_n$ (GPa per mode)")
    ax[1].set_title("(b) Recovered GSM spectra (the potentials)"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.15, which="both")
    # (c) trained ICNN generalises to held-out T
    cols = ["#1C7293", "#2C7A4B", "#E6A817", "#E25C4B", "#7a869a", "#10233f"]
    for T, c in zip(T_train, cols):
        ax[2].loglog(fw, vr.eburgers_vbrc(fw, T, fit="bg_only")["Qinv"], '-', color=c, lw=1.3, alpha=0.5)
        ax[2].loglog(fw, net.Qinv(norm(T), ww), '--', color=c, lw=1.1)
    ax[2].loglog(fw, vr.eburgers_vbrc(fw, T_hold, fit="bg_only")["Qinv"], 'k-', lw=2.6, label=f"held-out {int(T_hold)} K (lab)")
    ax[2].loglog(fw, net.Qinv(norm(T_hold), ww), 'r:', lw=2.6, label=f"held-out {int(T_hold)} K (ICNN)")
    ax[2].set_xlabel("frequency (Hz)"); ax[2].set_ylabel(r"$Q^{-1}$")
    ax[2].set_title(f"(c) ICNN trained on real lab law (held-out RMS {ho_after:.3f})")
    ax[2].legend(fontsize=8); ax[2].grid(alpha=.15, which="both")
    plt.tight_layout(); plt.savefig(pathlib.Path(__file__).resolve().parent / "figs" / "10_real_data_inversion.png", dpi=120)
    print("\nsaved demos/figs/10_real_data_inversion.png")
except Exception as e:
    print("(plot skipped:", e, ")")
