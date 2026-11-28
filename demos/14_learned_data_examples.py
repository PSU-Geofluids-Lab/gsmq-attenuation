"""
Learned GSM potentials fit to ILLUSTRATIVE points inside three published oceanic-mantle Q ranges.

Each is an independent published observation of shear attenuation over a frequency band; we learn an
admissible GSM relaxation spectrum (Delta_n>=0, C_relax>0 => Q^-1>=0 by construction) that reproduces
each. The three span the expected physical range — hot ridge (high Q^-1) to old, cold Pacific (low):

  1. PI-LAB equatorial Mid-Atlantic Ridge surface waves  -- Saikia et al. (2021), G3
        Q_S^-1 ~ 0.008-0.015 over f = 0.025-0.067 Hz
  2. Mid-ocean-ridge axis teleseismic body waves          -- Eilon & Abers (2017), Sci. Adv.
        Q_S = 22-37 (Q^-1 ~ 0.027-0.045) over f = 0.05-1 Hz
  3. NoMelt old (~70 Ma) Pacific lithosphere, surface waves -- Lin et al. (2016) / Russell & Dalton (2022)
        Q_S ~ 80-120 (Q^-1 ~ 0.008-0.013) over f = 0.01-0.1 Hz

HONEST CAVEAT: the studies report Q ranges/bands, not fully digitised Q^-1(f) curves; the points used
here are representative values within each reported range. The fit is a proof-of-concept of the
data-driven workflow (sparse, band-limited data => the spectrum is regularised, non-unique outside
the measured band). Run (from the repository root):  python demos/14_learned_data_examples.py
"""
import numpy as np
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gsmq as gsm

Cu = gsm.OlivineJF10(T=1400.0, P=3e9, d=5e-3).C_u    # shared unrelaxed-modulus scale

DATASETS = {
    "PI-LAB MAR (Saikia 2021)":      (np.array([0.025, 0.033, 0.045, 0.067]),
                                      np.array([0.0085, 0.0100, 0.0120, 0.0140]), "#1C7293"),
    "Ridge body wave (Eilon-Abers 2017)": (np.array([0.05, 0.1, 0.3, 1.0]),
                                      np.array([0.0450, 0.0400, 0.0330, 0.0270]), "#E25C4B"),
    "NoMelt old Pacific (Lin 2016)": (np.array([0.01, 0.02, 0.05, 0.1]),
                                      np.array([0.0125, 0.0110, 0.0090, 0.0083]), "#2C7A4B"),
}

print("LEARNED GSM SPECTRA FIT TO ILLUSTRATIVE POINTS IN PUBLISHED Q RANGES (not digitised data):\n")
fits = {}
for name, (f_obs, q_obs, _) in DATASETS.items():
    m = gsm.fit_admissible_spectrum(2*np.pi*f_obs, q_obs, tau_min=1e-2, tau_max=1e3,
                                    n_modes=24, C_u=Cu, smooth=3e-2)
    qf = m.Qinv(2*np.pi*f_obs)
    fits[name] = m
    rel = np.median(np.abs(qf - q_obs) / q_obs) * 100
    print(f"  {name:38s}: median rel err {rel:4.1f}% | Delta_n>=0 {bool(np.all(m.Delta_n>=0))} | "
          f"C_relax {m.C_relax/1e9:.0f} GPa | sumDelta {m.Delta_n.sum()/1e9:.1f} GPa")
print("\n  => one admissible GSM potential class fits hot-ridge, equatorial-MAR, and old-Pacific Q,")
print("     spanning Q^-1 ~ 0.008 (cold) to 0.045 (hot) — the learned spectrum carries the contrast.")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import os
    os.makedirs(pathlib.Path(__file__).resolve().parent / "figs", exist_ok=True)
    fw = np.logspace(-2.2, 0.2, 200)
    plt.figure(figsize=(7.2, 4.6))
    for name, (f_obs, q_obs, c) in DATASETS.items():
        plt.loglog(fw, fits[name].Qinv(2*np.pi*fw), '-', color=c, lw=2, label=name + " — learned")
        plt.loglog(f_obs, q_obs, 'o', color=c, ms=8, markeredgecolor='k', markeredgewidth=0.6)
    plt.xlabel("frequency (Hz)"); plt.ylabel(r"$Q_S^{-1}$")
    plt.title("Learned GSM spectra: illustrative points in published Q ranges")
    plt.legend(fontsize=8.5, loc="upper right"); plt.grid(alpha=0.15, which="both")
    plt.tight_layout(); plt.savefig(pathlib.Path(__file__).resolve().parent / "figs" / "learned_data_examples.png", dpi=120)
    print("\nsaved demos/figs/learned_data_examples.png")
except Exception as e:
    print("(plot skipped:", e, ")")
