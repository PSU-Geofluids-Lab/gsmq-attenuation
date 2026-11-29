"""
Demo 01. Quick start: one GSM, three response functions (relaxation, creep, Q).

Run (from the repository root):  python demos/01_quickstart.py
Shows: a physical Burgers model and a standard linear solid built from two potentials (K, H, B, C_u);
their relaxation spectra and the sum rule; Q^-1 = M''/M'; the Gibbs dual (creep) spectrum; and broadband
olivine (OlivineJF10) at upper-mantle conditions. Figures go to demos/figs/.
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gsmq

print(f"gsmq {gsmq.__version__}\n")

# physical Burgers: Maxwell spring k_M + dashpot eta_M in series with a Kelvin-Voigt (k_K, eta_K)
m = gsmq.BurgersModel(k_M=60e9, k_K=30e9, eta_M=1e18, eta_K=1e16)
print("Burgers:", m.summary())
print("  relaxation times tau_n [s]:", np.array2string(m.tau_n, precision=3))
print("  strengths Delta_n [Pa]:   ", np.array2string(m.Delta_n, precision=3))
print("  sum rule  sum Delta = B^T K^-1 B:", np.isclose(m.Delta_n.sum(), float(m.B @ np.linalg.solve(m.K, m.B))))
tr, dJ, eta = m.retardation_spectrum()
print(f"  creep (Gibbs dual): tau_ret = {tr} s, steady viscosity = {eta:.3e} Pa s (= eta_M)")

f, Qinv = gsmq.Q_spectrum(m, f_min=1e-12, f_max=1e2, nf=300)
# a Burgers solid is a FLUID: Q^-1 -> infinity as f -> 0 (steady flow). Its transient (Kelvin-Voigt)
# loss peak is the local maximum above the Maxwell frequency:
loc = np.where((Qinv[1:-1] > Qinv[:-2]) & (Qinv[1:-1] > Qinv[2:]))[0] + 1
print(f"\nBurgers: Q^-1 -> inf as f -> 0 (fluid); transient peak at f = {f[loc[0]]:.2e} Hz (Q^-1 = {Qinv[loc[0]]:.3f})"
      if loc.size else "\nBurgers: Q^-1 monotone (no separate transient peak for these constants)")

sls = gsmq.StandardLinearSolid(k1=40e9, k2=20e9, eta=1e15)
print(f"SLS analytic peak Q^-1 = {sls.Qinv_peak_analytical():.4f}")

ol = gsmq.OlivineJF10(T=1600.0, P=4.7e9, d=5e-3)
print(f"\nOlivine (JF10, 1600 K, 4.7 GPa, 5 mm): Q^-1(0.01 Hz) = {ol.Qinv(2*np.pi*np.array([0.01]))[0]:.4f}, "
      f"Q^-1(1 Hz) = {ol.Qinv(2*np.pi*np.array([1.0]))[0]:.4f}, viscosity = {ol.eta_ss:.2e} Pa s")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out = ROOT / "demos" / "figs"; out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].loglog(f, Qinv); ax[0].set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$", title="Burgers")
    ff = np.logspace(-12, 2, 300); ax[1].loglog(ff, ol.Qinv(2 * np.pi * ff))
    ax[1].set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$", title="olivine (JF10), 1600 K")
    fig.tight_layout(); fig.savefig(out / "01_quickstart.png", dpi=120)
    print("\nsaved demos/figs/01_quickstart.png")
except ImportError:
    pass
