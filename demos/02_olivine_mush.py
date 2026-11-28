"""
Demo 02 -- Broadband olivine (Jackson & Faul 2010 as an exact GSM) and partial melt.

Run (from the repository root):  python demos/02_olivine_mush.py
Shows: Q^-1(f, T) of OlivineJF10 at upper-mantle conditions (monotone in T at long period -- no
truncated-band roll-over), the T-grain-size trade-off, MushJF10 melt enhancement, and the melt-T
degeneracy in Q (melt is a pure time shift in Q: 5% melt = ~80 K of warming).
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gsmq
FIGS = ROOT / "demos" / "figs"; FIGS.mkdir(parents=True, exist_ok=True)
W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731

P, d = 4.7e9, 5e-3
print("OLIVINE (JF10 bg_only + Maxwell), 4.7 GPa, 5 mm:  Q^-1 at 0.01 Hz and 1 Hz")
for T in (1300.0, 1400.0, 1500.0, 1600.0, 1700.0):
    q = gsmq.OlivineJF10(T=T, P=P, d=d).Qinv(W([0.01, 1.0]))
    print(f"  T = {T:.0f} K:  Q^-1 = {q[0]:.4f} (0.01 Hz), {q[1]:.4f} (1 Hz)")
print("\nT-d trade-off: the same Q^-1(0.01 Hz) at")
from scipy.optimize import brentq
q0 = gsmq.OlivineJF10(T=1600.0, P=P, d=d).Qinv(W([0.01]))[0]
for dd in (2e-3, 5e-3, 12e-3):
    T = brentq(lambda T: gsmq.OlivineJF10(T=T, P=P, d=dd).Qinv(W([0.01]))[0] - q0, 1300, 2000)
    print(f"  d = {dd*1e3:4.0f} mm  ->  T = {T:.0f} K")

print("\nMELT (MushJF10, 1600 K): Q^-1(phi)/Q^-1(0) and the equivalent melt-free warming")
q_ref = gsmq.MushJF10(phi=0.0, T=1600.0, P=P, d=d).Qinv(W([0.01]))[0]
for phi in (0.01, 0.02, 0.05):
    q = gsmq.MushJF10(phi=phi, T=1600.0, P=P, d=d).Qinv(W([0.01]))[0]
    Teq = brentq(lambda T: gsmq.OlivineJF10(T=T, P=P, d=d).Qinv(W([0.01]))[0] - q, 1600, 2000)
    print(f"  phi = {phi:.2f}:  x{q/q_ref:.2f}  ==  melt-free at {Teq:.0f} K  (Q alone cannot tell them apart)")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f = np.logspace(-5, 1, 200)
    fig, ax = plt.subplots(figsize=(6, 4))
    for T in (1300.0, 1500.0, 1700.0):
        ax.loglog(f, gsmq.OlivineJF10(T=T, P=P, d=d).Qinv(W(f)), label=f"{T:.0f} K")
    ax.set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$", title="OlivineJF10, 4.7 GPa, 5 mm"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGS / "02_olivine.png", dpi=120); print("\nsaved demos/figs/02_olivine.png")
except ImportError:
    pass
