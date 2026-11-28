"""
Demo 34 -- Tidal Love number k2 of an icy body for Maxwell, Andrade and Cole ice rheologies.

Run (from the repository root):  python demos/34_tidal_love_icy_moon.py
Physics: for a homogeneous, incompressible, self-gravitating sphere the degree-2 Love number follows from the
elastic (Kelvin) solution by the correspondence principle, mu -> M*(w):
    k2(w) = (3/2) / (1 + 19 M*(w) / (2 rho g R)),     g = (4/3) pi G rho R.
|k2| goes from the elastic value (high frequency) to the fluid value 3/2; the tidal heating rate is proportional to
-Im k2, and the tidal quality factor is Q_k = |k2|/(-Im k2). Because the same GSM object supplies M*(w) at any
frequency, the rheology choice (Maxwell, Maxwell-Andrade, the Cole & Durell dislocation-relaxation model) changes
k2 at the forcing period through its whole spectrum, not a single Q value.
Ice parameters follow the Tobie et al. (2025) Fig. 3 caption (G = 3.3 GPa, eta = 1e14 Pa s; Andrade beta =
1/(G tau_M^alpha) with alpha = 0.2, 0.3; Cole alpha_g = 0.53, tau_d = 3300 s, dD = 1.4e-9 /Pa, 'exact' reading);
see docs/models/tobie_family.md and docs/models/cole.md. The body is ILLUSTRATIVE: a homogeneous ice sphere with
the radius and mean density of Enceladus (real moons are layered, with a rocky core and possibly an ocean).
Related: Paper 1 Fig. 2(h) (Love number read-out); demos 16, 17, 26; API gsmq.readouts.love_k2_homogeneous.
Figure: demos/figs/34_tidal_love_icy_moon.png
"""
import pathlib, sys, warnings
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq import rheology_library as rl
from gsmq.readouts import love_k2_homogeneous
from _plotstyle import save, plt, PAL, INK2

G_ICE, ETA_ICE = 3.3e9, 1e14
BODY = dict(rho=1610.0, radius=252.1e3)          # Enceladus mean density and radius (homogeneous: illustrative)
DAY = 86400.0
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    models = [("Maxwell", gsmq.MaxwellModel(G_ICE, ETA_ICE)),
              (r"Maxwell-Andrade $\alpha$ = 0.2", rl.AndradeCreepModel.from_tobie(G_ICE, ETA_ICE, 0.2)),
              (r"Maxwell-Andrade $\alpha$ = 0.3", rl.AndradeCreepModel.from_tobie(G_ICE, ETA_ICE, 0.3)),
              ("Cole & Durell (exact reading)", rl.ColeModel(G=G_ICE, eta=ETA_ICE, mode="exact"))]

P = np.logspace(2, 11, 400)                      # forcing period [s]
w = 2 * np.pi / P
res = [(lab, love_k2_homogeneous(m, w, **BODY), m) for lab, m in models]
g = res[0][1]["g"]
k2_el = 1.5 / (1 + 19 * G_ICE / (2 * BODY["rho"] * g * BODY["radius"]))
print(f"illustrative ice sphere: R = {BODY['radius']/1e3:g} km, rho = {BODY['rho']:g} kg/m^3, g = {g:.3f} m/s^2, "
      f"rho g R = {BODY['rho']*g*BODY['radius']:.2e} Pa; tau_M = eta/G = {ETA_ICE/G_ICE:.3g} s")
print(f"k2 limits: elastic {k2_el:.5f}, fluid 1.5")
P_orb = {"Enceladus orbit (1.37 d)": 1.370218 * DAY, "Europa orbit (3.55 d)": 3.551181 * DAY}
for name, Pv in P_orb.items():
    print(f"at {name}:")
    for lab, m in models:
        kk = love_k2_homogeneous(m, np.array([2 * np.pi / Pv]), **BODY)
        print(f"  {lab.replace('$', '').replace(chr(92), ''):32s}: |k2| = {kk['abs'][0]:.4f}, -Im k2 = "
              f"{kk['minus_imag'][0]:.2e}, Q_k = {kk['Q_k'][0]:.1f}, material Q^-1 = "
              f"{m.Qinv(np.array([2*np.pi/Pv]))[0]:.3f}")

# ================================================================ figure
fig, ax = plt.subplots(1, 3, figsize=(12.8, 3.9))
Pd = P / DAY
for k, (lab, kk, m) in enumerate(res):
    ls = ("-", "--", "-.", ":")[k]
    ax[0].loglog(Pd, kk["abs"], color=PAL[k], ls=ls, label=lab)
    ax[1].loglog(Pd, kk["minus_imag"], color=PAL[k], ls=ls, label=lab)
    ax[2].loglog(Pd, kk["Q_k"], color=PAL[k], ls=ls, label=lab)
for a in ax:
    for name, Pv in P_orb.items():
        a.axvline(Pv / DAY, color=INK2, lw=0.6, ls=":")
ax[0].text(1.37 * 0.8, 0.9, "Enceladus", rotation=90, fontsize=7, color=INK2, ha="right", va="top",
           transform=ax[0].get_xaxis_transform())
ax[0].text(3.55 * 1.2, 0.9, "Europa", rotation=90, fontsize=7, color=INK2, ha="left", va="top",
           transform=ax[0].get_xaxis_transform())
ax[0].axhline(1.5, color=INK2, lw=0.7, ls=":"); ax[0].text(Pd[0] * 1.5, 1.6, "fluid limit 3/2", fontsize=7, color=INK2)
ax[0].axhline(k2_el, color=INK2, lw=0.7, ls=":"); ax[0].text(Pd[0] * 1.5, k2_el * 0.85, "elastic limit", fontsize=7,
                                                            color=INK2, va="top")
ax[0].set(xlabel="forcing period (days)", ylabel=r"$|k_2|$", title=r"(a) Love number $|k_2|$", ylim=(1e-3, 5))
ax[0].legend(loc="lower right", fontsize=7, bbox_to_anchor=(1.0, 0.1))
ax[1].set(xlabel="forcing period (days)", ylabel=r"$-\mathrm{Im}\,k_2$ (tidal heating $\propto$)",
          title=r"(b) dissipative part $-\mathrm{Im}\,k_2$", ylim=(1e-6, 2))
ax[1].legend(loc="lower right", fontsize=7)
ax[2].set(xlabel="forcing period (days)", ylabel=r"tidal quality factor $Q_k=|k_2|/(-\mathrm{Im}\,k_2)$",
          title=r"(c) tidal $Q_k$", ylim=(0.5, 1e4))
ax[2].legend(loc="upper right", fontsize=7)
fig.suptitle("Tidal response of an illustrative homogeneous ice sphere (Enceladus size) for four ice rheologies",
             fontsize=10)
fig.tight_layout()
save(fig, "34_tidal_love_icy_moon")
