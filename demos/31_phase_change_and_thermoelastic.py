"""
Demo 31 -- Bulk relaxation by melting-freezing near the solidus, and by intergranular heat flow.

Run (from the repository root):  python demos/31_phase_change_and_thermoelastic.py
Physics: (1) Phase change. A pressure increment moves the solidus by the Clapeyron slope dT_s/dP, so the equilibrium
melt fraction changes by (dphi/dT)(dT_s/dP) per unit pressure; melting changes the volume by dv per unit melt
fraction. If the reaction keeps up (slow forcing) the rock is much more compressible: one retardation mode,
1/K*(w) = 1/K_U + dJ/(1 + i w tau_pc), dJ = f_th dv |dphi/dT| dT_s/dP. A seismic wave is adiabatic at the reaction
scale, so the latent heat taken from the rock itself reduces the melt produced (f_th = adiabatic factor ~0.3-0.5);
thermally equilibrated lab samples are isothermal (f_th = 1). The reaction time tau_pc is unknown, so we scan it.
(2) Thermoelastic relaxation: grains of contrasting expansivity exchange heat on the diffusion time d^2/D_th;
strength at most K_S - K_T = K^2 alpha_v^2 T/(rho c_p) (h = 1), usually much less (heterogeneity factor h).
Both are single-mode bulk GSMs from gsmq.bulk_mechanisms. Parameters: the illustrative peridotite / olivine values
of config/params.toml [p2_phase], [p2_thermo].
Related: Paper 2 Section on bulk mechanisms and Fig. 4 (repro/paper2/fig04_phase_change.py); docs/theory_bulk.md.
Figure: demos/figs/31_phase_change_and_thermoelastic.png
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
from gsmq import bulk_mechanisms as bm
from _plotstyle import save, plt, PAL, INK2

# near-solidus peridotite (illustrative; config/params.toml [p2_phase])
PC = dict(K_U=125e9, dv=0.1, dphi_dT=3e-3, clapeyron=100e-9, T=1623.0, alpha=4.0e-5, rho=3300.0, c_p=1000.0, dS=300.0)
fad = bm.adiabatic_factor(PC["dphi_dT"], PC["clapeyron"], PC["T"], PC["alpha"], PC["rho"], PC["c_p"], PC["dS"])
print(f"adiabatic factor f_ad = {fad:.3f} (melt produced per unit pressure, adiabatic / isothermal)")

f = np.logspace(-7, 2, 400); w = 2 * np.pi * f
taus = [10.0, 1e3, 1e5]
res = {}
for th in ("isothermal", "adiabatic"):
    for tau in taus:
        m = bm.phase_change_bulk(PC["K_U"], PC["dv"], PC["dphi_dT"], PC["clapeyron"], tau, thermal=th, T=PC["T"],
                                 alpha=PC["alpha"], rho=PC["rho"], c_p=PC["c_p"], dS=PC["dS"])
        M = m.complex_modulus(w)
        res[(th, tau)] = (M, m)
    m = res[(th, taus[0])][1]
    q = (res[(th, taus[0])][0].imag / res[(th, taus[0])][0].real)
    print(f"{th:10s}: dJ K_U = {m.dJ_phase*PC['K_U']:.2f}, relaxed K = {m.C_relax/1e9:.1f} GPa (unrelaxed "
          f"{PC['K_U']/1e9:g}), peak Q_K^-1 = {q.max():.3f}")
for tau in taus:
    M = res[("adiabatic", tau)][0]; q = M.imag / M.real
    print(f"  adiabatic, tau_pc = {tau:g} s: Q_K^-1 peak at f = {f[q.argmax()]:.2e} Hz; Q_K^-1(1 Hz) = "
          f"{np.interp(0, np.log10(f), q):.2e}, Q_K^-1(0.01 Hz) = {np.interp(-2, np.log10(f), q):.2e}")

# thermoelastic bulk relaxation (illustrative olivine; config/params.toml [p2_thermo])
TE = dict(K=130e9, alpha_v=3.5e-5, T=1600.0, rho=3300.0, c_p=1200.0, D_th=1e-6)
f2 = np.logspace(-4, 6, 400); w2 = 2 * np.pi * f2
te_cases = [(1e-3, 1.0), (1e-2, 1.0), (1e-3, 0.1)]
te = []
for grain, hfac in te_cases:
    m = bm.thermoelastic_bulk(TE["K"], TE["alpha_v"], TE["T"], TE["rho"], TE["c_p"], TE["D_th"], grain, heterogeneity=hfac)
    q = m.Qinv(w2)
    te.append((grain, hfac, q))
    print(f"thermoelastic, grain {grain*1e3:g} mm, h = {hfac:g}: dK/K = {m.dK_te/TE['K']:.4f}, "
          f"peak Q_K^-1 = {q.max():.2e} at {f2[q.argmax()]:.3g} Hz")

# ================================================================ figure
fig, ax = plt.subplots(1, 3, figsize=(12.8, 3.9))
styles = {"isothermal": "--", "adiabatic": "-"}
for th in ("isothermal", "adiabatic"):
    for k, tau in enumerate(taus):
        M = res[(th, tau)][0]
        ax[0].semilogx(f, M.real / 1e9, color=PAL[k], ls=styles[th])
        ax[1].loglog(f, M.imag / M.real, color=PAL[k], ls=styles[th])
ax[0].plot([1 / 360.0], [15.0], "s", color="k", ms=5)
ax[0].annotate("Weidner & Li (2021)\nlab, 360 s period", (1 / 360.0, 15.0), xytext=(-8, -4), textcoords="offset points",
               fontsize=7, color=INK2, ha="right", va="center")
from matplotlib.lines import Line2D
hand = [Line2D([], [], color=PAL[k], label=rf"$\tau_{{pc}}$ = {tau:g} s") for k, tau in enumerate(taus)]
hand += [Line2D([], [], color=INK2, ls="-", label="adiabatic (seismic wave)"),
         Line2D([], [], color=INK2, ls="--", label="isothermal (lab sample)")]
ax[0].text(0.98, 0.3, "colours and line styles\nas in (b)", transform=ax[0].transAxes, ha="right", fontsize=7.5,
           color=INK2)
ax[0].set(xlabel="frequency f (Hz)", ylabel=r"bulk storage modulus $K'$ (GPa)",
          title="(a) melting-freezing: bulk modulus", ylim=(0, 135))
ax[1].axvspan(1e-3, 1.0, color="#eeeeea", lw=0, zorder=0)
ax[1].text(3e-2, 1.2e-3, "seismic\nband", ha="center", fontsize=7, color=INK2)
ax[1].legend(handles=hand, loc="upper center", fontsize=7, ncol=2)
ax[1].set(xlabel="frequency f (Hz)", ylabel=r"$Q_K^{-1}$", title="(b) melting-freezing: bulk attenuation",
          ylim=(1e-3, 300))
for k, (grain, hfac, q) in enumerate(te):
    ax[2].loglog(f2, q, color=PAL[k + 3], ls=("-", "-", "--")[k],
                 label=f"grain {grain*1e3:g} mm, h = {hfac:g}" + (" (upper bound)" if hfac == 1 else ""))
ax[2].set(xlabel="frequency f (Hz)", ylabel=r"$Q_K^{-1}$", title="(c) intergranular thermoelastic relaxation",
          ylim=(1e-5, 0.1))
ax[2].legend(loc="upper right", fontsize=7)
fig.suptitle("Single-mode bulk GSMs: phase change near the solidus and thermoelastic heat flow (gsmq.bulk_mechanisms)",
             fontsize=10)
fig.tight_layout()
save(fig, "31_phase_change_and_thermoelastic")
