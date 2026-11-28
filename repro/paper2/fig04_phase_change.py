"""
Paper 2, Fig. 4 -- melting-freezing (phase-change) bulk relaxation as a one-variable GSM.

(a) Relaxed bulk modulus K'(f): isothermal (thermally equilibrated lab sample) vs adiabatic (seismic wave; the
    reaction draws its latent heat from the rock), for two reaction times; the Weidner & Li (2021) lab value at a
    360 s period is marked. (b) Q_K^-1(f) for the same cases.
Parameters: config/params.toml [p2_phase] (illustrative; kinetics unknown). Output: build/p2_fig04_phase.{pdf,png,json}
"""
from __future__ import annotations
import json, pathlib, sys, tomllib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq.bulk_mechanisms import phase_change_bulk, adiabatic_factor, latent_expansion_factor  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
C = tomllib.loads((ROOT / "config" / "params.toml").read_text())["p2_phase"]
f = np.logspace(-6, 2, 400); w = 2 * np.pi * f
out = {"adiabatic_factor": adiabatic_factor(C["dphi_dT"], C["clapeyron"], C["T"], C["alpha_T"], C["rho"], C["c_p"], C["dS"])
       * latent_expansion_factor(C["dv"], C["T"], C["alpha_T"], C["c_p"], C["dS"]),   # compliance ratio
       "melt_production_factor": adiabatic_factor(C["dphi_dT"], C["clapeyron"], C["T"], C["alpha_T"], C["rho"], C["c_p"], C["dS"])}
fig, ax = plt.subplots(2, 1, figsize=(fs.WIDTH_1COL, 3.9), sharex=True)
for k, th in enumerate(("isothermal", "adiabatic")):
    for j, tau in enumerate(C["tau_pc"]):
        m = phase_change_bulk(C["K_U"], C["dv"], C["dphi_dT"], C["clapeyron"], tau, thermal=th, T=C["T"],
                              alpha=C["alpha_T"], rho=C["rho"], c_p=C["c_p"], dS=C["dS"])
        M = m.complex_modulus(w)
        ls = ("-", "--")[j]
        ax[0].semilogx(f, M.real / 1e9, color=fs.SERIES[k], ls=ls, lw=1.3)
        ax[1].loglog(f, M.imag / M.real, color=fs.SERIES[k], ls=ls, lw=1.3)
        out[f"{th}_tau{tau:g}"] = dict(K_relaxed_GPa=float(m.C_relax / 1e9), Qinv_peak=float((M.imag / M.real).max()))
ax[0].errorbar([1 / C["WL_period"]], [C["WL_K_above"] / 1e9], yerr=[[min(C["WL_K_above_sd"], C["WL_K_above"]) / 1e9],
               [C["WL_K_above_sd"] / 1e9]], fmt="s", color=fs.INK, ms=5, capsize=2.5, lw=1.0)   # 15 +- 15 GPa (caption)
ax[0].text(1 / C["WL_period"] / 1.8, 11.0, "Weidner & Li (2021)", ha="right", va="center", fontsize=8,
           color=fs.INK2)          # left of the marker, in the empty band below the relaxed isothermal line
from matplotlib.lines import Line2D  # noqa: E402
ax[0].legend(handles=[Line2D([], [], color=fs.SERIES[0], label="isothermal (lab)"),
                      Line2D([], [], color=fs.SERIES[1], label="adiabatic (seismic)"),
                      Line2D([], [], color=fs.INK, ls="-", label=rf"$\tau_{{pc}}$ = {C['tau_pc'][0]:g} s"),
                      Line2D([], [], color=fs.INK, ls="--", label=rf"$\tau_{{pc}}$ = {C['tau_pc'][1]:g} s")],
             loc="upper left", fontsize=8, ncol=2, columnspacing=1.0)
ax[0].set(ylabel=r"$K'$ (GPa)", title="(a) bulk modulus", ylim=(0, 205))
ax[1].set(xlabel="frequency (Hz)", ylabel=r"$Q_K^{-1}$", title="(b) bulk attenuation", ylim=(1e-3, 3))
fig.tight_layout(h_pad=0.6)
fig.savefig(ROOT / "build" / "p2_fig04_phase.pdf"); fig.savefig(ROOT / "build" / "p2_fig04_phase.png", dpi=150)
(ROOT / "build" / "p2_fig04_phase.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
