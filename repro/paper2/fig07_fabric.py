"""
Paper 2, Fig. 7 -- cracks, layering and directional attenuation.

(a) Dry effective moduli vs crack density: dilute, self-consistent (O'Connell & Budiansky; K and G vanish at
    9/16) and differential effective medium.
(b) Directional Q from a fine viscoelastic layering (Backus 1962, correspondence principle): alternating
    melt-rich (5%) and melt-poor olivine layers (MushJF10 complex shear moduli at 0.02 Hz) -> Q_P, Q_SV, Q_SH vs
    propagation angle from the layer normal (Christoffel).
(c) Thomsen epsilon and gamma of aligned penny cracks, dry and water-saturated (anisotropic Gassmann /
    Brown-Korringa); fluid leaves gamma unchanged (dashed under solid). Crack compliances Z_N, Z_T from
    Sayers & Kachanov-type expressions [VERIFY].
Parameters: config/params.toml [p2_fabric] (illustrative). Output: build/p2_fig07_fabric.{pdf,png,json}
"""
from __future__ import annotations
import json, pathlib, sys, tomllib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402
from gsmq.cracks import dilute_dry, sc_dry, dem_dry, SC_PERCOLATION  # noqa: E402
from gsmq.fabric import backus_vti, directional_Qinv, aligned_crack_dry_vti, anisotropic_gassmann, thomsen  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
C = tomllib.loads((ROOT / "config" / "params.toml").read_text())["p2_fabric"]
out = {}
fig, ax = plt.subplots(1, 3, figsize=(fs.WIDTH_2COL, 2.45))
a = ax[0]
eps = np.linspace(0, 0.7, 141)
for k, (lab, fn) in enumerate((("dilute", dilute_dry), ("self-consistent", sc_dry), ("DEM", dem_dry))):
    G = np.array([fn(C["K0"], C["G0"], e)[1] for e in eps])
    a.plot(eps, G / C["G0"], color=fs.SERIES[k], ls=fs.STYLES[k], label=lab)
a.axvline(SC_PERCOLATION, color=fs.MUTED, lw=0.6, ls=":")
a.text(SC_PERCOLATION, 0.08, " 9/16", fontsize=8, color=fs.INK2, va="bottom")
a.set(xlabel=r"crack density $\varepsilon_c$", ylabel=r"$G_{\mathrm{dry}}/G_0$", title="(a) crack-density schemes", ylim=(0, 1.05))
a.legend(loc="upper right", fontsize=8, handlelength=1.6)   # lower left sat on the self-consistent curve
a = ax[1]
L = C["layer"]; w = 2 * np.pi * np.array([L["f_Hz"]])
mu_rich = gsmq.MushJF10(phi=L["phi_rich"], T=L["T"], P=L["P"], d=L["d"]).complex_modulus(w)[0]
mu_poor = gsmq.OlivineJF10(T=L["T"], P=L["P"], d=L["d"]).complex_modulus(w)[0]
Cv = backus_vti([L["K"], L["K"]], [mu_rich, mu_poor], [L["frac_rich"], 1 - L["frac_rich"]])
th = np.linspace(0, np.pi / 2, 91)
Q = np.array([directional_Qinv(Cv, t) for t in th])
for k, lab in enumerate(("P", "SV", "SH")):
    a.plot(np.degrees(th), Q[:, k] * 1e3, color=fs.SERIES[k], ls=fs.STYLES[k], label=f"$Q_{{{lab}}}^{{-1}}$")
out["layered"] = dict(QSH_0=float(Q[0, 2]), QSH_90=float(Q[-1, 2]), QP_0=float(Q[0, 0]), QP_90=float(Q[-1, 0]))
# velocity anisotropy of the same stack (final review 2026-11-27): sqrt of the real plane-wave modulus, normal vs parallel
from gsmq.fabric import christoffel_vti  # noqa: E402
_M0, _M90 = christoffel_vti(Cv, 0.0), christoffel_vti(Cv, np.pi / 2)
out["layered"].update(VSH_anis_pct=float(100 * (np.sqrt(np.real(_M90[2]) / np.real(_M0[2])) - 1)),
                      VP_anis_pct=float(100 * (np.sqrt(np.real(_M90[0]) / np.real(_M0[0])) - 1)),
                      QP_anis_pct=float(100 * abs(Q[0, 0] / Q[-1, 0] - 1)))
a.set(xlabel="angle from layer normal (°)", ylabel=r"$Q^{-1}$ ($\times10^{-3}$)", title="(b) layered melt: directional Q")
a.legend(loc="center right", fontsize=8)
a = ax[2]
es = np.linspace(0.005, 0.15, 30)
res = {"dry": [], "saturated": []}
for e in es:
    Cd = aligned_crack_dry_vti(C["K0"], C["G0"], e)
    Cs = anisotropic_gassmann(Cd, C["K0"], C["K_f_water"], C["phi_cracks_per_eps"] * e)
    res["dry"].append(thomsen(Cd)); res["saturated"].append(thomsen(Cs))
for k, (lab, ls) in enumerate((("dry", "-"), ("saturated", "--"))):
    a.plot(es, [r["epsilon"] for r in res[lab]], color=fs.SERIES[0], ls=ls)
    a.plot(es, [r["gamma"] for r in res[lab]], color=fs.SERIES[1], ls=ls)
from matplotlib.lines import Line2D  # noqa: E402
a.legend(handles=[Line2D([], [], color=fs.SERIES[0], label=r"Thomsen $\epsilon$ (P)"), Line2D([], [], color=fs.SERIES[1], label=r"Thomsen $\gamma$ (S)"),
                  Line2D([], [], color=fs.INK, label="dry"), Line2D([], [], color=fs.INK, ls="--", label="water-saturated")],
         loc="upper left", fontsize=8)
out["aligned_eps0.1"] = dict(dry=thomsen(aligned_crack_dry_vti(C["K0"], C["G0"], C["eps_aligned"])),
                             saturated=thomsen(anisotropic_gassmann(aligned_crack_dry_vti(C["K0"], C["G0"], C["eps_aligned"]), C["K0"], C["K_f_water"], C["phi_cracks_per_eps"] * C["eps_aligned"])))
a.set(xlabel=r"crack density $\varepsilon_c$ (aligned)", ylabel="Thomsen parameter", title="(c) aligned cracks")
fig.tight_layout(w_pad=1.0)
fig.savefig(ROOT / "build" / "p2_fig07_fabric.pdf"); fig.savefig(ROOT / "build" / "p2_fig07_fabric.png", dpi=150)
(ROOT / "build" / "p2_fig07_fabric.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
