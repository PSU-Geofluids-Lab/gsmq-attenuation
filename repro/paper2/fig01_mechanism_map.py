"""
Paper 2, Fig. 1 -- the bulk-attenuation mechanism map: every mechanism as a GSM on one frequency axis.

Q_K^-1(f) (or Q_P^-1 for the layered case) for representative, ILLUSTRATIVE parameters of each mechanism, drawn from
the same config blocks as the other Paper-2 figures, with the observation bands. The point is where each mechanism
lives in frequency and how strong it can be, not a fit.
Output: build/p2_fig01_mechanisms.{pdf,png,json}
"""
from __future__ import annotations
import json, pathlib, sys, tomllib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402
from gsmq.poro import PoroLayer, layered_wiff_modulus  # noqa: E402
from gsmq.squirt import squirt_moduli  # noqa: E402
from gsmq.bulk_mechanisms import phase_change_bulk, thermoelastic_bulk  # noqa: E402
from gsmq import texture  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
CF = tomllib.loads((ROOT / "config" / "params.toml").read_text())
f = np.logspace(-6, 7, 600); w = 2 * np.pi * f
curves = []
bc = CF["bulk_example"]; fl = bc["fluids"]["H2O"]
m = gsmq.MesoscopicFlowModel(bc["K_dry"], bc["K_s"], bc["phi"], fl["K_f"], fl["eta_f"], bc["kappa"], bc["L"])
curves.append(("mesoscopic flow, fractured crust (water)", m.Qinv(w)))
W2 = CF["p2_wiff"]
def layer(phi, K_f):
    Kd = W2["K_s"] * (1 - phi) ** 3; Gd = W2["G_s"] * (1 - phi) ** 3
    return PoroLayer.from_moduli(Kd, Gd, W2["K_s"], K_f, phi, phi ** 3 * W2["d_grain"] ** 2 / W2["C_perm"], W2["eta_melt"])
H = layered_wiff_modulus(w, W2["period"], W2["f_band"], layer(W2["phi_band"], W2["K_volatile"]), layer(W2["phi_matrix"], W2["K_melt"]))
curves.append(("layered flow, bubble-bearing melt bands (P)", H.imag / H.real))
S = CF["p2_squirt"]
K, _ = squirt_moduli(w, K_f=S["K_f"], eta=S["eta_f"], **{k: S[k] for k in ("K_dry", "mu_dry", "K_h", "phi_c", "phi_s", "aspect", "K_s")})
curves.append(("grain-scale squirt, water", K.imag / K.real))
TX = CF["p2_texture"]
gK, _, _ = texture.melt_squirt_gsm(TX["phi_ref"], TX["K_s"], TX["G_s"], TX["K_melt"], TX["eta_melt"], TX["aspect_tubule"],
                                   TX["sigma_ln_aspect"], film_fraction=TX["film_fraction"], aspect_film=TX["aspect_film"])
curves.append(("melt squirt, olivine (tubules + films)", gK.Qinv(w)))
P = CF["p2_phase"]
curves.append((f"melting-freezing, adiabatic (τ = {P['tau_map']:g} s)",
               phase_change_bulk(P["K_U"], P["dv"], P["dphi_dT"], P["clapeyron"], P["tau_map"], T=P["T"], alpha=P["alpha_T"],
                                 rho=P["rho"], c_p=P["c_p"], dS=P["dS"]).Qinv(w)))
TH = CF["p2_thermo"]
curves.append(("intergranular thermoelastic (upper bound)",
               thermoelastic_bulk(TH["K"], TH["alpha_v"], TH["T"], TH["rho"], TH["c_p"], TH["D_th"], TH["grain"]).Qinv(w)))
# Display labels are short so the legend fits under a one-column panel; the JSON keys stay the long names that
# repro/paper2_numbers.py reads.
SHORT = ["mesoscopic flow, fractured crust", r"layered flow, melt bands ($Q_P^{-1}$)", "grain-scale squirt, water",
         "melt squirt, olivine", rf"melting–freezing ($\tau_{{pc}}$ = {P['tau_map']:g} s)", "thermoelastic (upper bound)"]
# six distinct hues (blue, orange, green, purple, pink, black) + fixed-order line styles as secondary encoding
COLS = [fs.SERIES[0], fs.SERIES[1], fs.SERIES[2], fs.SERIES[6], fs.SERIES[4], fs.INK]
fig, ax = plt.subplots(figsize=(fs.WIDTH_1COL, 3.7))
fs.bands(ax, ("tidal", "seismic"), label_y=0.03, va="bottom")
ax.axvspan(1e3, 1e7, color="#e9ecf2", zorder=0, lw=0)
ax.text(1e5, 0.97, "lab. ultrasonic", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=fs.MUTED)
out = {}
for k, (lab, q) in enumerate(curves):
    ax.loglog(f, q, color=COLS[k], ls=fs.STYLES[k], lw=1.2, label=SHORT[k])
    out[lab] = dict(Qinv_peak=float(q.max()), f_peak=float(f[q.argmax()]))
ax.set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$ ($Q_K^{-1}$; $Q_P^{-1}$ for layered flow)", ylim=(1e-5, 3),
       xlim=(1e-6, 1e7), title="Bulk-loss mechanisms as GSMs")
ax.set_xticks([1e-6, 1e-3, 1e0, 1e3, 1e6])
ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.22), fontsize=8, ncol=1, frameon=False, handlelength=2.8)
fig.tight_layout()
fig.savefig(ROOT / "build" / "p2_fig01_mechanisms.pdf"); fig.savefig(ROOT / "build" / "p2_fig01_mechanisms.png", dpi=150)
(ROOT / "build" / "p2_fig01_mechanisms.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
