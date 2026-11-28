"""
Paper 2, Fig. 5 -- the observation operator: how bulk and shear loss combine into Q_P.

(a) Exact weights L_K = K'/M_P', L_S = (4/3)G'/M_P' vs V_P/V_S (real parts; exact, no O(Q^-2) error).
(b) Butler (2025) Hawaiian attenuation at 10 Hz: the bulk and shear contributions L_K Q_K^-1 and L_S Q_S^-1 to Q_P^-1
    at Kilauea and Mauna Loa (weights for an illustrative V_P/V_S; the Q values are Butler's).
Parameters: config/params.toml [p2_partition]. Output: build/p2_fig05_partition.{pdf,png,json}
"""
from __future__ import annotations
import json, pathlib, sys, tomllib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq.observation import observables, partition_weights  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
C = tomllib.loads((ROOT / "config" / "params.toml").read_text())["p2_partition"]
fig, ax = plt.subplots(2, 1, figsize=(fs.WIDTH_1COL, 3.9))
r = np.linspace(1.5, 2.6, 100); mu = C["mu_real"]; K = mu * (r ** 2 - 4 / 3)
LK, LS = partition_weights(K + 0j, mu + 0j)
ax[0].plot(r, LK, color=fs.SERIES[0], label=r"$L_K$ (bulk)"); ax[0].plot(r, LS, color=fs.SERIES[1], ls="--", label=r"$L_S$ (shear)")
ax[0].axvline(C["VpVs"], color=fs.MUTED, lw=0.6, ls=":")
ax[0].set(xlabel=r"$V_P/V_S$", ylabel="weight in $Q_P^{-1}$", title="(a) exact partition weights", ylim=(0, 1))
ax[0].legend(loc="center right", fontsize=8)
out = {}
Kr = mu * (C["VpVs"] ** 2 - 4 / 3)
for k, site in enumerate(("Kilauea", "MaunaLoa")):
    s = C[site]
    Kc = Kr * (1 + 1j / s["Q_K"]); muc = mu * (1 + 1j / s["Q_mu"])
    o = observables(np.array([Kc]), np.array([muc]), C["rho"])
    bulk = float(o["L_K"][0] / s["Q_K"]); shear = float(o["L_S"][0] / s["Q_mu"])
    out[site] = dict(QP_inv=float(o["Qinv_P"][0]), bulk_part=bulk, shear_part=shear, bulk_fraction=bulk / (bulk + shear))
    ax[1].bar(k, shear * 1e3, color=fs.SERIES[1], width=0.55)
    ax[1].bar(k, bulk * 1e3, bottom=shear * 1e3, color=fs.SERIES[0], width=0.55)
    ax[1].text(k, (bulk + shear) * 1e3 * 1.03, f"bulk {100 * bulk / (bulk + shear):.0f}%", ha="center", va="bottom",
               fontsize=8, color=fs.INK2)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["Kīlauea", "Mauna Loa"])
ax[1].set(ylabel=r"$Q_P^{-1}$ ($\times10^{-3}$)", title=f"(b) Butler (2025), {C['f_Hz']:g} Hz",
          ylim=(0, 1.18e3 * max(v["QP_inv"] for v in out.values())))   # room for the share labels inside the axes
from matplotlib.patches import Patch  # noqa: E402
ax[1].legend(handles=[Patch(color=fs.SERIES[0], label=r"$L_K Q_K^{-1}$"), Patch(color=fs.SERIES[1], label=r"$L_S Q_S^{-1}$")],
             loc="upper left", fontsize=8)
fig.tight_layout(h_pad=0.8)
fig.savefig(ROOT / "build" / "p2_fig05_partition.pdf"); fig.savefig(ROOT / "build" / "p2_fig05_partition.png", dpi=150)
(ROOT / "build" / "p2_fig05_partition.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
