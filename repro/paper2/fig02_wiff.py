"""
Paper 2, Fig. 2 -- mesoscopic wave-induced flow (WIFF) as exact GSMs.

(a) Periodic melt-banded fabric (band + matrix): Q_P^-1 of the layered stack for volatile-free melt and
    bubble-bearing melt (closed form, lines; independent finite-difference solve, symbols). The fluid
    compressibility gates the effect: nearly incompressible melt leaves little pressure contrast to relax.
(b) The same stacks normalised by their peaks: low-f slope 1, high-f slope 1/2 (not the Debye -1).
(c) Johnson (2001) patchy saturation between the Gassmann-Wood and Gassmann-Hill limits (bulk audit B5).
Parameters: config/params.toml [p2_wiff] (illustrative). Output: build/p2_fig02_wiff.{pdf,png,json}
"""
from __future__ import annotations
import json, pathlib, sys, tomllib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq.poro import PoroLayer, layered_wiff_modulus, layered_wiff_fd, layered_wiff_limits, johnson_patchy_modulus  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
C = tomllib.loads((ROOT / "config" / "params.toml").read_text())["p2_wiff"]


def layer(phi, K_f):
    Kd = C["K_s"] * (1 - phi) ** 3; Gd = C["G_s"] * (1 - phi) ** 3
    kappa = phi ** 3 * C["d_grain"] ** 2 / C["C_perm"]
    return PoroLayer.from_moduli(Kd, Gd, C["K_s"], K_f, phi, kappa, C["eta_melt"])


f = np.logspace(-4, 3, 300); w = 2 * np.pi * f; ff = np.logspace(-3.5, 2.5, 13)
out = {}
fig, ax = plt.subplots(1, 3, figsize=(fs.WIDTH_2COL, 2.45))
for k, (lab, Kf) in enumerate((("volatile-free melt", C["K_melt"]), ("bubble-bearing melt", C["K_volatile"]))):
    band = layer(C["phi_band"], Kf); mat = layer(C["phi_matrix"], C["K_melt"])
    H = layered_wiff_modulus(w, C["period"], C["f_band"], band, mat)
    q = H.imag / H.real
    Hf, _ = layered_wiff_fd(2 * np.pi * ff, C["period"], C["f_band"], band, mat, N=3000)
    ax[0].loglog(f, q, color=fs.SERIES[k], ls=fs.STYLES[k], label=lab)
    ax[0].loglog(ff, Hf.imag / Hf.real, "o", color=fs.SERIES[k], ms=3)
    i = q.argmax()
    ax[1].loglog(f / f[i], q / q[i], color=fs.SERIES[k], ls=fs.STYLES[k])
    HR, HU = layered_wiff_limits(C["f_band"], band, mat)
    out[lab] = dict(Qinv_peak=float(q[i]), f_peak=float(f[i]), H_R=float(HR), H_U=float(HU),
                    dispersion=float(HU / HR - 1),
                    fd_vs_closed_max=float(np.max(np.abs(Hf / layered_wiff_modulus(2 * np.pi * ff, C["period"], C["f_band"], band, mat) - 1))))
x = np.logspace(-3, 3, 50)
xl, xh = x[x < 0.05], x[x > 20]
ax[1].loglog(xl, 1.0 * xl, color=fs.MUTED, lw=0.8, ls=":"); ax[1].loglog(xh, 0.7 * xh ** -0.5, color=fs.MUTED, lw=0.8, ls=":")
ax[1].text(4e-3, 1.2e-3, "slope 1", fontsize=8, color=fs.INK2); ax[1].text(25, 0.012, "slope −½", fontsize=8, color=fs.INK2, ha="left", va="top")
ax[0].set(xlabel="frequency (Hz)", ylabel=r"$Q_P^{-1}$ (layered stack)", title="(a) melt-banded fabric", ylim=(1e-7, 3))
from matplotlib.lines import Line2D  # noqa: E402
ax[0].legend(handles=[Line2D([], [], color=fs.SERIES[0], label="volatile-free melt"),
                      Line2D([], [], color=fs.SERIES[1], ls="--", label="bubble-bearing melt"),
                      Line2D([], [], color=fs.INK, ls="-", label="closed form"),
                      Line2D([], [], color=fs.INK, marker="o", ls="none", ms=3, label="finite differences")],
             loc="upper left", fontsize=8)
ax[1].set(xlabel=r"$f/f_{\mathrm{peak}}$", ylabel=r"$Q^{-1}/Q^{-1}_{\mathrm{peak}}$", title="(b) asymptotic slopes",
          xlim=(1e-3, 1e3), ylim=(1e-3, 2))
p = C["patchy"]; xw = np.logspace(-3, 3, 300)
for k, zeta in enumerate((1.0, 0.3, 0.1)):
    K = johnson_patchy_modulus(xw, p["K_GW"], p["K_GH"], 1.0, zeta)
    ax[2].loglog(xw, K.imag / K.real, color=fs.seq_ramp(3, lo="#7fa7dc")[k], lw=1.3, label=rf"$\zeta_J$ = {zeta:g}")
ax[2].set(xlabel=r"$\omega\tau$", ylabel=r"$Q_K^{-1}$", title="(c) patchy saturation", ylim=(1e-4, 0.1))
ax[2].legend(loc="lower right", fontsize=8)
fig.tight_layout(w_pad=1.0)
fig.savefig(ROOT / "build" / "p2_fig02_wiff.pdf"); fig.savefig(ROOT / "build" / "p2_fig02_wiff.png", dpi=150)
(ROOT / "build" / "p2_fig02_wiff.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
