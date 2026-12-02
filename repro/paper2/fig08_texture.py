"""
Paper 2, Fig. 8 -- melt texture and how it enters the GSM and Q.

(a) Contiguity psi(phi): textural equilibrium (Wimert & Hier-Majumder 2012 3-D fit; default), the square-root form
    and the power-law form. (b) Relaxed (drained-skeleton) shear modulus G_R/G_s = psi^n for each law with n
    CALIBRATED to Takei's small-melt softening (Lambda = 4; band Lambda = 3.7-4.5), against Paper 1's linear softening
    1 - c_mu phi, and the uncalibrated n = 1.5 (grey) that overstates softening several-fold.
(c) Melt squirt at phi = 2% as exact GSMs: equilibrium tubules (alpha = 0.1) relax out of the seismic band; thin
    grain-boundary films (alpha = 1e-3) bring it into band; with 30% of the melt in films the BULK channel also
    relaxes (one pocket population relaxes shear only). (d) Peak shear attenuation of the film case vs phi for
    each contiguity law and exponent: the texture law sets the strength, the aspect ratio the frequency.
Parameters: config/params.toml [p2_texture]. Output: build/p2_fig08_texture.{pdf,png,json}
"""
from __future__ import annotations
import json, pathlib, sys, tomllib, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq import texture as tx  # noqa: E402
import figstyle as fs  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
fs.apply()
C = tomllib.loads((ROOT / "config" / "params.toml").read_text())["p2_texture"]
LAWS = (("equilibrium", "textural equilibrium (WHM12)"), ("sqrt", "square-root form"), ("power", "power-law form"))
phi = np.linspace(0, 0.1, 201)
out = {"disaggregation_equilibrium": tx._whm12_disaggregation()}
fig, ax = plt.subplots(2, 2, figsize=(fs.WIDTH_2COL, 4.4))
a = ax[0, 0]
for k, (law, lab) in enumerate(LAWS):
    a.plot(phi * 100, tx.contiguity(phi, law), color=fs.SERIES[k], ls=fs.STYLES[k], label=lab)
    out[f"psi_2pct_{law}"] = float(tx.contiguity(0.02, law))
a.set(xlabel="melt fraction (%)", ylabel=r"contiguity $\psi$", title="(a) contiguity laws", ylim=(0, 1.02))
a.legend(loc="upper right", fontsize=8)
a = ax[0, 1]
for k, (law, lab) in enumerate(LAWS):
    lo = tx.skeleton_moduli(C["K_s"], C["G_s"], phi, law=law, Lambda=C["Lambda_range"][1])[1] / C["G_s"]
    hi = tx.skeleton_moduli(C["K_s"], C["G_s"], phi, law=law, Lambda=C["Lambda_range"][0])[1] / C["G_s"]
    mid = tx.skeleton_moduli(C["K_s"], C["G_s"], phi, law=law)[1] / C["G_s"]
    a.fill_between(phi * 100, lo, hi, color=fs.SERIES[k], alpha=0.3, lw=0)
    a.plot(phi * 100, mid, color=fs.SERIES[k], ls=fs.STYLES[k])
    out[f"n_calibrated_{law}"] = tx.calibrated_exponent(law)
a.plot(phi * 100, 1 - C["c_mu_paper1"] * phi, color=fs.INK, lw=0.9, ls=":", label=r"Paper I: $1-\Lambda\phi$")
a.plot(phi * 100, tx.skeleton_moduli(C["K_s"], C["G_s"], phi, n_G=1.5)[1] / C["G_s"], color=fs.MUTED, lw=1.0,
       label=r"equilibrium, uncalibrated $n$ = 1.5")
out["G_2pct_uncalibrated"] = float(tx.skeleton_moduli(C["K_s"], C["G_s"], 0.02, n_G=1.5)[1] / C["G_s"])
out["G_2pct_calibrated"] = float(tx.skeleton_moduli(C["K_s"], C["G_s"], 0.02)[1] / C["G_s"])
a.set(xlabel="melt fraction (%)", ylabel=r"$G_R/G_s$", title="(b) relaxed shear modulus", ylim=(0, 1.02))
a.legend(loc="lower left", fontsize=8)
a = ax[1, 0]
f = np.logspace(-5, 8, 520); w = 2 * np.pi * f
cases = [("tubules, α = 0.1", C["aspect_tubule"], 0.0, 0), ("films, α = 10⁻³", C["aspect_film"], 0.0, 1),
         (f"tubules + {C['film_fraction']:.0%} films", C["aspect_tubule"], C["film_fraction"], 2)]
fs.bands(a, ("seismic",))
for lab, al, ff, k in cases:
    gK, gG, L = tx.melt_squirt_gsm(C["phi_ref"], C["K_s"], C["G_s"], C["K_melt"], C["eta_melt"], al,
                                   C["sigma_ln_aspect"], film_fraction=ff, aspect_film=C["aspect_film"])
    qS, qK = gG.Qinv(w), gK.Qinv(w)
    a.loglog(f, np.maximum(qS, 1e-9), color=fs.SERIES[k], ls="-", lw=1.2)
    if qK.max() > 1e-8:
        a.loglog(f, qK, color=fs.SERIES[k], ls="--", lw=1.2)
    out[lab] = dict(QS_peak=float(qS.max()), f_QS_peak=float(f[qS.argmax()]), QK_peak=float(qK.max()),
                    f_QK_peak=float(f[qK.argmax()]))
gK0, gG0, _ = tx.melt_squirt_gsm(C["phi_ref"], C["K_s"], C["G_s"], C["K_melt"], C["eta_melt"], C["aspect_tubule"], 0.0)
out["identical_tubules"] = dict(QS_peak=float(gG0.Qinv(w).max()), f_QS_peak=float(f[gG0.Qinv(w).argmax()]),
                                QK_peak=float(gK0.Qinv(w).max()))
from matplotlib.lines import Line2D  # noqa: E402
# two legends, left and right of the seismic band, so neither hides its label or the curves
a.add_artist(a.legend(handles=[Line2D([], [], color=fs.SERIES[k], label=lab) for lab, _, _, k in cases],
                      loc="upper right", fontsize=8, handlelength=1.6))
a.legend(handles=[Line2D([], [], color=fs.INK, ls="-", label=r"$Q_S^{-1}$"),
                  Line2D([], [], color=fs.INK, ls="--", label=r"$Q_K^{-1}$")],
         loc="upper left", fontsize=8, handlelength=1.6)
a.set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$", title=r"(c) melt squirt at $\phi$ = 2%", ylim=(1e-6, 0.5))
a = ax[1, 1]
ph = np.linspace(0.002, 0.08, 16)
for k, (law, lab) in enumerate(LAWS):
    peaks = {}
    for Lam in (C["Lambda_range"][0], 4.0, C["Lambda_range"][1]):
        pk = []
        for p in ph:
            _, gG, _ = tx.melt_squirt_gsm(p, C["K_s"], C["G_s"], C["K_melt"], C["eta_melt"], C["aspect_film"],
                                          C["sigma_ln_aspect"], law=law, Lambda=Lam, n_pop=21, n_modes=25)
            pk.append(gG.Qinv(w).max())
        peaks[Lam] = np.array(pk)
    lo_, hi_ = peaks[C["Lambda_range"][0]], peaks[C["Lambda_range"][1]]
    a.fill_between(ph * 100, np.minimum(lo_, hi_), np.maximum(lo_, hi_), color=fs.SERIES[k], alpha=0.25, lw=0)
    a.plot(ph * 100, peaks[4.0], color=fs.SERIES[k], ls=fs.STYLES[k], label=lab)
    out[f"QS_peak_2pct_{law}"] = float(np.interp(0.02, ph, peaks[4.0]))
a.set(xlabel="melt fraction (%)", ylabel=r"peak $Q_S^{-1}$ (films)", title="(d) texture law → strength")
a.legend(loc="upper left", fontsize=8)
fig.tight_layout(h_pad=1.2, w_pad=1.2)
fig.savefig(ROOT / "build" / "p2_fig08_texture.pdf"); fig.savefig(ROOT / "build" / "p2_fig08_texture.png", dpi=150)
(ROOT / "build" / "p2_fig08_texture.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
