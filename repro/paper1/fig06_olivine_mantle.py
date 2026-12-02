"""
Fig. 6 -- Broadband olivine (JF10 as an exact GSM) against upper-mantle attenuation.

(a) Q^-1(f) of melt-free OlivineJF10 at the LVZ state (P = 4.7 GPa, d = 5 mm) for T = 1300-1800 K
    (single-hue ramp), with observational boxes: PREM and QL6 LVZ (long-period), NoMelt, PI-LAB,
    Eilon & Abers (MOR). Boxes are at their own (P, depth); the fan is a guide, the numbers in the
    text use each study's pressure (repro/paper_numbers.py).
(b) the T-d trade-off at long period: contours of Q^-1 (geometric mean over [real_data].f_band, at
    [real_data].P) in (T, d), with the PREM and QL6 contours (labelled in line); the JF10 laboratory
    calibration ([jf10] cal_P, cal_d_um, cal_T: 0.2 GPa, 3-23 um, 1173-1473 K) lies far off this map (noted).
(c) LVZ in-situ temperature posteriors from PREM and QL6 (grain size marginalised over 1-30 mm).
Output: build/fig06_olivine_mantle.{pdf,png}
"""
from __future__ import annotations
import pathlib, sys, tomllib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
CFG = tomllib.loads((ROOT / "config" / "params.toml").read_text())
jc, mk, rd = CFG["jf10"], CFG["mantle_checks"], CFG["real_data"]
W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731

fig, ax = plt.subplots(1, 3, figsize=(fs.WIDTH_2COL, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
# (a) fan + boxes
a = ax[0]
f = np.logspace(-4, 1, 200)
Ts = [1300.0, 1400.0, 1500.0, 1600.0, 1700.0, 1800.0]
cols = fs.seq_ramp(len(Ts))
for T, c in zip(Ts, cols):
    q = gsmq.OlivineJF10(T=T, P=jc["P"], d=jc["d"], ntau=120).Qinv(W(f))
    a.loglog(f, q, color=c, lw=1.2)
boxes = [("PREM", rd["f_band"], [1 / rd["Q_PREM"]] * 2),
         ("QL6", rd["f_band"], [1 / rd["Q_QL6"]] * 2),
         ("NoMelt", mk["nomelt_f"], [1 / q for q in mk["nomelt_Q_obs"]][::-1]),
         ("PI-LAB", mk["pilab_f"], mk["pilab_Qinv_obs"]),
         ("Eilon & Abers", mk["eilon_f"], mk["eilon_Qinv_obs"])]
# label placement per box: (anchor x, anchor y, offset, ha, va)
place = {"PREM": ("left", "lo", (-3, -2), "right", "top"), "QL6": ("left", "hi", (-3, 2), "right", "bottom"),
         "NoMelt": ("right", "hi", (3, 0), "left", "center"), "PI-LAB": ("right", "lo", (2, 0), "left", "top"),
         "Eilon & Abers": ("right", "hi", (3, 0), "left", "top")}
for k, (lab, fr, qr) in enumerate(boxes):
    lo, hi = min(qr), max(qr)
    if hi / lo < 1.02:                                             # a single Q value: draw a bar
        a.plot(fr, [lo, lo], color=fs.INK, lw=2.0, solid_capstyle="butt")
    else:
        a.add_patch(Rectangle((fr[0], lo), fr[1] - fr[0], hi - lo, fill=False, ec=fs.INK, lw=0.9,
                              ls=("-", "--")[lab == "NoMelt"]))
    xs, ys, off, ha, va = place[lab]
    a.annotate(lab, (fr[0] if xs == "left" else fr[1], lo if ys == "lo" else hi), xytext=off,
               textcoords="offset points", fontsize=8, color=fs.INK2, ha=ha, va=va,
               bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4))
a.text(0.03, 0.03, f"melt-free JF10, {jc['P']/1e9:.1f} GPa, {jc['d']*1e3:.0f} mm\nT = 1300–1800 K (light → dark)",
       transform=a.transAxes, fontsize=8, color=fs.INK2, va="bottom")
a.set(xlabel="frequency (Hz)", ylabel=r"$Q_S^{-1}$", ylim=(3e-4, 0.1), xlim=(1e-4, 10),
      title="(a) olivine vs observations")
# (b) T-d map at long period
a = ax[1]
fb = np.logspace(np.log10(rd["f_band"][0]), np.log10(rd["f_band"][1]), 4)
Tg = np.linspace(1400, 1900, 41); dg = np.logspace(-3, np.log10(3e-2), 31)
Qm = np.array([[np.exp(np.log(gsmq.OlivineJF10(T=T, P=rd["P"], d=d, ntau=80).Qinv(W(fb))).mean())
                for T in Tg] for d in dg])
cs = a.contour(Tg, dg * 1e3, Qm, levels=[0.005, 0.01, 0.02, 0.04], colors=[fs.MUTED], linewidths=0.6)
a.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=8)
for Q, c, ls, lab in ((rd["Q_PREM"], fs.SERIES[0], "-", "PREM"),
                      (rd["Q_QL6"], fs.SERIES[1], "--", "QL6")):
    cc = a.contour(Tg, dg * 1e3, Qm, levels=[1 / Q], colors=[c], linestyles=[ls], linewidths=1.4)
    a.plot([], [], color=c, ls=ls, lw=1.4, label=lab)        # legend: inline labels of the two contours collide
a.set_yscale("log")
a.set(xlabel="in-situ T (K)", ylabel="grain size d (mm)", title="(b) long-period T–d trade-off",
      yticks=[1, 2, 5, 10, 20], yticklabels=["1", "2", "5", "10", "20"], ylim=(1, 30))
a.legend(loc="lower right", fontsize=8, handlelength=2.0)   # the calibration conditions are in the caption
# (c) posteriors
a = ax[2]
z = np.load(ROOT / "build" / "inversion_ql6_prem_post.npz")
for k, (name, ls) in enumerate((("PREM", "-"), ("QL6", "--"))):
    pT = z[f"pT_{name}"]; p = pT / pT.max(); i0 = int(np.argmax(p))
    a.plot(z["Tg"], p, color=fs.SERIES[k], ls=ls, label=name)
    # direct labels (a legend overlaps the broad curves): PREM on its low-T flank, QL6 on its high-T flank
    if name == "PREM":
        a.text(np.interp(0.5, p[:i0 + 1], z["Tg"][:i0 + 1]) - 8, 0.5, name, fontsize=8, color=fs.SERIES[k],
               ha="right", va="center")
    else:
        a.text(np.interp(0.75, p[i0:][::-1], z["Tg"][i0:][::-1]) + 8, 0.75, name, fontsize=8, color=fs.SERIES[k],
               ha="left", va="center")
a.axvline(rd["T_solidus"], color=fs.MUTED, lw=0.8, ls=":")
a.text(rd["T_solidus"] - 8, 1.2, "dry solidus =\nprior upper bound", fontsize=8, color=fs.INK2, ha="right", va="top",
       bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5))
a.set(xlabel="in-situ T (K)", ylabel="posterior (normalised)", title="(c) LVZ temperature",
      ylim=(0, 1.25), yticks=[0, 0.5, 1])
fig.tight_layout(w_pad=0.9)
fig.savefig(ROOT / "build" / "fig06_olivine_mantle.pdf"); fig.savefig(ROOT / "build" / "fig06_olivine_mantle.png", dpi=150)
print("ok")
